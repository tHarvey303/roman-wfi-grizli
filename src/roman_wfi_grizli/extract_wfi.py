"""Extract Roman WFI G150 or P127 spectra for a target or a compact group of sources."""

import argparse
import csv
from dataclasses import replace
import os
from pathlib import Path
import re
import warnings

from astropy import units as u
from astropy.io import fits
from astropy.table import Table, vstack
import numpy as np

from . import gdps
from .components import Component, extract_components
from .contaminants import _search, _target_catalogue
from .extraction import calibrate, combine, extract
from .field import _DetectorMap, _bind
from .gaia import _measure_stars
from .registration import _matches_exposure, fit_registration, read_stars
from .products import dispersion_position_angle, open_exposure
from .roman_trace import (ABSFLUX_NAMES, DEFAULT_MODELS, REFERENCE_NAMES,
                          AbsoluteFlux, OpticalModel, _bundled_model, _check_footprint, _model_xy)


RATE = "DN/s"
POWER = u.erg / u.s / u.cm**2 / u.AA


def output_table(columns, units, name, ver=None):
    table = Table(columns)
    for key, unit in units.items():
        if key in table.colnames and not isinstance(unit, str):
            table[key].unit = unit
    hdu = fits.BinTableHDU(table, name=name, ver=ver)
    for i, key in enumerate(table.colnames, start=1):
        if isinstance(unit := units.get(key), str):
            hdu.header[f"TUNIT{i}"] = unit
    return hdu


def write_exposure(output, index, info, result, overlaps=None):
    columns = {key: getattr(result, key) for key in (
        "wavelength", "wave_lo", "wave_hi", "x", "y", "rate", "rate_error", "background",
        "background_error", "n_valid", "profile_coverage", "flux", "flux_error",
        "neighbor_rate", "neighbor_rate_error", "target_neighbor_covariance",
    ) if getattr(result, key) is not None}
    if overlaps is not None:
        mask = np.zeros(len(result.y), dtype=np.uint8)
        for hit in overlaps:
            inside = (result.y >= hit["row_lo"]) & (result.y <= hit["row_hi"])
            mask[inside] |= 1 << int(hit["order"])
        columns["order_mask"] = mask
    hdu = output_table(columns, {
        "wavelength": u.AA, "wave_lo": u.AA, "wave_hi": u.AA,
        "x": u.pixel, "y": u.pixel, "rate": RATE, "rate_error": RATE,
        "background": RATE, "background_error": RATE,
        "flux": POWER, "flux_error": POWER,
        "neighbor_rate": RATE, "neighbor_rate_error": RATE,
        "target_neighbor_covariance": "DN2/s2",
    }, "SPECTRUM", ver=index)
    hdu.header.update(info)
    if overlaps is not None:
        hdu.header["ORDMASK"] = "1=order 0, 2=order 1, 4=order 2 (geometric overlap)"
    output.append(hdu)
    if overlaps is not None:
        output.append(fits.BinTableHDU(overlaps, name="OVERLAPS", ver=index))
    for name in ("science", "error", "contamination", "valid", "profile", "detector_x", "detector_y"):
        data = getattr(result, name)
        if data is None:
            continue
        if name == "valid":
            data = data.astype("uint8")
        image = fits.ImageHDU(data=data, name=name.upper(), ver=index)
        if name in {"science", "error", "contamination"}:
            image.header["BUNIT"] = "DN/s"
        output.append(image)


def parse_arguments(argv=None, *, registration_stars=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposure", type=Path, nargs="+", help="Roman L2 _cal.asdf files for the same target and disperser")
    position = parser.add_mutually_exclusive_group(required=True)
    position.add_argument("--sky", nargs=2, type=float, metavar=("RA", "DEC"), help="ICRS degrees")
    position.add_argument("--xy", nargs=2, type=float, action="append", metavar=("X", "Y"),
                          help="zero-based undispersed detector position, once per exposure in order")
    position.add_argument("--components", type=Path, metavar="CSV",
                          help="joint fit of a compact group with name,ra,dec and optional sigma or fwhm,beta")
    parser.add_argument("--catalogue", type=Path, help="with --sky, fit overlapping first orders and flag other orders")
    parser.add_argument("--target-id", help="exclude this catalogue ID from first-order neighbours")
    parser.add_argument("--catalogue-padding", type=float, metavar="PIXELS",
                        help="maximum separation for --catalogue (default: half-width + background-width)")
    parser.add_argument("--element", choices=DEFAULT_MODELS, help="element override for simulations with imaging metadata")
    parser.add_argument("--optmodel", type=Path, help="'gdps' (G150 default), 'ctx0001' (P127 default, "
                        "ground G150), or an optical-model YAML path")
    parser.add_argument("--reference-dir", type=Path, help="directory holding CRDS reference files")
    parser.add_argument("--absflux", type=Path, help="apply an ABSFLUX file or 'gdps' (experimental G150 scale)")
    parser.add_argument("--calibrate-flux", action="store_true", help="apply the CRDS 0001 science flux response")
    registration = parser.add_mutually_exclusive_group()
    registration.add_argument("--registration-stars", type=Path, metavar="CSV",
                              help="fit stellar x,y,dx,dy residuals relative to the selected model")
    registration.add_argument("--field-registration", type=Path, action="append", metavar="ECSV",
                              help="saved register_field solution or 'static' for the map alone, once per exposure")
    registration.add_argument("--gaia", action="store_true",
                              help="query Gaia DR3 and measure stellar traces in each L2 exposure (needs ABSFLUX)")
    registration.add_argument("--gaia-catalogue", type=Path, metavar="FILE",
                              help="measure stellar traces from a local Gaia DR3 table without network access")
    parser.add_argument("--save-registration-stars", type=Path, metavar="CSV",
                        help="save Gaia trace measurements for reuse with --registration-stars")
    parser.add_argument("--max-registration-rms", type=float, nargs=2, metavar=("X", "Y"),
                        help="reject fits exceeding these leave-one-star-out RMS values in pixels")
    registration.add_argument("--trace-offset", nargs=2, type=float, action="append", metavar=("DX", "DY"),
                              help="add this detector-pixel offset to the modeled trace, once per exposure in order")
    parser.add_argument("--contamination", type=Path, action="append", help="detector-aligned FITS rate model in DN/s, once per exposure in order")
    parser.add_argument("--neighbor-profile", type=Path, action="append",
                        help="detector-aligned FITS profile fractions for a jointly fitted neighbor, once per exposure")
    parser.add_argument("--bad-bits", type=lambda value: int(value, 0), default=0xFFFFFFFF,
                        help="DQ bits to reject, in decimal or hex (default 0xffffffff)")
    parser.add_argument("--sigma", type=float, help="override cross-dispersion Gaussian sigma in pixels")
    parser.add_argument("--half-width", type=int, default=5, help="extraction half-width in pixels (default 5)")
    parser.add_argument("--background-width", type=int, default=5,
                        help="number of background pixels beyond the aperture on each side (default 5, use 0 for a sky-subtracted image)")
    parser.add_argument("--min-profile-coverage", type=float, default=0.5,
                        help="minimum fraction of the modeled profile in usable aperture pixels (default 0.5)")
    parser.add_argument("--output", "-o", type=Path, required=True, help="output FITS file, or output directory with --components")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = parser.parse_args(argv)
    count = len(args.exposure)
    for name in ("xy", "contamination", "trace_offset", "neighbor_profile", "field_registration"):
        values = getattr(args, name)
        if values is not None and len(values) != count:
            parser.error(f"provide --{name.replace('_', '-')} once per exposure")
    if len(set(p.resolve() for p in args.exposure)) != count:
        parser.error("each exposure may appear only once")
    if args.catalogue and (args.sky is None or args.neighbor_profile):
        parser.error("--catalogue requires --sky and is incompatible with --neighbor-profile")
    if not args.catalogue and (args.target_id is not None or args.catalogue_padding is not None):
        parser.error("--target-id and --catalogue-padding require --catalogue")
    if args.catalogue_padding is not None and not (0 <= args.catalogue_padding < np.inf):
        parser.error("--catalogue-padding must be finite and nonnegative")
    automatic = args.gaia or args.gaia_catalogue is not None
    if args.save_registration_stars and not automatic:
        parser.error("--save-registration-stars requires --gaia or --gaia-catalogue")
    registered = args.registration_stars is not None or automatic or bool(args.field_registration)
    args.star_table = None
    if registration_stars is not None:
        if registered or args.trace_offset:
            parser.error("registration_stars cannot be combined with another registration or --trace-offset")
        if isinstance(registration_stars, Table):
            args.star_table = registration_stars
        else:
            args.registration_stars = Path(registration_stars)
        registered = True
    if registered and len({path.name for path in args.exposure}) != count:
        parser.error("stellar registration requires unambiguous exposure filenames")
    if args.max_registration_rms is not None:
        if Path("static") in (args.field_registration or ()):
            parser.error("--max-registration-rms needs measured stars, unavailable for the static map alone")
        if not registered or not all(np.isfinite(v) and v > 0 for v in args.max_registration_rms):
            parser.error("--max-registration-rms requires stellar registration and two positive limits")
    if args.components:
        if args.neighbor_profile:
            parser.error("specify neighbors in --components instead of --neighbor-profile")
        if args.output.exists() and not args.output.is_dir():
            parser.error("--components requires an output directory")
    elif args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists. Use --overwrite to replace it.")
    inputs = [*args.exposure, *(args.field_registration or ()),
              *(args.contamination or ()), *(args.neighbor_profile or ()),
              args.optmodel, args.absflux, args.registration_stars, args.gaia_catalogue, args.components, args.catalogue]
    if args.output.resolve() in {path.resolve() for path in inputs if path is not None}:
        parser.error("the output path must differ from the input paths")
    if args.half_width < 0 or args.background_width < 0:
        parser.error("aperture and background widths must be nonnegative")
    if not 0 <= args.bad_bits <= 0xFFFFFFFF:
        parser.error("--bad-bits must be a uint32 bit mask")
    if args.sky is not None:
        ra, dec = args.sky
        if not (0 <= ra < 360 and -90 <= dec <= 90):
            parser.error("--sky must provide ICRS coordinates with 0 <= RA < 360 and -90 <= Dec <= 90")
    return parser, args


def find_reference(args, name, reference_dirs=None):
    directories = [args.reference_dir] if args.reference_dir else list(reference_dirs or [Path("references")])
    if not args.reference_dir and (crds_path := os.environ.get("CRDS_PATH")):
        cache = Path(crds_path) / "references" / "roman"
        directories[:0] = [cache / "wfi", cache]
    if not args.reference_dir:
        directories.append(Path(__file__).with_name("references"))
    for directory in directories:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find {name}. Supply its path or --reference-dir.")


def _catalogue_profile(row):
    profile = {}
    for key in ("sigma", "fwhm", "beta"):
        if key in row.colnames and not np.ma.is_masked(row[key]) and str(row[key]).strip():
            value = float(row[key])
            if not np.isnan(value):
                profile[key] = value
    return profile


def read_components(path, default_sigma=None):
    """Read one ordered group of named sky positions and spatial profiles."""
    sources = {}
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        for i, row in enumerate(csv.DictReader(stream), 2):
            name = (row.get("name") or row.get("component") or "").strip()
            if (not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", name)
                    or name == "component_covariance" or name in sources):
                raise ValueError(f"{path}:{i}: invalid or duplicate component name {name!r}.")
            try:
                ra, dec = float(row["ra"]), float(row["dec"])
                profile = {key: float(row[key]) for key in ("sigma", "fwhm", "beta") if row.get(key)}
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{i}: supply numeric ra,dec and profile parameters.") from exc
            if not (0 <= ra < 360 and -90 <= dec <= 90):
                raise ValueError(f"{path}:{i}: invalid ICRS coordinates.")
            if not profile:
                profile = {"sigma": default_sigma}
            sources[name] = ((ra, dec), profile)
    if not sources:
        raise ValueError(f"No components in {path}.")
    return sources


def _registration(args, exposure, model, stars=None, index=0):
    if args.field_registration:
        mapping = _bind(exposure, model, args.field_registration[index])
        fit = mapping.field
        if fit is not None:
            print(f"{exposure.path.name}: shared pointing shift "
                  f"DX={fit.shift[0]:+.3f}, DY={fit.shift[1]:+.3f} pixels from "
                  f"{fit.nstars} stars on {len(fit.detectors)} detectors")
            if args.max_registration_rms and np.any(fit.loo_rms > args.max_registration_rms):
                raise ValueError(f"Field RMS {fit.loo_rms} exceeds --max-registration-rms.")
        return mapping
    if stars is None:
        stars = args.registration_stars
    if stars is None:
        return None
    xy, offsets = read_stars(stars, exposure, model=model, require_file=len(args.exposure) > 1)
    fit = fit_registration(model, exposure.detector, exposure.wcs, xy, offsets)
    rms = fit.loo_rms
    summary = (f"{exposure.path.name}: {len(xy)} stars, leave-one-out RMS "
               f"X={rms[0]:.2f}, Y={rms[1]:.2f} pixels")
    if args.max_registration_rms and np.any(rms > args.max_registration_rms):
        raise ValueError(f"{summary} exceeds --max-registration-rms.")
    if np.any(rms > fit.plane_rms + 1e-8):
        warnings.warn(f"{summary}. Distortion worsened at least one axis compared with a plane.")
    print(summary)
    return fit


def _source_trace(exposure, model, xy, offset, registration, sky=None):
    x, y = xy
    info = {"X_DIRECT": x, "Y_DIRECT": y}
    if registration is not None:
        offset = registration.offset(x, y)
        outside = registration.extrapolated(x, y)
        info.update(REGEXTR=outside)
        if isinstance(registration, _DetectorMap):
            info.update(registration.metadata())
        else:
            method = "AFFINE" if getattr(model, "distortion", None) is not None else "GWCS"
            info.update(REGMETH=method, REGNSTAR=len(registration.xy), REGNEAR=registration.nearest(x, y),
                        REGRMSX=registration.loo_rms[0], REGRMSY=registration.loo_rms[1],
                        PLANRMSX=registration.plane_rms[0], PLANRMSY=registration.plane_rms[1])
    dx, dy = offset
    if not np.all(np.isfinite([dx, dy])):
        raise ValueError("Trace offsets must be finite.")
    info.update(TRACE_DX=dx, TRACE_DY=dy)
    trace = model.trace(exposure.detector, *_model_xy(exposure, model, xy, sky))
    if dx or dy:
        trace = replace(trace, x=trace.x + dx, y=trace.y + dy)
    return trace, info


def covariance_hdu(joint, index, filename):
    """Covariance is in ascending detector order even for decreasing-Y prism spectra."""
    hdu = fits.ImageHDU(joint.covariance, name="COVARIANCE", ver=index)
    hdu.header.update(EXPOSURE=filename, DISPAXIS=joint.dispersion_axis,
                      ROW0=int(joint.bins[0]), COMP=",".join(joint.spectra), BUNIT="DN2/s2")
    return hdu


def append_combined(output, results):
    if len(results) > 1:
        merged = combine(results)
        density = POWER if merged.calibrated else "DN/s/Angstrom"
        table = output_table({key: getattr(merged, key) for key in (
            "wavelength", "wave_lo", "wave_hi", "flux", "flux_error", "n_exposures",
        )}, {"wavelength": u.AA, "wave_lo": u.AA, "wave_hi": u.AA,
             "flux": density, "flux_error": density}, "COMBINED")
        output.append(table)


def _paths(args, element, sources, reference, flux_path, registration_path=None):
    if args.components:
        outputs = {key: args.output / f"{element.lower()}_{key}.fits"
                   for key in [*sources, "component_covariance"]}
    else:
        outputs = {None: args.output}
    inputs = [*args.exposure, *(args.field_registration or ()),
              *(args.contamination or ()), *(args.neighbor_profile or ()),
              reference, flux_path, registration_path, args.registration_stars, args.gaia_catalogue,
              args.components, args.catalogue]
    protected = {p.resolve() for p in inputs if p is not None}
    planned = list(outputs.values())
    if args.save_registration_stars:
        csv_path = args.save_registration_stars
        if csv_path.resolve() in {p.resolve() for p in [args.output, *planned]} or csv_path.is_dir():
            raise ValueError(f"Stellar CSV must be separate from the extraction products: {csv_path}")
        planned.append(csv_path)
    for path in planned:
        if path.resolve() in protected:
            raise ValueError(f"Output would overwrite an input: {path}")
        if path.exists() and not args.overwrite:
            raise ValueError(f"{path} already exists. Use --overwrite to replace it.")
    return outputs


def _contamination(path, exposure):
    """Keep cross-order models paired with the exact input they represent."""
    data, header = fits.getdata(path, header=True)
    if header.get("IMTYPE") == "CROSSORD" and (
        header.get("EXPOSURE") != exposure.path.name or header.get("DETECTOR") != exposure.detector
        or header.get("DISPERSE") != exposure.element
    ):
        raise ValueError(f"{path} is a cross-order model for a different exposure than {exposure.path.name}.")
    return data


def run(args, *, reference_dirs=None, full_paths=False):
    """Extract all exposures, using a common disperser and one registration per frame."""
    # Commissioning scripts also pass namespaces created before these options.
    args = argparse.Namespace(**{
        "registration_stars": None, "star_table": None, "field_registration": None,
        "max_registration_rms": None, "components": None,
        "gaia": False, "gaia_catalogue": None, "save_registration_stars": None,
        "neighbor_profile": None, "catalogue": None, "catalogue_padding": None, "target_id": None,
        **vars(args),
    })

    def filename(path):
        return str(path.resolve()) if full_paths else path.name

    if args.components:
        sources = read_components(args.components, args.sigma)
    else:
        sources = {None: (args.sky, {"sigma": args.sigma})}
    results = {name: [] for name in sources}
    header = fits.Header({"TELESCOP": "ROMAN", "INSTRUME": "WFI", "NEXTEXP": len(args.exposure),
                          "DQREJECT": args.bad_bits, "APERHW": args.half_width,
                          "BGWIDTH": args.background_width, "MINCOVER": args.min_profile_coverage})
    width = args.half_width + args.background_width
    if args.catalogue:
        catalogue = _target_catalogue(args.catalogue, *args.sky, target_id=args.target_id)
        targets = catalogue[catalogue["is_target"]]
        if args.sigma is None and len(targets) == 1:
            sources[None] = (args.sky, _catalogue_profile(targets[0]))
        padding = width if args.catalogue_padding is None else args.catalogue_padding
        header.update(CATFILE=filename(args.catalogue), CATPAD=padding, FITPAD=width)
        if args.target_id is not None:
            header["TARGID"] = args.target_id
    if args.neighbor_profile or args.components or args.catalogue:
        header["NBRFIT"] = True
    if args.components:
        header["COMPTABL"] = filename(args.components)
        header["NCOMP"] = len(sources)
        header["FITPAD"] = args.half_width + args.background_width
    if args.registration_stars:
        header["REGFILE"] = filename(args.registration_stars)
    automatic = args.gaia or args.gaia_catalogue is not None
    if automatic:
        header["REGCAT"] = "Gaia DR3"
        if args.gaia_catalogue:
            header["GAIAFILE"] = filename(args.gaia_catalogue)
        if args.save_registration_stars:
            header["REGFILE"] = filename(args.save_registration_stars)

    measured = []
    model = absflux = response = None
    covariance = fits.HDUList([fits.PrimaryHDU()])
    for i, path in enumerate(args.exposure):
        with open_exposure(path, element=args.element) as exposure:
            if model is None:
                element = exposure.element
                selection = str(args.optmodel or DEFAULT_MODELS[element])
                if selection == "gdps":
                    model = _bundled_model(element, selection)
                    reference = model.path
                else:
                    reference = (find_reference(args, REFERENCE_NAMES[element], reference_dirs)
                                 if selection == "ctx0001" else args.optmodel)
                    model = OpticalModel(reference)
                expected = {"G150": "GRISM", "P127": "PRISM"}[element]
                if model.disperser.upper() != expected:
                    raise ValueError(f"The optical model is for {model.disperser}, exposure is {element}.")
                header.update(DISPERSE=element, OPTMODEL=filename(reference))
                if hasattr(model, "sha256"):
                    header["OPTSHA"] = model.sha256
                inflight = getattr(model, "sha256", None) == gdps.OPTMODEL_SHA256
                flux_path = registration_path = None
                if args.absflux or args.calibrate_flux:
                    if str(args.absflux) == "gdps":
                        flux_path = gdps.ABSFLUX_PATH
                    else:
                        flux_path = args.absflux or find_reference(args, ABSFLUX_NAMES[element], reference_dirs)
                    absflux = AbsoluteFlux(flux_path)
                    if absflux.disperser != expected:
                        raise ValueError(f"The ABSFLUX reference is for {absflux.disperser}, exposure is {element}.")
                    header["ABSFLUX"] = filename(flux_path)
                    if absflux.inflight:
                        warnings.warn("The G150 20261214 response gave ~16 times the prism continuum in "
                                      "the quasar check. Its absolute flux scale is unverified.", stacklevel=2)
                        header["FLUXWARN"] = "Unverified 20261214 absolute flux scale"
                if automatic:
                    # The empirical edge corrections use the GDPS response
                    # shape. Its absolute normalization cancels in registration.
                    registration_path = (gdps.ABSFLUX_PATH if inflight else
                                         flux_path or find_reference(args, ABSFLUX_NAMES[element], reference_dirs))
                    response = absflux if registration_path == flux_path else AbsoluteFlux(registration_path)
                    header["REGRESP"] = filename(registration_path)
                paths = _paths(args, element, sources, reference, flux_path, registration_path)
                outputs = {}
                for name, (sky, profile) in sources.items():
                    primary = fits.PrimaryHDU(header=header.copy())
                    if sky is not None:
                        primary.header["RA"], primary.header["DEC"] = sky
                    if profile.get("sigma") is not None:
                        primary.header["PSFSIGMA"] = profile["sigma"]
                    outputs[name] = fits.HDUList([primary])
                    if args.components:
                        primary.header.update(OBJECT=name, COVFILE=paths["component_covariance"].name)
                if args.components:
                    covariance[0].header.update(header)
            elif exposure.element != element:
                raise ValueError("Combine exposures of one disperser per extraction.")

            stars = None
            if automatic:
                stars = _measure_stars(exposure, model, response, args.gaia_catalogue)
                measured.append(stars)
            elif args.star_table is not None:
                # Keep rejected candidates for diagnostics, just as in --gaia mode.
                keep = [_matches_exposure(row, exposure, "stellar table", line)
                        for line, row in enumerate(args.star_table, 2)]
                stars = args.star_table[np.asarray(keep, dtype=bool)]
            fit = _registration(args, exposure, model, stars, i)
            offset = args.trace_offset[i] if args.trace_offset else (0., 0.)
            traces, metadata = {}, {}
            for name, (sky, profile) in sources.items():
                xy = (exposure.detector_position(sky, allow_off_detector=True) if sky is not None
                      else exposure.check_position(args.xy[i], allow_off_detector=True))
                trace, info = _source_trace(exposure, model, xy, offset, fit, sky)
                if fit is not None:
                    print(f"{exposure.path.name}: {name or 'target'} trace offset "
                          f"DX={info['TRACE_DX']:+.3f}, DY={info['TRACE_DY']:+.3f} pixels")
                if args.field_registration:
                    info["REGFILE"] = filename(args.field_registration[i])
                _check_footprint(exposure, *xy, trace)
                info["OFFDET"] = not exposure.on_detector(*xy)
                traces[name] = Component(trace, **profile)
                metadata[name] = info
                if args.components or args.catalogue:
                    if traces[name].fwhm is not None:
                        info.update(MOFFWHM=traces[name].fwhm, MOFBETA=traces[name].beta)
                    else:
                        info["PSFSIGMA"] = 1. if traces[name].sigma is None else traces[name].sigma

            outside = [name or "target" for name, info in metadata.items() if info.get("REGEXTR")]
            if outside:
                hull = "map training" if args.field_registration else "stellar"
                warnings.warn(f"{exposure.path.name}: extrapolating registration outside the {hull} hull "
                              f"for {', '.join(outside)}.")
            common = dict(dq=exposure.dq, bad_bits=args.bad_bits, min_profile_coverage=args.min_profile_coverage,
                          contamination=_contamination(args.contamination[i], exposure) if args.contamination else None)
            overlaps = None
            if args.catalogue:
                overlaps, neighbours = _search(
                    exposure, model, traces[None].trace, catalogue, padding=padding,
                    fit=fit, offset=offset, collect_traces=True)
                for idx, neighbour in neighbours.items():
                    traces[idx] = Component(neighbour, **_catalogue_profile(catalogue[idx]))
                metadata[None]["NNEIGH"] = len(neighbours)
                print(f"{path.name}: fitting {len(neighbours)} first-order neighbours, "
                      f"{len(overlaps)} overlap intervals across all orders")
            if args.components or args.catalogue:
                joint = extract_components(exposure.science, exposure.error, traces, padding=width,
                                           cutout_half_width=width, fit_background=args.background_width > 0,
                                           **common)
                if args.components:
                    covariance.append(covariance_hdu(joint, i+1, filename(exposure.path)))
                    spectra = joint.spectra
                else:
                    spectra = {None: joint.spectra[None]}
            else:
                neighbor = fits.getdata(args.neighbor_profile[i]) if args.neighbor_profile else None
                spectra = {None: extract(exposure.science, exposure.error, traces[None].trace,
                                         neighbor_profile=neighbor, half_width=args.half_width,
                                         background_width=args.background_width, sigma=args.sigma, **common)}

            for name, result in spectra.items():
                if absflux is not None:
                    calibrate(result, absflux, exposure.detector)
                info = metadata[name]
                info.update(EXPOSURE=filename(exposure.path), DETECTOR=exposure.detector,
                            DISPAXIS=result.dispersion_axis)
                if exposure.roll is not None:
                    info["PA_APER"] = exposure.roll
                angle = dispersion_position_angle(exposure.wcs, result.x, result.y)
                if angle is not None:
                    info["DISP_PA"] = (angle, "Blue to red sky PA in deg east of north")
                if exposure.context is not None:
                    info["CRDS_CTX"] = exposure.context
                if args.contamination:
                    info["CONTFILE"] = filename(args.contamination[i])
                if args.neighbor_profile:
                    info["NBRPROF"] = filename(args.neighbor_profile[i])
                write_exposure(outputs[name], i + 1, info, result, overlaps=overlaps)
                if stars is not None:
                    outputs[name].append(fits.BinTableHDU(stars, name="REGSTARS", ver=i+1))
                results[name].append(result)

    for name in sources:
        append_combined(outputs[name], results[name])
    if args.components:
        args.output.mkdir(parents=True, exist_ok=True)
        outputs["component_covariance"] = covariance
    if args.save_registration_stars:
        args.save_registration_stars.parent.mkdir(parents=True, exist_ok=True)
        vstack(measured).write(args.save_registration_stars, format="ascii.csv", overwrite=args.overwrite)
        print(args.save_registration_stars)
    for name, output in outputs.items():
        output.writeto(paths[name], overwrite=args.overwrite, checksum=True)
        print(paths[name])


def main(argv=None, *, reference_dirs=None, full_paths=False, registration_stars=None):
    """Run the extractor with CLI arguments and an optional stellar table or CSV path.

    Pass registration_stars instead of a registration flag to reuse measurements
    from measure_gaia_stars. For multiple exposures, stack the tables with astropy.table.vstack.
    """
    parser, args = parse_arguments(argv, registration_stars=registration_stars)
    try:
        run(args, reference_dirs=reference_dirs, full_paths=full_paths)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
