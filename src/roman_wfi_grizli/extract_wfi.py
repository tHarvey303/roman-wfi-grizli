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
from astropy.table import Table
import numpy as np

from .components import Component, extract_components
from .extraction import calibrate, combine, extract
from .registration import fit_registration, read_stars
from .products import dispersion_position_angle, open_exposure
from .roman_trace import ABSFLUX_NAMES, REFERENCE_NAMES, AbsoluteFlux, OpticalModel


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


def write_exposure(output, index, info, result):
    columns = {key: getattr(result, key) for key in (
        "wavelength", "wave_lo", "wave_hi", "x", "y", "rate", "rate_error", "background",
        "background_error", "n_valid", "profile_coverage", "flux", "flux_error",
        "neighbor_rate", "neighbor_rate_error", "target_neighbor_covariance",
    ) if getattr(result, key) is not None}
    hdu = output_table(columns, {
        "wavelength": u.AA, "wave_lo": u.AA, "wave_hi": u.AA,
        "x": u.pixel, "y": u.pixel, "rate": RATE, "rate_error": RATE,
        "background": RATE, "background_error": RATE,
        "flux": POWER, "flux_error": POWER,
        "neighbor_rate": RATE, "neighbor_rate_error": RATE,
        "target_neighbor_covariance": "DN2/s2",
    }, "SPECTRUM", ver=index)
    hdu.header.update(info)
    output.append(hdu)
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


def parse_arguments(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposure", type=Path, nargs="+", help="Roman L2 _cal.asdf files for the same target and disperser")
    position = parser.add_mutually_exclusive_group(required=True)
    position.add_argument("--sky", nargs=2, type=float, metavar=("RA", "DEC"), help="ICRS degrees")
    position.add_argument("--xy", nargs=2, type=float, action="append", metavar=("X", "Y"),
                          help="zero-based undispersed detector position, once per exposure in order")
    position.add_argument("--components", type=Path, metavar="CSV",
                          help="joint fit of a compact group with name,ra,dec and optional sigma or fwhm,beta")
    parser.add_argument("--element", choices=REFERENCE_NAMES, help="element override for simulations with imaging metadata")
    parser.add_argument("--optmodel", type=Path, help="path to the optical-model YAML")
    parser.add_argument("--reference-dir", type=Path, help="directory holding CRDS reference files")
    parser.add_argument("--absflux", type=Path, help="apply the specified CRDS ABSFLUX response")
    parser.add_argument("--calibrate-flux", action="store_true", help="apply the standard CRDS ABSFLUX response")
    registration = parser.add_mutually_exclusive_group()
    registration.add_argument("--registration-stars", type=Path, metavar="CSV",
                              help="fit GWCS distortion and an affine residual from measured stellar x,y,dx,dy")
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
    for name in ("xy", "contamination", "trace_offset", "neighbor_profile"):
        values = getattr(args, name)
        if values is not None and len(values) != count:
            parser.error(f"provide --{name.replace('_', '-')} once per exposure")
    if len(set(p.resolve() for p in args.exposure)) != count:
        parser.error("each exposure may appear only once")
    if args.registration_stars:
        if len({path.name for path in args.exposure}) != count:
            parser.error("stellar registration requires unambiguous exposure filenames")
    if args.max_registration_rms is not None:
        if not args.registration_stars or not all(np.isfinite(v) and v > 0 for v in args.max_registration_rms):
            parser.error("--max-registration-rms requires --registration-stars and two positive limits")
    if args.components:
        if args.neighbor_profile:
            parser.error("specify neighbors in --components instead of --neighbor-profile")
        if args.output.exists() and not args.output.is_dir():
            parser.error("--components requires an output directory")
    elif args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists. Use --overwrite to replace it.")
    inputs = [*args.exposure, *(args.contamination or ()), *(args.neighbor_profile or ()),
              args.optmodel, args.absflux, args.registration_stars, args.components]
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
    for directory in directories:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find {name}. Supply its path or --reference-dir.")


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


def _registration(args, exposure, model):
    if not args.registration_stars:
        return None
    xy, offsets = read_stars(args.registration_stars, exposure, require_file=len(args.exposure) > 1)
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


def _source_trace(exposure, model, xy, offset, registration):
    x, y = xy
    info = {"X_DIRECT": x, "Y_DIRECT": y}
    if registration is not None:
        offset = registration.offset(x, y)
        outside = registration.extrapolated(x, y)
        info.update(REGMETH="GWCS", REGNSTAR=len(registration.xy), REGEXTR=outside,
                    REGNEAR=registration.nearest(x, y),
                    REGRMSX=registration.loo_rms[0], REGRMSY=registration.loo_rms[1],
                    PLANRMSX=registration.plane_rms[0], PLANRMSY=registration.plane_rms[1])
    dx, dy = offset
    if not np.all(np.isfinite([dx, dy])):
        raise ValueError("Trace offsets must be finite.")
    info.update(TRACE_DX=dx, TRACE_DY=dy)
    trace = model.trace(exposure.detector, x, y)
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


def _paths(args, element, sources, reference, flux_path):
    if args.components:
        outputs = {key: args.output / f"{element.lower()}_{key}.fits"
                   for key in [*sources, "component_covariance"]}
    else:
        outputs = {None: args.output}
    inputs = [*args.exposure, *(args.contamination or ()), *(args.neighbor_profile or ()),
              reference, flux_path, args.registration_stars, args.components]
    protected = {p.resolve() for p in inputs if p is not None}
    for path in outputs.values():
        if path.resolve() in protected:
            raise ValueError(f"Output would overwrite an input: {path}")
        if path.exists() and not args.overwrite:
            raise ValueError(f"{path} already exists. Use --overwrite to replace it.")
    return outputs


def run(args, *, reference_dirs=None, full_paths=False):
    """Extract all exposures, using a common disperser and one registration per frame."""
    # Commissioning scripts also pass namespaces created before these options.
    args = argparse.Namespace(**{
        "registration_stars": None, "max_registration_rms": None, "components": None,
        "neighbor_profile": None, **vars(args),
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
    if args.neighbor_profile or args.components:
        header["NBRFIT"] = True
    if args.components:
        header["COMPTABL"] = filename(args.components)
        header["NCOMP"] = len(sources)
        header["FITPAD"] = args.half_width + args.background_width
    if args.registration_stars:
        header["REGFILE"] = filename(args.registration_stars)

    model = absflux = flux_path = None
    covariance = fits.HDUList([fits.PrimaryHDU()])
    for i, path in enumerate(args.exposure):
        with open_exposure(path, element=args.element) as exposure:
            if model is None:
                element = exposure.element
                reference = args.optmodel or find_reference(args, REFERENCE_NAMES[element], reference_dirs)
                model = OpticalModel(reference)
                expected = {"G150": "GRISM", "P127": "PRISM"}[element]
                if model.disperser.upper() != expected:
                    raise ValueError(f"The optical model is for {model.disperser}, exposure is {element}.")
                header.update(DISPERSE=element, OPTMODEL=filename(reference))
                if args.absflux or args.calibrate_flux:
                    flux_path = args.absflux or find_reference(args, ABSFLUX_NAMES[element], reference_dirs)
                    absflux = AbsoluteFlux(flux_path)
                    if absflux.disperser != expected:
                        raise ValueError(f"The ABSFLUX reference is for {absflux.disperser}, exposure is {element}.")
                    header["ABSFLUX"] = filename(flux_path)
                paths = _paths(args, element, sources, reference, flux_path)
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

            fit = _registration(args, exposure, model)
            offset = args.trace_offset[i] if args.trace_offset else (0., 0.)
            traces, metadata = {}, {}
            for name, (sky, profile) in sources.items():
                xy = exposure.detector_position(sky) if sky is not None else exposure.check_position(args.xy[i])
                trace, info = _source_trace(exposure, model, xy, offset, fit)
                traces[name] = Component(trace, **profile)
                metadata[name] = info
                if args.components:
                    if traces[name].fwhm is not None:
                        info.update(MOFFWHM=traces[name].fwhm, MOFBETA=traces[name].beta)
                    else:
                        info["PSFSIGMA"] = 1. if traces[name].sigma is None else traces[name].sigma

            outside = [name or "target" for name, info in metadata.items() if info.get("REGEXTR")]
            if outside:
                warnings.warn(f"{exposure.path.name}: extrapolating registration outside the stellar hull "
                              f"for {', '.join(outside)}.")
            common = dict(dq=exposure.dq, bad_bits=args.bad_bits, min_profile_coverage=args.min_profile_coverage,
                          contamination=fits.getdata(args.contamination[i]) if args.contamination else None)
            if args.components:
                width = args.half_width + args.background_width
                joint = extract_components(exposure.science, exposure.error, traces, padding=width,
                                           cutout_half_width=width, fit_background=args.background_width > 0,
                                           **common)
                covariance.append(covariance_hdu(joint, i+1, filename(exposure.path)))
                spectra = joint.spectra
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
                write_exposure(outputs[name], i + 1, info, result)
                results[name].append(result)

    for name in sources:
        append_combined(outputs[name], results[name])
    if args.components:
        args.output.mkdir(parents=True, exist_ok=True)
        outputs["component_covariance"] = covariance
    for name, output in outputs.items():
        output.writeto(paths[name], overwrite=args.overwrite, checksum=True)
        print(paths[name])


def main(argv=None, *, reference_dirs=None, full_paths=False):
    parser, args = parse_arguments(argv)
    try:
        run(args, reference_dirs=reference_dirs, full_paths=full_paths)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
