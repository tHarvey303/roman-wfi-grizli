"""Extract Roman WFI G150 or P127 spectra for one sky or detector position."""

import argparse
from dataclasses import replace
import os
from pathlib import Path

from astropy import units as u
from astropy.io import fits
from astropy.table import Table
import numpy as np

from .extraction import combine, extract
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
    parser.add_argument("--element", choices=REFERENCE_NAMES, help="element override for simulations with imaging metadata")
    parser.add_argument("--optmodel", type=Path, help="path to the optical-model YAML")
    parser.add_argument("--reference-dir", type=Path, help="directory holding CRDS reference files")
    parser.add_argument("--absflux", type=Path, help="apply the specified CRDS ABSFLUX response")
    parser.add_argument("--calibrate-flux", action="store_true", help="apply the standard CRDS ABSFLUX response")
    parser.add_argument("--trace-offset", nargs=2, type=float, action="append", metavar=("DX", "DY"),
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
    parser.add_argument("--output", "-o", type=Path, required=True, help="output FITS file")
    parser.add_argument("--overwrite", action="store_true", help="replace an existing output file")
    args = parser.parse_args(argv)
    count = len(args.exposure)
    for name in ("xy", "contamination", "trace_offset", "neighbor_profile"):
        values = getattr(args, name)
        if values is not None and len(values) != count:
            parser.error(f"provide --{name.replace('_', '-')} once per exposure")
    if len(set(p.resolve() for p in args.exposure)) != count:
        parser.error("each exposure may appear only once")
    if args.output.exists() and not args.overwrite:
        parser.error(f"{args.output} already exists. Use --overwrite to replace it.")
    inputs = [*args.exposure, *(args.contamination or ()), *(args.neighbor_profile or ()),
              args.optmodel, args.absflux]
    if args.output.resolve() in {path.resolve() for path in inputs if path is not None}:
        parser.error("the output path must differ from the input paths")
    if not 0 <= args.bad_bits <= 0xFFFFFFFF:
        parser.error("--bad-bits must be a uint32 bit mask")
    if args.sky is not None:
        ra, dec = args.sky
        if not (0 <= ra < 360 and -90 <= dec <= 90):
            parser.error("--sky must provide ICRS coordinates with 0 <= RA < 360 and -90 <= Dec <= 90")
    return parser, args


def find_reference(args, name):
    directories = [args.reference_dir] if args.reference_dir else [Path("references")]
    if not args.reference_dir and (crds_path := os.environ.get("CRDS_PATH")):
        cache = Path(crds_path) / "references" / "roman"
        directories[:0] = [cache / "wfi", cache]
    for directory in directories:
        path = directory / name
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find {name}. Supply its path or --reference-dir.")


def run(args):
    header = fits.Header()
    header["TELESCOP"] = "ROMAN"
    header["INSTRUME"] = "WFI"
    header["NEXTEXP"] = len(args.exposure)
    header["DQREJECT"] = args.bad_bits
    header["APERHW"] = args.half_width
    header["BGWIDTH"] = args.background_width
    header["MINCOVER"] = args.min_profile_coverage
    if args.neighbor_profile:
        header["NBRFIT"] = True
    if args.sigma is not None:
        header["PSFSIGMA"] = args.sigma
    if args.sky is not None:
        header["RA"], header["DEC"] = args.sky
    output = fits.HDUList([fits.PrimaryHDU(header=header)])
    results = []
    model = None
    absflux = None
    for i, path in enumerate(args.exposure):
        with open_exposure(path, element=args.element) as exposure:
            if model is None:
                element = exposure.element
                reference = args.optmodel or find_reference(args, REFERENCE_NAMES[element])
                model = OpticalModel(reference)
                expected = {"G150": "GRISM", "P127": "PRISM"}[element]
                if model.disperser.upper() != expected:
                    raise ValueError(f"The optical model is for {model.disperser}, exposure is {element}.")
                output[0].header["DISPERSE"] = element
                output[0].header["OPTMODEL"] = reference.name
                if args.absflux or args.calibrate_flux:
                    flux_path = args.absflux or find_reference(args, ABSFLUX_NAMES[element])
                    if args.output.resolve() == flux_path.resolve():
                        raise ValueError("The output path must differ from the ABSFLUX path.")
                    absflux = AbsoluteFlux(flux_path)
                    if absflux.disperser != expected:
                        raise ValueError(f"The ABSFLUX reference is for {absflux.disperser}, exposure is {element}.")
                    output[0].header["ABSFLUX"] = flux_path.name
            elif exposure.element != element:
                raise ValueError("Combine exposures of one disperser per extraction.")
            if args.output.resolve() == reference.resolve():
                raise ValueError("The output path must differ from the optical model path.")
            x, y = (exposure.detector_position(args.sky) if args.sky else
                    exposure.check_position(args.xy[i]))
            trace = model.trace(exposure.detector, x, y)
            dx, dy = args.trace_offset[i] if args.trace_offset else (0.0, 0.0)
            if not np.all(np.isfinite([dx, dy])):
                raise ValueError("Trace offsets must be finite.")
            if dx or dy:
                trace = replace(trace, x=trace.x + dx, y=trace.y + dy)
            contamination = fits.getdata(args.contamination[i]) if args.contamination else None
            neighbor = fits.getdata(args.neighbor_profile[i]) if args.neighbor_profile else None
            keywords = {} if args.sigma is None else {"sigma": args.sigma}
            result = extract(exposure.science, exposure.error, trace, dq=exposure.dq,
                             bad_bits=args.bad_bits, contamination=contamination, neighbor_profile=neighbor,
                             half_width=args.half_width, background_width=args.background_width,
                             min_profile_coverage=args.min_profile_coverage,
                             **keywords)
            if absflux is not None:
                response = absflux.response(exposure.detector, result.wavelength, result.wave_hi - result.wave_lo)
                good = np.isfinite(response) & (response > 0)
                result.flux = np.divide(result.rate, response, out=np.full_like(response, np.nan), where=good)
                result.flux_error = np.divide(result.rate_error, response, out=np.full_like(response, np.nan), where=good)
            info = {"EXPOSURE": exposure.path.name, "DETECTOR": exposure.detector,
                    "X_DIRECT": x, "Y_DIRECT": y, "TRACE_DX": dx, "TRACE_DY": dy,
                    "DISPAXIS": str(result.dispersion_axis)}
            if exposure.roll is not None:
                info["PA_APER"] = exposure.roll
            angle = dispersion_position_angle(exposure.wcs, result.x, result.y)
            if angle is not None:
                info["DISP_PA"] = (angle, "Blue to red sky PA in deg east of north")
            if exposure.context is not None:
                info["CRDS_CTX"] = exposure.context
            if args.contamination:
                info["CONTFILE"] = args.contamination[i].name
            if args.neighbor_profile:
                info["NBRPROF"] = args.neighbor_profile[i].name
            write_exposure(output, i + 1, info, result)
            results.append(result)
    if len(results) > 1:
        merged = combine(results)
        density = POWER if merged.calibrated else "DN/s/Angstrom"
        table = output_table({key: getattr(merged, key) for key in (
            "wavelength", "wave_lo", "wave_hi", "flux", "flux_error", "n_exposures",
        )}, {"wavelength": u.AA, "wave_lo": u.AA, "wave_hi": u.AA,
             "flux": density, "flux_error": density}, "COMBINED")
        output.append(table)
    output.writeto(args.output, overwrite=args.overwrite, checksum=True)
    print(args.output)


def main(argv=None):
    parser, args = parse_arguments(argv)
    try:
        run(args)
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
