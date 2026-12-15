"""Reproduce the GDPS stellar edge calibration and check a separate sky field."""

import argparse
from pathlib import Path

from astropy.table import Table, vstack
import numpy as np
from scipy.optimize import least_squares

from roman_wfi_grizli import fit_registration, gdps
from roman_wfi_grizli.gaia import _measure_stars
from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.roman_trace import AbsoluteFlux, _bundled_model, _model_xy


def measure(data, gaia, program):
    """Measure all 18 SCAs in each of four simultaneous detector sets."""
    model = _bundled_model("G150", "gdps")
    response = AbsoluteFlux(gdps.ABSFLUX_PATH)
    if program == 1042:
        frames = [f"r0104206003001004{i:03d}_0001" for i in range(1, 5)]
    else:
        frames = [f"r0108801001001011001_{i:04d}" for i in (18, 33, 38, 43)]
    tables = []
    for frame in frames:
        for sca in range(1, 19):
            path = data / f"{frame}_wfi{sca:02d}_grism_cal.asdf"
            with open_exposure(path) as exp:
                stars = _measure_stars(exp, model, response, gaia)
                keep = stars["accepted"]
                xy = np.column_stack((stars["x"], stars["y"]))
                shifts = np.column_stack((stars["dx"], stars["dy"]))
                fit = fit_registration(model, exp.detector, exp.wcs, xy[keep], shifts[keep])
                stars["loo_x"], stars["loo_y"] = np.full((2, len(stars)), np.nan)
                stars["loo_x"][keep], stars["loo_y"][keep] = fit.loo_residuals.T
                tables.append(stars)
        print(frame, "complete", flush=True)
    return vstack(tables)


def fit_edges(stars):
    """Fit edge positions without using the corrected offsets or acceptance flag."""
    if not all(name.startswith("r01042") for name in stars["file"]):
        raise ValueError("Only program 1042 is used to estimate the edge locations.")
    blue, red = stars["raw_blue"], stars["raw_red"]
    good = ((stars["score"] >= 7) & (stars["blue_sn"] >= 3.5) & (stars["red_sn"] >= 3.5)
            & (np.maximum(stars["blue_sn"], stars["red_sn"]) >= 6)
            & (abs(stars["dx"]) < 3) & (abs(blue) < 20) & (abs(red) < 30))
    design = gdps.edge_basis(stars["field_x"][good], stars["field_y"][good])
    print(good.sum(), "edge measurements of", len(set(stars["star"][good])), "stars")
    return np.array([least_squares(lambda p: design @ p - values[good], np.zeros(6),
                                   loss="soft_l1").x for values in (blue, red)])


def check_lines(data, stars, anchors):
    """Compare with detector centroids saved by the independent G150 galaxy fits."""
    model = _bundled_model("G150", "gdps")
    errors = []
    for group in anchors.group_by("exposure").groups:
        filename = Path(group["exposure"][0]).name
        rows = stars[stars["file"] == filename]
        with open_exposure(data / filename, lazy=True) as exp:
            fit = fit_registration(model, exp.detector, exp.wcs,
                                   np.column_stack((rows["x"], rows["y"])),
                                   np.column_stack((rows["dx"], rows["dy"])))
            for line in group:
                sky = line["source_ra"], line["source_dec"]
                xy = exp.detector_position(sky)
                trace = model.trace(exp.detector, *_model_xy(exp, model, xy, sky),
                                    wavelength=[line["expected_A"]])
                dy = line["predicted_y"] + line["residual_y"] - trace.y[0]
                errors.append([dy, dy - fit.offset(*xy)[1]])
    print("Raw ctx0001 median absolute row error", np.median(abs(anchors["stellar_dy"] + anchors["residual_y"])))
    print(len(errors), "lines, raw and registered GDPS absolute median / RMS in rows",
          np.median(np.abs(errors), axis=0), np.sqrt(np.mean(np.square(errors), axis=0)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--program", type=int, choices=[1042, 1088], required=True)
    parser.add_argument("--data", type=Path, help="directory with the program's L2 detector files")
    parser.add_argument("--gaia-catalogue", type=Path)
    parser.add_argument("--matches", type=Path, required=True, help="new or previously saved CSV")
    parser.add_argument("--anchors", type=Path, help="optional EDF-N calibrator_anchors.csv")
    args = parser.parse_args()
    if args.gaia_catalogue:
        if not args.data:
            parser.error("--gaia-catalogue needs --data")
        table = measure(args.data, Table.read(args.gaia_catalogue), args.program)
        table.write(args.matches)
    else:
        table = Table.read(args.matches)
    if not all(name.startswith(f"r0{args.program}") for name in table["file"]):
        parser.error("The program and matches do not agree")
    if args.program == 1042:
        coefficients = fit_edges(table)
        print(coefficients.round(4))
        np.testing.assert_allclose(coefficients, gdps.EDGE_COEFFICIENTS, atol=1e-4, rtol=0)
    accepted = table[np.asarray(table["accepted"], str) == "True"]
    print(len(accepted), "matches for", len(set(accepted["star"])), "stars on",
          len(set(accepted["detector"])), "SCAs in", len(set(accepted["file"])), "files")
    for x, y in (("dx", "dy"), ("loo_x", "loo_y")):
        values = np.column_stack((accepted[x], accepted[y]))
        print(x, y, "absolute median and p90", np.percentile(abs(values), [50, 90], axis=0))
    if args.anchors:
        if args.program != 1042 or not args.data:
            parser.error("--anchors requires --program 1042 and --data")
        check_lines(args.data, accepted, Table.read(args.anchors))
