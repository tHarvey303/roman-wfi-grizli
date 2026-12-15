"""Evaluate the bundled maps on separate PFAC stars, withholding whole detectors."""

import argparse
from pathlib import Path

from astropy.table import Table, vstack
import numpy as np

from build_maps import measure, pairs, select
from roman_wfi_grizli.field import _lever, _maps, _projection, _solve
from roman_wfi_grizli.registration import _design
from roman_wfi_grizli.roman_trace import _bundled_model


def validate(stars, mode):
    mode_map = _maps()[0][mode]
    model = _bundled_model(mode, "ctx0001")
    sample = stars[stars["mode"] == mode].copy()
    ids = np.array([s.rsplit("_", 3)[0] for s in sample["file"]])
    if set(mode_map["exposures"]) & set(ids):
        raise ValueError("Validation contains training exposures.")
    sample["frame"] = ids
    sample["static_x"], sample["static_y"] = np.zeros((2, len(sample)))
    for detector in np.unique(sample["detector"]):
        k = sample["detector"] == detector
        s = sample[k]
        xy = pairs(s, "x", "y")
        fixed = _projection(model, detector, xy, pairs(s, "v2", "v3"))
        coeff = mode_map["detectors"][detector]["coefficients"]
        diff = pairs(s, "dx", "dy") - fixed - _design(xy) @ coeff
        sample["static_x"][k], sample["static_y"][k] = diff.T

    # Pick test matches using a local plane, independent of the map coefficients
    # and of the pointing estimate. No cuts on the residual being evaluated.
    test = select(sample, model)
    results = []
    for group in test.group_by("file").groups:
        anchors = sample[(sample["frame"] == group["frame"][0]) &
                         (sample["detector"] != group["detector"][0])]
        lever = _lever(pairs(anchors, "v2", "v3"))
        residuals = pairs(anchors, "static_x", "static_y")
        for rotate, label in [(False, "shift"), (True, "rotation")]:
            shift, theta, used, _, _ = _solve(lever, residuals, rotate)
            correction = shift + theta * _lever(pairs(group, "v2", "v3"))
            delta = pairs(group, "static_x", "static_y") - correction
            group[label + "_x"], group[label + "_y"] = delta.T
            group[label + "_anchors"] = used.sum()
        results.append(group)
    result = vstack(results)
    print(mode, len(result), "matches on", len(set(result["detector"])), "detectors across",
          len(set(result["frame"])), "exposures")
    for x, y in (("dx", "dy"), ("static_x", "static_y"), ("shift_x", "shift_y"),
                 ("rotation_x", "rotation_y")):
        errors = abs(pairs(result, x, y))
        print(x, y, "median and 90th percentile", np.percentile(errors, [50, 90], axis=0).round(3))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="directory with the program 1088 Level 2 files")
    parser.add_argument("--references", type=Path)
    parser.add_argument("--gaia-catalogue", type=Path, help="local PFAC Gaia DR3 catalogue")
    parser.add_argument("--matches", type=Path, required=True, help="input or new intermediate CSV")
    parser.add_argument("--output", type=Path, required=True, help="new per-star residual CSV")
    args = parser.parse_args()
    if args.data:
        if not (args.references and args.gaia_catalogue):
            parser.error("--data requires --references and --gaia-catalogue")
        stars = measure(args.data, args.references, args.gaia_catalogue, validation=True)
        stars.write(args.matches, format="ascii.csv")
    else:
        stars = Table.read(args.matches, format="ascii.csv")
    results = vstack([validate(stars, mode) for mode in ("G150", "P127")])
    results.write(args.output, format="ascii.csv")
