"""Rebuild the commissioning maps from program 1042, or replay frozen matches."""

import argparse
from pathlib import Path

from astropy.table import Table, vstack
import numpy as np
from scipy.spatial import ConvexHull
import yaml

from roman_wfi_grizli.field import _projection
from roman_wfi_grizli.gaia import _measure_candidates, _plane_inliers
from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.registration import _design
from roman_wfi_grizli.roman_trace import ABSFLUX_NAMES, AbsoluteFlux, _bundled_model


CONTEXT = "roman_0104.pmap"
DETECTORS = [f"WFI{i:02d}" for i in range(1, 19)]


def pairs(rows, x, y):
    return np.column_stack((rows[x], rows[y]))


def select(rows, model):
    """Select coherent stellar matches within each SCA, without using fitted maps."""
    accepted = []
    for group in rows.group_by("file").groups:
        if len(group) < 5:
            continue
        xy = pairs(group, "x", "y")
        fixed = _projection(model, group["detector"][0], xy, pairs(group, "v2", "v3"))
        values = pairs(group, "dx", "dy") - fixed
        mask = _plane_inliers(xy, values, [2., 4.], max_slope=14.)
        if mask.sum() >= 5:
            accepted.append(group[mask])
    if not accepted:
        raise ValueError("No consistent stellar matches.")
    return vstack(accepted)


def measure(data, references, catalogue, *, validation=False):
    """Locate stellar spectra with the angular projection as the only prior."""
    gaia = Table.read(catalogue)
    result = []
    for mode, visit, element in [("G150", 4, "grism"), ("P127", 1, "prism")]:
        model = _bundled_model(mode, "ctx0001")
        response = AbsoluteFlux(references / ABSFLUX_NAMES[mode])
        if validation:
            numbers = (18, 33, 38, 43) if mode == "G150" else range(1, 13)
            obs = 11 if mode == "G150" else 12
            frames = [f"r01088010010010{obs}001_{i:04d}" for i in numbers]
        else:
            frames = [f"r010420600300100{visit}00{i}_0001" for i in range(1, 5)]
        for frame in frames:
            for d in DETECTORS:
                path = data / f"{frame}_{d.lower()}_{element}_cal.asdf"
                with open_exposure(path) as exp:
                    if exp.context != CONTEXT or exp.detector != d or exp.element != mode:
                        raise ValueError(f"Unexpected exposure metadata in {path}")
                    project = exp.wcs.get_transform("detector", "v2v3")

                    def predict(xy):
                        return _projection(model, d, xy, np.column_stack(project(*xy.T)))

                    stars, good = _measure_candidates(exp, model, response, gaia, predict=predict)
                    if good.any():
                        s = stars[good]["file", "detector", "star", "x", "y", "dx", "dy"]
                        s["v2"], s["v3"] = project(s["x"], s["y"])
                        s["mode"] = mode
                        result.append(s)
    return vstack(result)


def build(rows):
    """Jointly fit detector planes and exposure translations with zero mean."""
    maps = {"context": CONTEXT}
    for mode in ABSFLUX_NAMES:
        model = _bundled_model(mode, "ctx0001")
        s = select(rows[rows["mode"] == mode], model)
        # Roman filenames share the visit ID and exposure number across SCAs.
        ids = np.array([name.rsplit("_", 3)[0] for name in s["file"]])
        frames = np.unique(ids)
        if len(frames) != 4:
            raise ValueError(f"Expected all four {mode} commissioning exposures.")
        design = np.zeros((len(s), 3*len(DETECTORS) + len(frames)-1))
        for j, frame in enumerate(frames[:-1]):
            design[:, 3*len(DETECTORS)+j] = (ids == frame).astype(float) - (ids == frames[-1])
        offsets = pairs(s, "dx", "dy")
        records = {}
        for j, d in enumerate(DETECTORS):
            use = s["detector"] == d
            xy = pairs(s[use], "x", "y")
            if len(xy) < 12 or len(np.unique(ids[use])) < 2:
                raise ValueError(f"Insufficient training coverage for {mode} {d}.")
            design[use, 3*j:3*j+3] = _design(xy)
            offsets[use] -= _projection(model, d, xy, pairs(s[use], "v2", "v3"))
            records[d] = dict(measurements=len(xy), hull=xy[ConvexHull(xy).vertices].round(3).tolist())
        # Robust shared weight for both coordinates, accounting for broader Y errors.
        weight = np.ones((len(s), 1))
        for _ in range(5):
            coeff, _, rank, _ = np.linalg.lstsq(design * weight, offsets * weight, rcond=None)
            if rank != design.shape[1]:
                raise ValueError(f"Degenerate {mode} calibration.")
            residual = offsets - design @ coeff
            distance = np.linalg.norm(residual / [.45, 1.], axis=1)
            weight = np.maximum(1., distance[:, None])**-.5
        for j, d in enumerate(DETECTORS):
            records[d]["coefficients"] = coeff[3*j:3*j+3].round(9).tolist()
        maps[mode] = dict(optmodel_sha256=model.sha256, exposures=frames.tolist(), detectors=records)
        print(mode, len(s), "measurements on", len(records), "detectors")
    return maps


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="directory with the program 1042 Level 2 files")
    parser.add_argument("--references", type=Path, help="directory with both ABSFLUX files")
    parser.add_argument("--gaia-catalogue", type=Path, help="local EDF-N Gaia DR3 catalogue")
    parser.add_argument("--matches", type=Path, required=True, help="input or new intermediate CSV")
    parser.add_argument("--output", type=Path, required=True, help="new field_maps.yaml")
    args = parser.parse_args()
    if args.data:
        if not (args.references and args.gaia_catalogue):
            parser.error("--data requires --references and --gaia-catalogue")
        stars = measure(args.data, args.references, args.gaia_catalogue)
        stars.write(args.matches, format="ascii.csv")
    else:
        stars = Table.read(args.matches, format="ascii.csv")
    maps = build(stars)
    with args.output.open("x") as f:
        yaml.safe_dump(maps, f, sort_keys=False, default_flow_style=None, width=100)
