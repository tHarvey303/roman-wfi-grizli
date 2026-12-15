"""Measure P127 stellar centroids and blue edges for detector calibration."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from functools import lru_cache, partial
from pathlib import Path

from astropy.table import Table, vstack
from astropy.time import Time
import numpy as np

from build_maps import pairs, select
from check_gdps_shape import centroid
from prism_quadratic import MODEL, offsets
from roman_wfi_grizli.extraction import _cutout, _sample_trace
from roman_wfi_grizli.field import _DetectorMap, _projection
from roman_wfi_grizli.gaia import _measure_candidates, _STELLAR_BAD_BITS
from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.roman_trace import AbsoluteFlux


BANDS = {"blue": (8300, 9600), "middle": (10800, 13400), "red": (15000, 17500)}


def band_fits(exp, trace, dx, dy):
    """Fit native X centroids relative to the measured stellar translation."""
    shifted = replace(trace, x=trace.x + dx, y=trace.y + dy)
    axis, rows, x, wave, *_ = _sample_trace(shifted, exp.science.shape, 1)
    if axis != "y":
        raise ValueError("Expected P127 to disperse along Y.")
    cols, _, _, data, err, _, valid, _ = _cutout(
        exp.science, exp.error, exp.dq, _STELLAR_BAD_BITS, None, axis, rows, x, np.arange(-5, 6), None)
    for band, (lo, hi) in BANDS.items():
        k = (wave >= lo) & (wave < hi)
        shift, sigma = centroid(data[:, k], cols[:, k] - x[k], err[:, k], valid[:, k])
        yield band, dx + shift, sigma, x[k] - dx, rows[k] - dy


def clean(stars):
    """Require complete fits inside the width and shift bounds in all three bands."""
    valid = np.ones(len(stars), dtype=bool)
    for band in BANDS:
        width = stars[f"{band}_sigma"]
        valid &= (width > .28001) & (width < 1.99999)
        valid &= abs(stars[f"{band}_raw"] - stars["dx"]) < 1.74999
    return stars[valid]


def pointing(matches):
    """Estimate a shared translation from one exposure's prism_stars measurements."""
    frames = {name.rsplit("_", 3)[0] for name in matches["file"]}
    if len(frames) != 1 or not np.all(matches["optmodel_sha256"] == MODEL.sha256):
        raise ValueError("Supply matches from a single exposure of the base P127 model.")
    stars = clean(matches)
    if len(stars) < 3:
        raise ValueError("Need at least three consistent stellar measurements for pointing.")
    residuals = pairs(stars, "middle_raw", "dy")
    for detector in np.unique(stars["detector"]):
        k = stars["detector"] == detector
        residuals[k] -= offsets(detector, stars["x"][k], stars["y"][k]).T
    return np.median(residuals, axis=0)


def locate(exp, response, gaia):
    """Select coherent matches with only the angular projection as a search prior."""
    if exp.element != "P127":
        raise ValueError("Expected a P127 exposure.")
    mapping = _DetectorMap(exp, MODEL)

    def prior(xy):
        return _projection(MODEL, exp.detector, xy, mapping.project(xy))

    candidates, good = _measure_candidates(exp, MODEL, response, gaia, predict=prior)
    if good.sum() < 5:
        return None
    sample = candidates[good]
    sample["v2"], sample["v3"] = mapping.project(pairs(sample, "x", "y")).T
    try:
        stars = select(sample, MODEL)
    except ValueError as exc:
        if str(exc) not in ("No consistent stellar matches.", "Gaia stars do not span the detector."):
            raise
        return None
    stars["date"] = Time(exp.obstime).isot[:10]
    stars["candidates"], stars["quality"] = len(candidates), len(sample)
    # Keep the existing map as a benchmark only. It never enters the fit.
    stars["map_x"], stars["map_y"] = mapping.offsets(pairs(stars, "x", "y")).T
    return stars


@lru_cache(maxsize=1)
def inputs(absflux, catalogue):
    return AbsoluteFlux(absflux), Table.read(catalogue)


def measure(path, absflux, catalogue):
    with open_exposure(path) as exp:
        stars = locate(exp, *inputs(absflux, catalogue))
        if stars is None:
            return None
        traces = MODEL.trace(exp.detector, stars["x"], stars["y"])
        for band in BANDS:
            stars[f"{band}_raw"] = np.nan
            stars[f"{band}_sigma"] = np.nan
        for row, x, y in zip(stars, traces.x, traces.y):
            trace = replace(traces, x=x, y=y)
            for band, center, width, _, _ in band_fits(exp, trace, row["dx"], row["dy"]):
                row[f"{band}_raw"] = center
                row[f"{band}_sigma"] = width
        return stars


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory of L2 exposures")
    parser.add_argument("--prefix", default="r", help="optional exposure filename prefix (allows glob patterns)")
    parser.add_argument("--absflux", type=Path, required=True)
    parser.add_argument("--gaia-catalogue", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    files = sorted(args.data.glob(args.prefix + "*_wfi??_prism_cal.asdf"))
    if not files:
        parser.error("No P127 files found.")
    worker = partial(measure, absflux=args.absflux, catalogue=args.gaia_catalogue)
    tables = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for path, group in zip(files, pool.map(worker, files)):
            if group is not None:
                tables.append(group)
            print(path.name, 0 if group is None else len(group), flush=True)
    matches = vstack(tables)
    print(len(tables), "of", len(files), "detector images,", len(matches), "matches,", len(clean(matches)), "clean")
    matches.write(args.output)
