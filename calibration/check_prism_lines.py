"""Check per-SCA P127 Y positions with held-out EDF-N H-alpha stacks."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import cache, partial
from pathlib import Path

from astropy.table import Table, unique
import numpy as np

from build_maps import DETECTORS
from check_prism_targets import fit_line, galaxies, stamp
from prism_quadratic import MODEL, offsets
from roman_wfi_grizli.field import _DetectorMap
from roman_wfi_grizli.products import open_exposure


@cache
def catalogue(path):
    return galaxies(path)


def cutouts(row, data, catalogues):
    cat = catalogue(catalogues)
    with open_exposure(data / row["file"], lazy=True) as exp:
        mapping = _DetectorMap(exp, MODEL)
        ra, dec = exp.wcs(2043.5, 2043.5)
        near = cat[(abs(cat["right_ascension"] - ra) < .23) & (abs(cat["declination"] - dec) < .11)]
        if not len(near):
            return []
        x, y = exp.wcs.invert(near["right_ascension"], near["declination"], with_bounding_box=False)
        point = np.array([row["point_x"], row["point_y"]])
        # Both sets of predictions use only the other detectors for pointing.
        map_point = np.array([row["middle_raw"] - row["map_x"] - row["registered_x"],
                              row["dy"] - row["map_y"] - row["registered_y"]])
        results = []
        for galaxy, sx, sy in zip(near, np.atleast_1d(x), np.atleast_1d(y)):
            if not exp.on_detector(sx, sy):
                continue
            wave = 6564.61 * (1 + galaxy["desi_z"])
            raw = MODEL.trace(exp.detector, sx, sy, wavelength=[wave])
            xy = np.array([raw.x[0], raw.y[0]])
            pred = xy + [offsets(exp.detector, sx, sy) + point, mapping.offset(sx, sy) + map_point]
            if np.all((pred >= 19) & (pred < 4069)):
                images = [stamp(exp, *position) for position in pred]
                results.append((exp.detector, galaxy["object_id"], images))
    return results


def summarize(results, output):
    chips, ids, images = map(np.asarray, zip(*results))
    rng = np.random.default_rng(42)
    rows = []
    for detector in DETECTORS:
        k = chips == detector
        objects = np.unique(ids[k])
        groups = [np.flatnonzero(k & (ids == obj)) for obj in objects]
        stack = np.nanmedian(images[k], axis=0)
        fits = [fit_line(image) for image in stack]
        draws = []
        for _ in range(150):
            idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
            draws.append(fit_line(np.nanmedian(images[idx, 0], axis=0))[3])
        low, high = np.percentile(draws, [16, 84])
        rows.append((detector, k.sum(), len(groups), *np.round([*fits[0][2:4], low, high, *fits[1][2:4]], 4)))
    table = Table(rows=rows, names=["detector", "spectra", "galaxies", "quad_x", "quad_y",
                                    "quad_y_p16", "quad_y_p84", "registered_x", "registered_y"])
    print(len(images), "spectra of", len(set(ids)), "different galaxies")
    print(table)
    table.write(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="programme 1042 L2 directory")
    parser.add_argument("--residuals", type=Path, required=True, help="stellar residuals from the quadratic fit")
    parser.add_argument("--catalogues", type=Path, required=True, help="EDF-N Euclid and DESI catalogues")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    stars = Table.read(args.residuals)
    inputs = unique(stars[stars["field"] == "edfn"], keys="file")
    worker = partial(cutouts, data=args.data, catalogues=args.catalogues)
    results = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, group in enumerate(pool.map(worker, map(dict, inputs)), 1):
            results.extend(group)
            if i % 100 == 0:
                print(i, "detector images,", len(results), "cutouts", flush=True)
    summarize(results, args.output)
