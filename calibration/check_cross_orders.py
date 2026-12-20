"""Measure cross-order edge residuals on withheld columns and refit with artificial traces."""
import argparse
from dataclasses import replace
from pathlib import Path
import warnings

from astropy.table import Table
import numpy as np
from scipy.special import ndtr

from roman_wfi_grizli.cross_orders import _Frame, _model_exposure
from roman_wfi_grizli.products import open_exposure


def edge_samples(frame, shape, cols):
    """Fixed aperture relative to the GDPS projection, independent of the fit."""
    x = cols[np.abs(cols-frame.x0)<800]
    y = np.arange(max(0, int(frame.y0)-300), min(shape[0], int(frame.y0)+550))
    u, v = frame.coordinates(x[None, :], y[:, None])
    r = abs(u)-200.
    # Approximate leading edge measured on the 1088 template stars.
    dist = v-(-100.+.66*r+.00056*r*r)
    wings = (r > 0) & (r < 420)
    return np.ix_(y, x), wings & (dist > 15) & (dist < 65), wings & (dist > -80) & (dist < -30)


def contrast(pixels, on, off):
    """Difference in median DN/s across the bow in the same detector columns."""
    if not pixels.size:
        return np.nan
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        a = np.nanmedian(np.where(on, pixels, np.nan), axis=0)
        b = np.nanmedian(np.where(off, pixels, np.nan), axis=0)
    valid = np.isfinite(a-b)
    return np.median((a-b)[valid]) if valid.sum() >= 20 else np.nan


def check_edges(exp, catalogue, max_mag, method="empirical"):
    # Two consecutive four-pixel tiles out of sixteen, absent during both
    # shape fitting and local refinement. Validate at native pixel scale.
    cols = np.arange(exp.science.shape[1])
    hidden = (cols%64 >= 16) & (cols%64 < 24)
    mask = np.broadcast_to(hidden, exp.science.shape)
    fit = _model_exposure(exp, catalogue, max_mag, True, mask, method)
    rows = []
    for star in fit.stars:
        if not np.isfinite(star["x0"]):
            continue
        frame = _Frame(*(star[k] for k in ("x0", "y0", "x1", "y1")))
        box, on, off = edge_samples(frame, exp.science.shape, cols[hidden])
        valid = (exp.dq[box] == 0) & (exp.error[box] > 0)
        before, after = [contrast(np.where(valid, im[box], np.nan), on, off)
                         for im in (exp.science, fit.cleaned)]
        if np.isfinite(before):
            rows.append((exp.path.name, star["star"], star["g_mag"], star["x0"], star["y0"],
                         star["used0"], before, after))
    return Table(rows=rows, names=("file", "star", "g_mag", "x0", "y0", "used0", "before", "after"),
                 dtype=("U64", "U20", float, float, float, bool, float, float))


def inject(exp, catalogue, max_mag, method="empirical", *, baseline=None, wings=False, protect=False,
           **options):
    """Difference two complete fits with and without narrow synthetic spectra."""
    if baseline is None:
        baseline = _model_exposure(exp, catalogue, max_mag, True, None, method, **options)
    data = exp.science.copy()
    probes = []
    for star in baseline.stars:
        wide = wings and star["used_wide"]
        if not (star["used0"] or wide):
            continue
        samples = []
        if star["used0"]:
            for offset in (-540, -395, -250, 250, 395, 540):
                radius = abs(offset)-200.
                samples.append((offset, -55.+.66*radius+.00056*radius**2))
        if wide:
            samples.extend((offset, dy) for dy in (-1850, -850, 1000, 1700, 2650, 3400)
                           for offset in (-360, -110, 110, 360))
        for offset, dy in samples:
            x = star["x0"]+offset
            y = int(round(star["y0"]+dy))
            if not (20 < x < data.shape[1]-20 and 180 < y < data.shape[0]-180):
                continue
            if any(abs(x-p[0]) < 40 and abs(y-p[1]) < 380 for p in probes):
                continue
            row = np.arange(-175, 176)
            col = np.arange(-10, 11)
            idx = np.ix_(y+row, round(x)+col)
            if np.mean(exp.dq[idx] == 0) < .85:
                continue
            z = col[None, :]+round(x)-x-.012*row[:, None]
            profile = ndtr((z+.5)/1.2)-ndtr((z-.5)/1.2)
            line = np.exp(-.5*(row/2.)**2)
            rate = .25 + 1.5*line
            data[idx] += rate[:, None]*profile
            probes.append((x, y, idx, profile, rate, line))
    mask = None
    if protect:
        mask = np.zeros(data.shape, dtype=bool)
        for _, _, idx, *_ in probes:
            mask[idx] = True
        baseline = _model_exposure(exp, catalogue, max_mag, True, mask, method, **options)
    refit = _model_exposure(replace(exp, science=data), catalogue, max_mag, True, mask, method, **options)
    if protect:
        np.testing.assert_array_equal(baseline.model, refit.model)
    rows = []
    for x, y, idx, profile, rate, line in probes:
        # Fit the differential pixels with the known profile and a free sky
        # per row. Compare only bins with sufficient good-pixel coverage.
        pixels = refit.cleaned[idx]-baseline.cleaned[idx]
        good = (exp.dq[idx] == 0) & np.isfinite(pixels)
        weights = np.where(good, profile - (profile*good).sum(axis=1, keepdims=True) /
                           good.sum(axis=1, keepdims=True).clip(min=1), 0.)
        norm = (profile*weights).sum(axis=1)
        keep = norm > .08
        recovered = (np.where(good, pixels, 0.)*weights).sum(axis=1)/np.maximum(norm, .001)
        cont = np.median(recovered[keep & (line < .001)])
        if (line[keep]**2).sum() < 1:
            continue
        amplitude = line[keep]@(recovered[keep]-cont)/(line[keep]@line[keep])
        rows.append((exp.path.name, x, y, cont/.25, amplitude/1.5))
    return Table(rows=rows, names=("file", "x", "y", "continuum_ratio", "line_ratio"),
                 dtype=("U64", float, float, float, float))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposure", type=Path)
    parser.add_argument("catalogue", type=Path)
    parser.add_argument("output", type=Path, help="directory for diagnostics")
    parser.add_argument("--max-mag", type=float, default=14.)
    parser.add_argument("--method", choices=("empirical", "predict", "hybrid"), default="empirical")
    parser.add_argument("--inject", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    with open_exposure(args.exposure) as exp:
        for name, function in (("edges", check_edges), ("injections", inject)):
            if name == "injections" and not args.inject:
                continue
            result = function(exp, args.catalogue, args.max_mag, args.method)
            result.write(args.output/f"{exp.path.stem}_{name}.csv", overwrite=True)
            print(result, flush=True)
