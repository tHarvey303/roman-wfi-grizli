"""Measure residual trace shape from native pixels, independently of display binning."""

import argparse
from dataclasses import replace
from pathlib import Path

from astropy.io import fits
from astropy.table import Table
import numpy as np
from scipy.optimize import least_squares
from scipy.special import ndtr

from roman_wfi_grizli import fit_registration
from roman_wfi_grizli.extraction import _cutout, _sample_trace
from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.roman_trace import _bundled_model, _model_xy


def centroid(pixels, distance, rms, valid):
    """Fit one shift and width, allowing independent sky and flux in every row."""
    good = valid & np.isfinite(pixels) & np.isfinite(rms) & (rms > 0) & (abs(distance) < 4)
    rows = (good.sum(axis=0) >= 6) & ((good & (abs(distance) <= 1.5)).sum(axis=0) >= 2)
    if rows.sum() < 6:
        return np.nan, np.nan
    good = good[:, rows]
    weights = np.where(good, 1./rms[:, rows]**2, 0.)
    x = distance[:, rows]

    def subtract_mean(values):
        return values - (values * weights).sum(axis=0) / weights.sum(axis=0)

    values = subtract_mean(np.where(good, pixels[:, rows], 0.))

    def residual(params):
        offset, sigma = params
        dx = x - offset
        profile = subtract_mean(ndtr((dx+.5)/sigma) - ndtr((dx-.5)/sigma))
        rate = (profile*values*weights).sum(axis=0) / (profile**2*weights).sum(axis=0)
        return ((values - rate*profile)*np.sqrt(weights))[good]

    fit = least_squares(residual, [0., .8], bounds=([-1.75, .28], [1.75, 2.]),
                        loss="soft_l1", f_scale=2.)
    return fit.x if fit.success else (np.nan, np.nan)


def measure(wave, trace_x, detector_x, values, rms, valid, edges):
    for lo, hi in zip(edges, edges[1:]):
        k = (wave >= lo) & (wave < hi)
        if not k.any():
            continue
        dx = detector_x[:, k] - trace_x[k]
        shift, sigma = centroid(values[:, k], dx, rms[:, k], valid[:, k])
        yield .5*(lo+hi), np.median(trace_x[k]), shift, sigma


def stars(data, table, edges):
    model = _bundled_model("G150", "gdps")
    accepted = table[np.asarray(table["accepted"], str) == "True"]
    if not np.all(accepted["optmodel_sha256"] == model.sha256):
        raise ValueError("Expected GDPS stellar registrations.")
    for group in accepted.group_by("file").groups:
        filename = group["file"][0]
        with open_exposure(data / filename) as exp:
            xy = np.column_stack((group["x"], group["y"]))
            shifts = np.column_stack((group["dx"], group["dy"]))
            fit = fit_registration(model, exp.detector, exp.wcs, xy, shifts)
            for star, pos, (dx, dy) in zip(group, xy, fit.offsets(xy)):
                ref = _model_xy(exp, model, pos, (star["ra"], star["dec"]))
                trace = model.trace(exp.detector, *ref)
                trace = replace(trace, x=trace.x+dx, y=trace.y+dy)
                axis, along, cross, wave, *_ = _sample_trace(trace, exp.science.shape, 1)
                x, _, _, signal, rms, _, valid, _ = _cutout(
                    exp.science, exp.error, exp.dq, 515, None, axis, along, cross, np.arange(-5, 6), None)
                for row in measure(wave, cross, x, signal, rms, valid, edges):
                    yield filename, exp.detector, str(star["star"]), *row


def target(path, edges):
    with fits.open(path) as hdus:
        hdu = hdus["SPECTRUM", 1]
        t = hdu.data
        signal = hdus["SCIENCE"].data - hdus["CONTAMINATION"].data - t["background"]
        for row in measure(t["wavelength"], t["x"], hdus["DETECTOR_X"].data, signal,
                           hdus["ERROR"].data, hdus["VALID"].data.astype(bool), edges):
            yield hdu.header["EXPOSURE"], hdu.header["DETECTOR"], "target", *row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="directory of L2 exposures")
    parser.add_argument("--matches", type=Path, required=True, help="GDPS Gaia measurements CSV")
    parser.add_argument("--spectrum", type=Path, help="optional single-exposure target FITS")
    parser.add_argument("--bins", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    edges = np.linspace(10250., 18750., args.bins + 1)
    rows = list(stars(args.data, Table.read(args.matches), edges))
    if args.spectrum:
        rows.extend(target(args.spectrum, edges))
    result = Table(rows=rows, names=["file", "detector", "source", "wave", "trace_x", "dx", "sigma"])
    result.write(args.output)
