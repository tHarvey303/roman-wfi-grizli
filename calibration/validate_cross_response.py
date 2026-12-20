"""Validate the chromatic G150 response on detector columns excluded from fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

from astropy.table import Table, vstack
import numpy as np

from roman_wfi_grizli import cross_orders as co, gdps
from roman_wfi_grizli.products import open_exposure


METHODS = ("raw", "empirical", "gaia", "predict", "hybrid")
METRICS = ("edge", "fan", "bow50", "bow90", "fan50", "fan90")
CATALOGUE = Path(__file__).with_name("cross_response_validation_stars.csv")


def _contrast(pixels, on, off):
    """Signed across-edge contrast on the same hidden columns."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        a = np.nanmedian(np.where(on, pixels, np.nan), axis=1)
        b = np.nanmedian(np.where(off, pixels, np.nan), axis=1)
        if np.isfinite(a[0]-b[0]).sum() >= 6:
            return np.nanmedian(a-b, axis=1)
    return np.full(len(pixels), np.nan)


def measure(frame, images, hidden):
    """A fixed aperture and a separate test of small-scale residual structure."""
    region = frame.region(images.shape[1:])
    u, v = co._grid(region, frame)
    cols = hidden[region[1]]
    pixels = images[:, region[0], region[1]][:, :, cols]
    u = abs(u[:, cols])
    v = v[:, cols]
    r = u-200.
    dist = v-(-100.+.66*r+.00056*r*r)
    wings = (r > 0) & (r < 420.)
    edge = _contrast(pixels, wings & (dist > 15.) & (dist < 65.),
                     wings & (dist > -80.) & (dist < -30.))
    # Compare the broad upper fan against the outskirts in the same rows.
    # Require six hidden cells in both apertures and at least 40 rows.
    inside = (u > 150.) & (u < 410.) & (v > 1000.) & (v < 1650.)
    outside = (u > 880.) & (u < 1100.) & (v > 1000.) & (v < 1650.)
    ok = np.isfinite(pixels[0])
    overlap = ((inside & ok).sum(axis=1) >= 6) & ((outside & ok).sum(axis=1) >= 6)
    if overlap.sum() >= 40:
        fan_step = _contrast(pixels[:, overlap].transpose(0, 2, 1), inside[overlap].T, outside[overlap].T)
    else:
        fan_step = np.full(len(pixels), np.nan)
    values = [edge, fan_step]
    # A 96-pixel difference cancels a pedestal. Only count pairs fully in
    # the aperture. Absolute differences include photon and read noise.
    gap = 24
    diff = abs(pixels[:, gap:]-pixels[:, :-gap])
    bow = (u > 105) & (u < 645) & (dist > -80) & (dist < 440)
    fan = (u > 105) & (u < 580) & (v > 810) & (v < 1900)
    for aperture in (bow, fan):
        sample = diff[:, aperture[gap:] & aperture[:-gap] & np.isfinite(diff[0])]
        if sample.shape[1] >= 250:
            values.extend(np.percentile(sample, [50, 90], axis=1))
        else:
            values.extend(np.full((2, len(images)), np.nan))
    return np.ravel(values)


def check(filename):
    with open_exposure(filename) as exp:
        stars = co._candidates(exp, CATALOGUE, max_mag=14., max_ruwe=None, margin=2200,
                               limit=None, photometry=True)
        if not len(stars):
            return None
        stars["fx"], stars["fy"] = gdps.field_angles(exp, stars["ra"], stars["dec"])
        frames = {}
        for star in stars:
            frame = co._project(exp, star["ra"], star["dec"])
            if frame is not None:
                frames[star["star"]] = frame
        good = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0)
        raw = co._blocks(exp.science, good)
    hidden = np.isin(np.arange(raw.shape[1]) % 16, [4, 5])
    fit = raw.copy()
    fit[:, hidden] = np.nan
    empirical, _ = co._solve(fit, frames, True)
    optical = stars.copy()
    for key in ("j_m", "h_m", "k_m"):
        optical[key] = np.nan
    gaia, _, _ = co._photometric_model(optical, frames, raw.shape)
    hybrid, catalog, prediction = co._photometric_model(stars, frames, raw.shape, fit, True)
    images = np.stack([raw, raw-empirical, raw-gaia, raw-prediction, raw-hybrid])
    rows = []
    for star in catalog:
        if star["star"] not in frames:
            continue
        frame = frames[star["star"]]
        h = star["sed_jy"][4]
        h_mag = -2.5*np.log10(h/1024.) if h > 0 else np.nan
        vals = measure(frame, images, hidden)
        rows.append((filename.name, star["star"], star["g_mag"], h_mag, star["sed_source"],
                     frame.x0, frame.y0, *vals))
    if not rows:
        return None
    names = ["file", "star", "g_mag", "h_est", "sed_source", "x0", "y0"]
    names.extend(f"{metric}_{key}" for metric in METRICS for key in METHODS)
    return Table(rows=rows, names=names)


def summary(table):
    for program in ("01061", "01033"):
        group = table[np.char.startswith(table["file"].data, "r"+program)]
        if not len(group):
            continue
        print(program, len(set(group["file"])), "detectors/exposures")
        for label, good in [("H < 10.5", group["h_est"] < 10.5), ("All", np.ones(len(group), bool))]:
            sample = group[good & np.isfinite(group["edge_raw"]) & (group["edge_raw"] != 0)]
            if not len(sample):
                continue
            print(label, len(sample), "edges from", len(set(sample["star"])), "stars")
            for key in METHODS[1:]:
                ratio = abs(sample[f"edge_{key}"]/sample["edge_raw"])
                print(f"  {key:10s} {100*(1-np.median(ratio)):6.2f}% decrease   {(ratio<1).sum()} improved")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposures", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results = [r for r in pool.map(check, args.exposures) if r is not None]
    if not results:
        parser.error("No exposure matches the validation fields.")
    combined = vstack(results)
    combined.write(args.o, overwrite=True)
    summary(combined)
