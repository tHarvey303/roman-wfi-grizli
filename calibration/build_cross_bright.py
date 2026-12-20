"""Rebuild the broad G150 profile measured on bright stars in 1042 and 1088."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import warnings

from astropy.table import Table
import numpy as np
from scipy import ndimage as ndi

from roman_wfi_grizli.cross_order_response import ramp
from roman_wfi_grizli.cross_orders import _blocks
from roman_wfi_grizli.products import open_exposure


MANIFEST = Path(__file__).with_name("cross_bright_training.csv")
U, V = np.meshgrid(np.arange(0., 1488., 16.), np.arange(-3904., 5424., 16.))


def measure(image, stars):
    """Fold the two sides in the same coordinates as the bow calibration."""
    sample = image[::2, ::2]
    noise = 1.05*np.nanmedian(abs(np.diff(sample, axis=0)))
    sky = np.nanpercentile(sample, 20)+.94*noise
    data = ndi.median_filter(np.nan_to_num(image, nan=sky), (3, 5))-sky
    data[~np.isfinite(image)] = np.nan
    stamps = []
    for r in stars:
        flux = 1024.*10**(-.4*r["h_m"])
        h, k = (r["x1"]-r["x0"])/1350., (r["y1"]-r["y0"])/1350.
        for side in (-1, 1):
            u = side*U
            along = V+.65*h*u
            x = r["x0"]+u*(1.+.55*(k-1.))+h*along
            y = r["y0"]+k*along
            values = ndi.map_coordinates(data, [(y-1.5)/4., (x-1.5)/4.], order=1, cval=np.nan)
            if np.isfinite(values).sum() >= 800:
                stamps.append((values/flux, flux))
    return stamps


def read(task):
    path, rows = task
    with open_exposure(path) as exp:
        valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0)
        image = _blocks(exp.science, valid)
    return measure(image, rows)


def combine(stamps, flux):
    """Estimate a conservative floor beneath the higher-resolution response."""
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        center = np.nanmedian(stamps, axis=0)
    for _ in range(4):
        scale = .008+.015/flux[:, None, None]+.20*abs(center)
        weight = 1./(scale**2+(stamps-center)**2)
        center = np.nansum(stamps*weight, axis=0)/np.nansum(weight, axis=0).clip(.01)
    # Fill across the narrow ordinary spectrum. Taper areas with poor
    # coverage at the extremes of the folded stack.
    center[:, :2] = center[:, 2:3]
    profile = ndi.gaussian_filter(center, (1.6, .88))
    profile *= ramp(U, 1390., 920.)*ramp(V, -3740., -3150.)*ramp(V, 5100., 4440.)
    profile *= 1.-ramp(V, 2350., 3250.)*ramp(U, 440., 990.)
    profile *= 1.-ramp(V, -1990., -2730.)*ramp(U, 350., 770.)
    profile *= ramp(profile, .003, .022)
    # Prefer the existing chromatic model at sharp edges and inside the
    # two bows. A blurred edge here would otherwise introduce a dark lane.
    a = U-200.
    d = V+100.-.66*a-.00056*a*a
    bow = ramp(d, -120., 90.)*ramp(V, 2200., 1890.)*ramp(U, 24., 110.)*ramp(U, 819., 656.)
    edge = ramp(d, -140., -65.)*ramp(d, 135., 90.)*ramp(U, 70., 260.)
    profile *= 1.-.47*bow
    profile *= 1.-.48*edge
    return np.round(profile*8000.).clip(0, 65535).astype(np.uint16)


def build(root, output, workers):
    table = Table.read(MANIFEST)
    groups = [(root/str(int(f[1:6]))/"L2"/f, list(rows)) for f, rows in groupby(table, lambda r: r["file"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stamps, flux = zip(*(entry for group in pool.map(read, groups) for entry in group))
    print(f"{len(stamps)} wings from {len(groups)} frames")
    np.savez_compressed(output, profile=combine(np.stack(stamps), np.array(flux)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mast_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    build(args.mast_root, args.output, args.workers)
