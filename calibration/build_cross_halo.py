"""Measure the diffuse light around order two in program 1088 G150 exposures."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import warnings

from astropy.table import Table
import numpy as np
from scipy import ndimage as ndi

from roman_wfi_grizli.cross_order_halo import HaloFrame, START, STEP
from roman_wfi_grizli.cross_order_response import ramp
from roman_wfi_grizli.cross_orders import _blocks
from roman_wfi_grizli.products import open_exposure


MANIFEST = Path(__file__).with_name("cross_halo_training.csv")
U, V = np.meshgrid(np.arange(0., 1081., STEP), np.arange(START, 1561., STEP))


def measure(image, stars):
    """Sample each side separately. Use the far wings to remove the local sky."""
    stamps = []
    sky = np.nanmedian(image[::5, ::5])
    filtered = ndi.median_filter(np.nan_to_num(image, nan=sky), size=(3, 7))
    filtered[~np.isfinite(image)] = np.nan
    for s in stars:
        frame = HaloFrame(*(s[k] for k in ("x2", "y2", "slope", "scale")))
        y = frame.y2 + frame.scale*V
        fnu = 1024.*10**(-.4*s["h_m"])
        for sign in (-1, 1):
            x = frame.x2 + sign*U + frame.slope*frame.scale*V
            data = ndi.map_coordinates(filtered, [(y-1.5)/4., (x-1.5)/4.], order=1, cval=np.nan)
            if np.isfinite(data[:, -23:]).sum() < 450:
                continue
            edge = np.nanmedian(data[:, -23:], axis=1)
            w = np.isfinite(edge)
            smooth = ndi.gaussian_filter1d(np.where(w, edge-sky, 0.), 10.)
            smooth /= np.maximum(.05, ndi.gaussian_filter1d(w.astype(float), 10.))
            stamps.append((data-sky-smooth[:, None])/fnu)
    return stamps


def read(task):
    path, rows = task
    with open_exposure(path) as exp:
        valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0)
        image = _blocks(exp.science, valid)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        return measure(image, rows)


def combine(stamps):
    """Clip overlapping spectra and constrain the profile to broad scales."""
    stamps = np.stack(stamps)
    center = np.nanmedian(stamps, axis=0)
    for _ in range(3):
        w = 1./(1.+((stamps-center)/(.05+.35*abs(center)))**2)
        center = np.nansum(stamps*w, axis=0)/np.nansum(w, axis=0).clip(.01)
    # Interpolate the diffuse light through the unresolved ordinary order.
    center[:, :4] = center[:, 4:5]
    profile = ndi.gaussian_filter(center, (2.1, 1.5))
    profile *= ramp(U, 840., 560.)*ramp(V, 1500., 1050.)
    profile *= ramp(profile, .005, .029)
    return np.round(profile[:, :72]*20000).clip(0, 65535).astype(np.uint16)


def build(root, output, workers):
    stars = Table.read(MANIFEST)
    groups = [(root/"1088"/"L2"/name, list(rows)) for name, rows in groupby(stars, lambda s: s["file"])]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stamps = [stamp for group in pool.map(read, groups) for stamp in group]
    print(f"{len(stamps)} wings from {len(groups)} frames")
    np.savez_compressed(output, profile=combine(stamps))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mast_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    build(args.mast_root, args.output, args.workers)
