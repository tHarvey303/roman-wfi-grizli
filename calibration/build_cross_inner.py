"""Fit the two sides of the G150 inner wings from the training manifests."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
from pathlib import Path
import warnings

from astropy.table import Table, vstack
import numpy as np
from scipy import ndimage as ndi

from roman_wfi_grizli.cross_order_sed import continuum
from roman_wfi_grizli.cross_orders import _blocks
from roman_wfi_grizli.products import open_exposure


HERE = Path(__file__).parent
U, V = np.meshgrid(np.arange(-224., 225., 4., dtype=np.float32),
                   np.arange(-128., 2625., 4., dtype=np.float32))


def sample(image, row):
    """Inverse of _Frame.coordinates, sampled at the 4-pixel block centres."""
    a = image[::2, ::2]
    sky = np.nanpercentile(a, 20)+.94*1.05*np.nanmedian(abs(np.diff(a, axis=0)))
    noise = 1.05*np.nanmedian(abs(np.diff(image, axis=0)))
    colour = row["bp_rp"] if not np.ma.is_masked(row["bp_rp"]) else np.nan
    sed, _ = continuum(row["g"], colour, row["j_m"], row["h_m"], row["k_m"])
    h = (row["x1"]-row["x0"])/1350.
    k = (row["y1"]-row["y0"])/1350.
    along = V+.65*h*U
    x = row["x0"]+U*(1.+.55*(k-1.))+h*along
    y = row["y0"]+k*along
    stamp = ndi.map_coordinates(image, [(y-1.5)/4., (x-1.5)/4.], order=1, cval=np.nan)
    return (stamp-sky)/sed[4], sed[2]/sed[4], noise/sed[4]


def read(task):
    path, rows = task
    with open_exposure(path) as exp:
        valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0)
        image = _blocks(exp.science, valid)
    return [sample(image, row) for row in rows]


def fit(stamps, ratio, unc, fx, fy, star):
    """Robust ridge regression at each pixel. Cap the weight of repeat visits."""
    x, y = fx/.4, fy/.22
    colour = np.clip((np.log(ratio)-.14)*2.8, -1., 1.)
    design = np.stack([np.ones_like(x), x, y, x*x, y*y, x*y, colour], axis=1).astype(np.float32)
    weights = np.array([min(1., 5./(star == i).sum()) for i in star])
    keep = np.isfinite(stamps)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        mean = np.nan_to_num(np.nanmedian(stamps, axis=0)).clip(0.)
    # Work in linear units for faint light, approximately log units near the core.
    values = np.arcsinh(np.where(keep, stamps, 0.)/.06)
    center = np.arcsinh(mean/.06)
    out = np.zeros((design.shape[1], *U.shape), np.float32)
    tri = np.triu_indices(design.shape[1])
    products = design[:, tri[0]]*design[:, tri[1]]
    ridge = np.array([.008, .19, .19, .22, .22, .25, .145], np.float32)
    diag = np.arange(len(ridge))
    for start in range(0, len(V), 32):
        rows = slice(start, start+32)
        z = values[:, rows].reshape(len(x), -1)
        valid = keep[:, rows].reshape(len(x), -1)
        level = center[rows].ravel()
        dy = unc.astype(np.float32)[:, None]/(.06+mean[rows].ravel())
        z = z-level
        residual = z
        for _ in range(4):
            w = (valid*weights[:, None]/(.12**2+dy**2+(.65*residual)**2)).astype(np.float32)
            lhs = np.zeros((len(level), len(ridge), len(ridge)), np.float32)
            lhs[:, tri[0], tri[1]] = (products.T@w).T
            lhs[:, tri[1], tri[0]] = lhs[:, tri[0], tri[1]]
            lhs[:, diag, diag] += ridge*np.maximum(50., w.sum(axis=0)[:, None])
            coef = np.linalg.solve(lhs, (design.T@(z*w)).T[..., None])[..., 0].T
            residual = z-design@coef
        coef[0] += level
        out[:, rows] = coef.reshape(len(ridge), *center[rows].shape)
    profile = ndi.gaussian_filter(out, (0., 1.15, .85))
    profile[0] = ndi.gaussian_filter(out[0], (.55, .42))
    # Do not train on the ordinary stellar spectrum. Bridge its central columns.
    mid = profile.shape[2]//2
    t = np.arange(1, 10)/10.
    profile[:, :, mid-4:mid+5] = (profile[:, :, mid-5:mid-4]*(1.-t)+profile[:, :, mid+5:mid+6]*t)
    return np.round(profile*2048.).clip(-32767, 32767).astype(np.int16)


def training():
    extra = Table.read(HERE/"cross_fields.csv")
    # Omit the blended calibration system and all program 1048 test data.
    extra = extra[(extra["sample"] != "test") & (extra["star"] != 1145659681278265344)]
    rows = vstack([Table.read(HERE/"cross_bright_training.csv"), extra])
    return rows[(rows["x0"] > -160.) & (rows["x0"] < 4248.)]


def build(root, fields, output, workers):
    rows = training()
    groups = []
    for name, items in groupby(rows, lambda r: r["file"]):
        path = root/str(int(name[1:6]))/"L2"/name
        groups.append((path if path.exists() else fields/name, list(items)))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stamps, ratio, unc = zip(*(entry for batch in pool.map(read, groups) for entry in batch))
    print(f'{len(stamps)} placements from {len(np.unique(rows["star"]))} stars')
    profile = fit(np.asarray(stamps, np.float32), np.array(ratio), np.array(unc),
                  rows["fx"].data, rows["fy"].data, rows["star"].data)
    np.savez_compressed(output, profile=profile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mast_root", type=Path)
    parser.add_argument("fields", type=Path, help="directory with the additional calibration ASDFs")
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    build(args.mast_root, args.fields, args.output, args.workers)
