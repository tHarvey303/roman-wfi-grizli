"""Reproduce the G150 front comparisons on detector columns excluded from both fits.

Run as python -m calibration.validate_cross_fronts from the checkout.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

from astropy.table import Table, vstack
import numpy as np

from calibration.check_cross_orders import contrast, edge_samples
from roman_wfi_grizli import cross_orders as co, gdps
from roman_wfi_grizli.products import open_exposure


HERE = Path(__file__).parent
HOLDOUT = HERE/"cross_front_holdout.csv"
HALO_HOLDOUT = HERE/"cross_halo_holdout.csv"
EXAMPLE = "r0103303001001005001_0003_wfi01_grism_cal.asdf"
EXAMPLE_STARS = [1441079317287477760, 1441063855405214080]


def catalogue(name):
    if name.startswith("r0103301"):
        return HERE/"cross_front_stars.csv"
    return HERE/"cross_response_validation_stars.csv"


def previous(exp, valid):
    """Previous 4-pixel hybrid models, without the new order-two extension."""
    stars = co._candidates(exp, catalogue(exp.path.name), max_mag=14., max_ruwe=None,
                           margin=2200, limit=None, photometry=True)
    stars["fx"], stars["fy"] = gdps.field_angles(exp, stars["ra"], stars["dec"])
    frames = {}
    for r in stars:
        frame = co._project(exp, r["ra"], r["dec"])
        if frame is not None:
            frames[r["star"]] = frame
    grid = co._blocks(exp.science, valid)
    return co._photometric_model(stars, frames, grid.shape, grid, True)[0]


def cell_rates(image, valid, cols):
    """8 × 8 medians on held-out strips, requiring at least 75% coverage."""
    ny = image.shape[0]//8
    pixels = np.where(valid[:8*ny, cols], image[:8*ny, cols], np.nan)
    cells = pixels.reshape(ny, 8, -1, 8).transpose(0, 2, 1, 3).reshape(ny, -1, 64)
    good = np.isfinite(cells).sum(axis=2) >= 48
    b = np.full(good.shape, np.nan)
    b[good] = np.nanmedian(cells[good], axis=1)
    return b


def front(cells, u, v):
    """Measure thin bright/dark residuals, even when the broad step cancels."""
    radius = abs(u)-200.
    dist = v-(-100.+.66*radius+.00056*radius**2)
    band = (abs(u) > 85.) & (abs(u) < 630.) & (dist > -80.) & (dist < 190.)
    # Same-column comparisons 24 pixels apart. A negative signed curvature
    # means a dark lane with respect to the cells on either side.
    pair = (cells[3:]-cells[:-3])[band[3:] & band[:-3]]
    trough = (cells[3:-3]-.5*(cells[:-6]+cells[6:]))[band[3:-3]]
    return np.nanpercentile(abs(pair), 95), np.nanpercentile(trough, 2)


def halo_contrast(cells, x, y, star):
    """Test 448 rows above the halo anchor or the lower detector edge."""
    offset = abs(x-star["x2"])
    start = max(0., star["y2"])
    inner = (offset > 40.) & (offset < 215.)
    outer = (offset > 550.) & (offset < 800.)
    if min(inner.sum(), outer.sum()) < 2:
        return np.nan
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        delta = np.nanmedian(cells[:, inner], axis=1) - np.nanmedian(cells[:, outer], axis=1)
        keep = (y >= start) & (y < start+448.) & np.isfinite(delta)
        return np.median(delta[keep]) if keep.sum() >= 28 else np.nan


def measure(exp, test, old, target_ids):
    cols = np.arange(exp.science.shape[1])
    hidden = (cols%64 >= 16) & (cols%64 < 24)
    cols = cols[hidden]
    valid = (exp.dq == 0) & (exp.error > 0) & np.isfinite(exp.error) & np.isfinite(exp.science)
    arrays = dict(raw=exp.science, previous=exp.science-old, predict=exp.science-test.prediction,
                  hybrid=test.cleaned)
    rates = {k: cell_rates(a, valid, cols) for k, a in arrays.items()}
    x, y = cols[::8]+3.5, np.arange(len(rates["raw"]))*8.+3.5
    results = []
    for sid in target_ids:
        s = test.stars[test.stars["star"] == str(sid)][0]
        frame = co._Frame(*(s[k] for k in ("x0", "y0", "x1", "y1")))
        u, v = frame.coordinates(x[None, :], y[:, None])
        region, on, off = edge_samples(frame, valid.shape, cols)
        row = dict(file=exp.path.name, star=sid, h_est=-2.5*np.log10(s["sed_jy"][4]/1024.),
                   sed_source=s["sed_source"], x0=s["x0"], y0=s["y0"])
        for k, a in arrays.items():
            row["step_"+k] = contrast(np.where(valid[region], a[region], np.nan), on, off)
            row["front_"+k], row["trough_"+k] = front(rates[k], u, v)
        results.append(row)
    halos = []
    for s in test.stars:
        if not s["used2"] or s["used0"] or s["used1"]:
            continue
        h = -2.5*np.log10(s["sed_jy"][4]/1024.)
        if h < 10.5:
            values = [halo_contrast(b, x, y, s) for b in rates.values()]
            halos.append((exp.path.name, int(s["star"]), h, s["x2"], s["y2"], *values))
    return Table(rows=results) if results else None, halos


def check(task):
    path, ids, output, products = task
    out = output/(path.stem+"_fronts.csv")
    with open_exposure(path) as exp:
        x = np.arange(exp.science.shape[1])
        mask = np.broadcast_to((x%64 >= 16) & (x%64 < 24), exp.science.shape)
        test = co._model_exposure(exp, catalogue(path.name), 14., True, mask, "hybrid", wide_field=False)
        old = co._render(previous(exp, test.valid), exp.science.shape)
        data, halos = measure(exp, test, old, ids)
        if data is not None:
            data.write(out, overwrite=True)
        del test, old
        if products:
            full = co._model_exposure(exp, catalogue(path.name), 14., True, None, "hybrid", wide_field=False)
            full.write(output/(path.stem+"_cross_orders.fits"), overwrite=True)
            np.save(output/(path.stem+"_previous.npy"), previous(exp, full.valid))
    print(path.name, "complete", flush=True)
    return data, halos


def tasks(exposures, output, products, halo_sample=False):
    if halo_sample:
        expected = {r["file"]: [] for r in Table.read(HALO_HOLDOUT)}
    else:
        expected = {r["file"]: [r["star"]] for r in Table.read(HOLDOUT)}
        expected[EXAMPLE] = EXAMPLE_STARS
    return [(f, expected[f.name], output, products) for f in exposures if f.name in expected]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposures", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--halo-sample", action="store_true", help="evaluate the separate bright halo sample")
    parser.add_argument("--products", action="store_true", help="also save full-data FITS and old model grids")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    args.o.mkdir(parents=True, exist_ok=True)
    jobs = tasks(args.exposures, args.o, args.products, args.halo_sample)
    if not jobs:
        parser.error("No exposure matches the validation fields.")
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        results, halos = zip(*pool.map(check, jobs))
    rows = [r for group in halos for r in group]
    if args.halo_sample:
        primary = {(r["file"], r["star"]) for r in Table.read(HALO_HOLDOUT)}
        rows = [r for r in rows if r[:2] in primary]
        if len(rows) != len(jobs):
            raise ValueError("A requested bright star has no separate halo prediction.")
    else:
        vstack(results).write(args.o/"fronts.csv", overwrite=True)
    if rows:
        columns = ("file", "star", "h_est", "x2", "y2", "raw", "previous", "predict", "hybrid")
        Table(rows=rows, names=columns).write(args.o/"halos.csv", overwrite=True)
