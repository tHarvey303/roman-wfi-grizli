"""Test whether recurring G150 residuals transfer between unrelated stars.

This is a calibration experiment on the primary star of each image. The
additional fit is optional and requires a star ID in the public API.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

from astropy.table import Table
from astropy.io import fits
import numpy as np
from scipy import ndimage as ndi

from calibration import validate_cross_bright as bright
from roman_wfi_grizli.cross_order_stack import U, V, adjust, align
from roman_wfi_grizli import cross_orders as co
from roman_wfi_grizli.cross_order_response import ramp
from roman_wfi_grizli.products import open_exposure


HERE = Path(__file__).parent


def calibration_rows():
    t = Table.read(HERE/"cross_fields.csv")
    return t[(t["sample"] != "test") & (t["star"] != 1145659681278265344)]


def measure(task):
    path, row, root, training = task
    fields = path.name.startswith(("r01012", "r01013", "r01014", "r01048"))
    cat = Table.read(HERE/"cross_fields_stars.csv") if fields else bright.stars(path.name)
    with open_exposure(path) as exp:
        ny, nx = exp.science.shape
        cols = np.arange(nx)
        hidden = (cols%64 >= 16) & (cols%64 < 24)
        mask = None if training else np.broadcast_to(hidden, exp.science.shape)
        res = co._model_exposure(exp, cat, 14., True, mask, "hybrid", background=True)
        s = res.stars[res.stars["star"] == str(row["star"])][0]
        record = dict(model=co._blocks(res.model, np.ones_like(res.valid)),
                      flat=co._blocks(res.cleaned-res.sky, res.valid), flux=s["sed_jy"][4])
        if not training:
            valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0.)
            idx = np.ix_(np.arange(ny//8*8), cols[hidden])
            # Held-out science is only used for scoring. Keep the native
            # model for the same final pixel limit as cross_order_stack.update.
            record["raw"] = np.where(valid[idx], exp.science[idx], np.nan)
            record["native"] = res.model[idx]
            record["frame"] = [s[k] for k in ("x0", "y0", "x1", "y1")]
        np.savez(root/(path.name+(".npz" if training else ".masked.npz")), **record)


def learn(root, rows):
    """Combine repeats before fitting a robust common, signed residual."""
    visits = []
    for row in rows:
        frame = co._Frame(*(row[k] for k in ("x0", "y0", "x1", "y1")))
        with np.load(root/(row["file"]+".npz")) as f:
            visits.append([align(f[k], frame)/f["flux"] for k in ("model", "flat")])
    visits = np.asarray(visits)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", "All-NaN slice")
        data = np.array([np.nanmedian(visits[rows["star"] == sid], axis=0)
                         for sid in np.unique(rows["star"])])
        z = data[:, 1]/(.04+data[:, 0])**.65
        center = np.nanmedian(z, axis=0)
        mad = 1.48*np.nanmedian(abs(z-center), axis=0)
    for _ in range(2):
        w = 1./(1.+((z-center)/(2*mad+.04))**2)
        center = np.nansum(z*w, axis=0)/np.nansum(w, axis=0).clip(.01)
    count = np.isfinite(z).sum(axis=0)
    snr = np.sqrt(count)*abs(center)/(.01+mad)
    weight = np.nan_to_num(snr**2/(2.+snr**2))
    template = ndi.gaussian_filter(np.nan_to_num(center)*weight, (1.6, .95))
    return (template*ramp(count, 3., 8.)*ramp(abs(U), 19., 40.)*ramp(abs(U), 365., 225.)
            * ramp(V, -180., -30.)*ramp(V, 2310., 2000.))


def check(root, row, template):
    with np.load(root/(row["file"]+".masked.npz")) as data:
        frame = co._Frame(*data["frame"])
        model, obs = (align(data[k], frame)/data["flux"] for k in ("model", "flat"))
        # The unmasked rate at these locations is used for scoring only.
        truth, native, flux = data["raw"], data["native"], data["flux"]
    fixed, adjusted = adjust(template, model, obs)
    y = np.arange(truth.shape[0])
    x = np.arange(truth.shape[1])//8*64+16+np.arange(truth.shape[1])%8
    u, v = frame.coordinates(x, y[:, None])
    coords = [(v+260.)/4., (u+408.)/4.]
    a, b = frame.coordinates(x[::8]+3.5, y[::8, None]+3.5)
    regions = bright.wing_regions(a, b)
    regions["inner"] = (abs(a) > 18.) & (abs(a) <= 60.) & (b > 0.) & (b < 2000.)
    result = dict(file=row["file"], sample=row["sample"], star=row["star"])
    for label, correction in (("current", None), ("fixed", fixed), ("aligned", adjusted)):
        fitted = native
        if correction is not None:
            change = ndi.map_coordinates(np.nan_to_num(correction)*flux, coords, order=1)
            change[:, abs(x-int(frame.x0)) > 660] = 0.
            fitted = native+np.clip(change.astype(native.dtype), -.5*native, .5*native)
        data = truth-fitted
        cells = data.reshape(len(y)//8, 8, -1, 8).transpose(0, 2, 1, 3).reshape(len(y)//8, -1, 64)
        keep = np.isfinite(cells).sum(axis=2) >= 48
        rate = np.full(a.shape, np.nan)
        rate[keep] = np.nanmedian(cells[keep], axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            result["front_"+label], result["trough_"+label] = bright.front(rate, a, b)
        for name, region in regions.items():
            values = abs(rate[keep & region]-row["sky"])
            result[name+"_"+label] = np.percentile(values, 90) if len(values) >= 50 else np.nan
    return result


def compare(root, metrics):
    template = learn(root, calibration_rows())
    np.savez_compressed(root/"residual_template.npz", profile=template)
    scores = Table(rows=[check(root, r, template) for r in metrics])
    # Guard against comparing different masks, catalogues or calibrations.
    for zone in ("inner", "center", "outer", "all", "below", "above", "front", "trough"):
        key = zone if zone in ("front", "trough") else zone+"_p90"
        np.testing.assert_allclose(scores[zone+"_current"], metrics[key+"_hybrid"],
                                   atol=2.e-6, equal_nan=True, err_msg="Baseline mismatch for "+zone)
    scores.write(root/"cross_stack_metrics.csv", overwrite=True)
    return scores


def product(task):
    """Run the optional fit and write a separate product for the gallery."""
    path, row, root = task
    with fits.open(root.parent/(path.stem+"_cross_orders.fits")) as original:
        stars = Table(original["STARS"].data)
        if not stars["used_inner"][stars["star"] == str(row["star"])].any():
            print(f"{path.name} has no inner profile on this detector", flush=True)
            return
    fields = row["sample"] == "test"
    catalogue = Table.read(HERE/"cross_fields_stars.csv") if fields else bright.stars(path.name)
    result = co.model_cross_orders(path, catalogue=catalogue, method="hybrid", background=True,
                                   residual_star=str(row["star"]))
    result.write(root/(path.stem+"_cross_orders.fits"), overwrite=True)
    np.save(root/(path.stem+"_residual.npy"), co._blocks(result.cleaned, result.valid))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path, help="cross_shape_metrics.csv from the same validation images")
    parser.add_argument("exposures", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--products", action="store_true", help="also save FITS using the bundled ridge template")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    args.o.mkdir(exist_ok=True, parents=True)
    inputs = {path.name: path for path in args.exposures}
    metrics = Table.read(args.metrics)
    jobs = [(inputs[r["file"]], r, args.o, train)
            for train, rows in [(True, calibration_rows()), (False, metrics)] for r in rows]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(measure, jobs))
    compare(args.o, metrics)
    if args.products:
        folder = args.metrics.parent/"ridges"
        folder.mkdir(exist_ok=True)
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            list(pool.map(product, [(inputs[r["file"]], r, folder) for r in metrics]))
