"""Compare the inner-wing and previous G150 fits on identical masked columns."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from astropy.table import Table, vstack
import numpy as np

from calibration import validate_cross_bright as bright
from calibration.validate_cross_fronts import cell_rates
from roman_wfi_grizli import cross_orders as co
from roman_wfi_grizli.products import open_exposure


HERE = Path(__file__).parent


def previous(exp, cat, mask, valid, cols, products):
    old = co._model_exposure(exp, cat, 14., True, mask, "hybrid", shape_fit=False)
    rates = cell_rates(old.cleaned, valid, cols)
    prior = cell_rates(exp.science-old.prediction, valid, cols)
    del old
    image = None
    if products:
        old = co._model_exposure(exp, cat, 14., True, None, "hybrid", shape_fit=False)
        image = co._blocks(old.cleaned, valid)
    return rates, prior, image


def diagnostics(exp, test, valid, cols, rates, prior, target, sample):
    stats = bright.measure(exp, test, valid, cols, rates, target, sample)
    s = test.stars[test.stars["star"] == str(target)][0]
    frame = co._Frame(*(s[k] for k in ("x0", "y0", "x1", "y1")))
    u, v = frame.coordinates(cols[::8][None, :]+3.5, np.arange(len(prior))[:, None]*8.+3.5)
    region = (abs(u) > 18.) & (abs(u) <= 60.) & (v > 0.) & (v < 2000.)
    planes = dict(previous=rates, prior=prior, predict=cell_rates(exp.science-test.prediction, valid, cols),
                  hybrid=cell_rates(test.cleaned, valid, cols))
    stats["inner_cells"] = np.isfinite(rates[region]).sum()
    for name, image in planes.items():
        values = abs(image[region]-stats["sky"][0])
        stats["inner_p90_"+name] = np.nanpercentile(values, 90) if stats["inner_cells"][0] >= 50 else np.nan
    return stats


def check(task):
    path, target, sample, root, products = task
    out = root/path.stem
    with open_exposure(path) as exp:
        x = np.arange(exp.science.shape[1])
        hidden = (x%64 >= 16) & (x%64 < 24)
        mask = np.broadcast_to(hidden, exp.science.shape)
        valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0.)
        cat = Table.read(HERE/"cross_fields_stars.csv") if sample == "test" else bright.stars(path.name)
        rates, prior, clean = previous(exp, cat, mask, valid, x[hidden], products)
        test = co._model_exposure(exp, cat, 14., True, mask, "hybrid")
        stats = diagnostics(exp, test, valid, x[hidden], rates, prior, target, sample)
        stats.write(str(out)+"_metrics.csv", overwrite=True)
        print(path.name, "masked", *[round(stats[k][0], 4) for k in (
            "all_p90_previous", "all_p90_hybrid", "center_p90_previous", "center_p90_hybrid",
            "inner_p90_previous", "inner_p90_hybrid", "front_previous", "front_hybrid")], flush=True)
        if products:
            prediction = test.prediction
            del test
            full = co._model_exposure(exp, cat, 14., True, None, "hybrid", background=True)
            np.testing.assert_array_equal(prediction, full.prediction)
            full.write(str(out)+"_cross_orders.fits", overwrite=True)
            np.savez(str(out)+"_display.npz", raw=co._blocks(exp.science, valid),
                     model=co._blocks(full.model, np.ones_like(valid)), previous=clean,
                     hybrid=co._blocks(full.cleaned, valid),
                     sky=co._blocks(full.sky, np.ones_like(valid)),
                     flat=co._blocks(full.cleaned-full.sky, valid),
                     predict=co._blocks(exp.science-full.prediction, valid))
            print(path.name, "full", flush=True)
    return stats


def sample_rows():
    extra = Table.read(HERE/"cross_fields.csv")
    test = extra[extra["sample"] == "test"]
    old = Table.read(bright.SAMPLE)
    return vstack([old[old["sample"] == "reported"], test[old.colnames], old[old["sample"] != "reported"]])


def run(exposures, root, workers=1, products=False):
    root.mkdir(exist_ok=True, parents=True)
    paths = {f.name: f for f in exposures}
    jobs = [(paths[r["file"]], r["star"], r["sample"], root, products)
            for r in sample_rows() if r["file"] in paths]
    if not jobs:
        raise ValueError("No matching validation exposures.")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stats = vstack(list(pool.map(check, jobs)))
    stats.write(root/"cross_shape_metrics.csv", overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposures", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--products", action="store_true", help="save full-data models and plotting arrays")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    run(args.exposures, args.o, args.workers, args.products)
