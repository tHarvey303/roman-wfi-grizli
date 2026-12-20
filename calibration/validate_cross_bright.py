"""Measure the wide G150 response on withheld columns and injected spectra."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import warnings

from astropy.table import Table, vstack
import numpy as np

from calibration.check_cross_orders import inject
from calibration.validate_cross_fronts import catalogue, cell_rates, front
from roman_wfi_grizli import cross_orders as co
from roman_wfi_grizli.products import open_exposure


HERE = Path(__file__).parent
SAMPLE = HERE/"cross_bright_validation.csv"


def stars(name):
    """Add the previously excluded bright sources with no measured motion."""
    return vstack([Table.read(catalogue(name)), Table.read(HERE/"cross_bright_static_stars.csv")])


def previous(exp, mask, valid, cols, products):
    """Reproduce the two-pixel fit with the original published catalogue."""
    old = co._model_exposure(exp, catalogue(exp.path.name), 14., True, mask, "hybrid", wide_field=False)
    rates = cell_rates(old.cleaned, valid, cols)
    del old
    if products:
        old = co._model_exposure(exp, catalogue(exp.path.name), 14., True, None, "hybrid", wide_field=False)
        return rates, co._blocks(old.cleaned, valid)
    return rates, None


def wing_regions(u, v):
    """Shared scoring windows in the primary star's reference frame."""
    width = abs(u)
    wings = (width > 60.) & (width < 700.) & (v > -3000.) & (v < 4300.)
    return dict(all=wings, below=wings & (v < -250.), above=wings & (v > 2200.),
                center=wings & (width < 170.) & (v > 0.) & (v < 2000.),
                outer=wings & (width >= 170.) & (v > 0.) & (v < 2000.))


def measure(exp, test, valid, cols, old, target, sample):
    s = test.stars[test.stars["star"] == str(target)][0]
    frame = co._Frame(*(s[k] for k in ("x0", "y0", "x1", "y1")))
    data = dict(raw=cell_rates(exp.science, valid, cols), previous=old,
                predict=cell_rates(exp.science-test.prediction, valid, cols),
                hybrid=cell_rates(test.cleaned, valid, cols))
    x, y = cols[::8]+3.5, np.arange(len(old))*8.+3.5
    u, v = frame.coordinates(x[None, :], y[:, None])
    # One common sky from unhidden, faint pixels in the original L2.
    # A same-column structure metric below also cancels any constant sky.
    raw = co._blocks(exp.science, test.valid)
    low = test.prediction[2::4, 2::4] < .003
    noise = 1.05*np.nanmedian(abs(np.diff(raw, axis=0)))
    sky = np.nanpercentile(raw[low], 22)+.78*noise
    row = dict(file=exp.path.name, star=target, sample=sample, h_est=-2.5*np.log10(s["sed_jy"][4]/1024.),
               sed_source=s["sed_source"], x0=s["x0"], y0=s["y0"], sky=sky, noise=noise)
    for k, values in data.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            row["front_"+k], row["trough_"+k] = front(values, u, v)
    zones = wing_regions(u, v)
    for label, region in zones.items():
        keep = region & np.isfinite(data["raw"])
        row[label+"_cells"] = keep.sum()
        for k, values in data.items():
            a = values[keep]-sky
            q = np.percentile(abs(a), [50, 90]) if len(a) >= 50 else (np.nan, np.nan)
            row[label+"_p50_"+k], row[label+"_p90_"+k] = q
    pairs = zones["all"][12:] & zones["all"][:-12]
    for k, values in data.items():
        row["diff96_"+k] = np.nanpercentile(abs(values[12:]-values[:-12])[pairs], 90)
    return Table(rows=[row])


def check(task):
    path, target, sample, root, products, injections = task
    out = root/path.stem
    with open_exposure(path) as exp:
        x = np.arange(exp.science.shape[1])
        hidden = (x%64 >= 16) & (x%64 < 24)
        mask = np.broadcast_to(hidden, exp.science.shape)
        valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0)
        cat = stars(path.name)
        old, residual = previous(exp, mask, valid, x[hidden], products)
        test = co._model_exposure(exp, cat, 14., True, mask, "hybrid", shape_fit=False)
        stats = measure(exp, test, valid, x[hidden], old, target, sample)
        stats.write(str(out)+"_metrics.csv", overwrite=True)
        del test
        print(path.name, "withheld columns", flush=True)
        probes = None
        if products or injections:
            full = co._model_exposure(exp, cat, 14., True, None, "hybrid", shape_fit=False)
            if products:
                full.write(str(out)+"_cross_orders.fits", overwrite=True)
                np.savez(str(out)+"_display.npz", raw=co._blocks(exp.science, valid),
                         model=co._blocks(full.model, np.ones_like(valid)), previous=residual,
                         hybrid=co._blocks(full.cleaned, valid),
                         predict=co._blocks(exp.science-full.prediction, valid))
            if injections:
                probes = inject(exp, cat, 14., "hybrid", baseline=full, wings=True, shape_fit=False)
                protected = inject(exp, cat, 14., "hybrid", baseline=full, wings=True, protect=True, shape_fit=False)
                for key in ("continuum_ratio", "line_ratio"):
                    probes[key+"_masked"] = protected[key]
                probes.write(str(out)+"_injections.csv", overwrite=True)
    print(path.name, "complete", flush=True)
    return stats, probes


def run(exposures, root, workers, products, injections):
    root.mkdir(exist_ok=True, parents=True)
    paths = {f.name: f for f in exposures}
    jobs = [(paths[r["file"]], r["star"], r["sample"], root, products, injections)
            for r in Table.read(SAMPLE) if r["file"] in paths]
    if not jobs:
        raise ValueError("No matching validation exposures.")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        stats, probes = zip(*pool.map(check, jobs))
    vstack(stats).write(root/"cross_bright_metrics.csv", overwrite=True)
    if injections:
        vstack(probes).write(root/"cross_bright_injections.csv", overwrite=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposures", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--products", action="store_true", help="save full-data models and plotting arrays")
    parser.add_argument("--inject", action="store_true", help="refit with artificial spectra")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    run(args.exposures, args.o, args.workers, args.products, args.inject)
