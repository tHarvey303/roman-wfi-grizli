"""Measure additive contamination and differential recovery of faint G150 spectra.

Run as python -m calibration.validate_cross_science from the checkout.
The input rates, ERR and DQ are unchanged. Identical noise in the two fits
isolates the effect of the model on the synthetic flux. These are tests of
a local signal response. The apparent pre-injection signal includes any real
sources at the same position, the sky, detector noise and stellar residuals.

The `open`, `core` and `masked` columns respectively use no target exclusion,
a radius of ceil(2.5 sigma), and the entire injected support (ceil(5 sigma)).
The `snr` columns are pre-injection signals in units of formal L2 uncertainty.
The `ratio` columns are the injected signal recovered by differencing two
independent model fits and running the same extraction on both images.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from astropy.table import Table, vstack
import numpy as np
from scipy.special import ndtr

from calibration.validate_cross_bright import stars
from calibration.validate_cross_shape import sample_rows
from roman_wfi_grizli import cross_order_inner as inner
from roman_wfi_grizli import cross_orders as co
from roman_wfi_grizli.extraction import extract
from roman_wfi_grizli.products import open_exposure


ROWS = np.arange(-120, 121)


@dataclass(frozen=True)
class Probe:
    region: str
    x: float
    y: float
    tilt: float
    sigma: float

    def trace(self, rows):
        return self.x+self.tilt*rows+2.e-5*rows**2

    def pixels(self, radius):
        width = int(np.ceil(radius*self.sigma))
        cols = np.rint(self.trace(ROWS)).astype(int)[:, None]+np.arange(-width, width+1)
        return round(self.y)+ROWS[:, None], cols

    def profile(self):
        # Pixel-integrated Gaussian at a fractional X on every detector row.
        idx = self.pixels(5.)
        dx = idx[1]-self.trace(ROWS)[:, None]
        dy = ROWS+round(self.y)-self.y
        spatial = ndtr((dx+.5)/self.sigma)-ndtr((dx-.5)/self.sigma)
        linewidth = np.hypot(self.sigma, 1.)
        line = ndtr((dy+.5)/linewidth)-ndtr((dy-.5)/linewidth)
        return idx, spatial, line

    def spectrum(self, exp, image):
        # Only the geometry matters here. Label the native rows with a
        # dummy linear wavelength coordinate to use the normal extractor.
        t = np.arange(ROWS[0]-1, ROWS[-1]+2)
        trace = SimpleNamespace(wavelength=15000.+10.*t, x=self.trace(t), y=round(self.y)+t)
        return extract(image, exp.error, trace, dq=exp.dq, sigma=self.sigma,
                       half_width=int(np.ceil(3*self.sigma)), background_width=5)


def locations():
    """Fixed apertures selected in stellar coordinates, independently of residuals."""
    for sign in (-1, 1):
        for r, shift in zip((185., 312., 441., 566.), (5., 35., -7., 18.)):
            b = r-200.
            yield "front", sign*r, -100.+.66*b+.00056*b*b+shift
        for v in (420., 1140., 1720.):
            for r in (76., 164.):
                yield "inner", sign*r, v
        for v in (-1400., -720., 2440., 3100.):
            for r in (160., 440.):
                yield "wings", sign*r, v
        # Match detector rows but look far from this particular parent.
        for v in (0., 710., 1390., 2020.):
            for r in (1960., 2220., 2560.):
                yield "control", sign*r, v


def probes(frame, valid):
    """Alternate widths and put some lines close to actual DQ exclusions."""
    ny, nx = valid.shape
    h, k = (frame.x1-frame.x0)/1350., (frame.y1-frame.y0)/1350.
    previous = []
    for i, (region, u, v) in enumerate(locations()):
        a = v+.65*h*u
        x = frame.x0+u*(1.+.55*(k-1.))+h*a
        y = frame.y0+k*a
        if not (45 < x < nx-45 and 145 < y < ny-145):
            continue
        if i % 4 == 1:
            # Use only data-quality information for this small displacement.
            ys, xs = np.nonzero(~valid[round(y)-11:round(y)+12, round(x)-11:round(x)+12])
            if len(xs):
                j = np.argmin((ys-11)**2+(xs-11)**2)
                x, y = x+xs[j]-11, y+ys[j]-11
        if any(abs(x-p.x) < 70 and abs(y-p.y) < 280 for p in previous):
            continue
        p = Probe(region, x, y, h/k, 1.1 if (i+(u > 0)) % 2 == 0 else 3.)
        idx, spatial, line = p.profile()
        coverage = (spatial*valid[idx]).sum(axis=1)
        if coverage@line < .6 or (coverage > .5).sum() < 150:
            continue
        previous.append(p)
        yield p


def estimator(errors, line):
    """Linear estimates of continuum at center and integrated Gaussian line.

    The continuum fit uses all 241 bins. The local line fit uses 65 bins,
    marginalizing over both intercept and slope in each fit. Return formal
    standard errors using only the diagonal L2 variance.
    """
    design = np.column_stack((np.ones_like(ROWS), ROWS/120., line))
    good = np.isfinite(errors) & (errors > 0.)
    out, sigma = [], []
    for i, keep in ((0, good), (2, good & (abs(ROWS) <= 32))):
        if line[keep].sum() < .5 or keep.sum() < 20:
            return None
        a = design[keep]/errors[keep, None]
        cov = np.linalg.inv(a.T@a)
        weights = np.zeros(len(line))
        weights[keep] = (cov[i]@a.T)/errors[keep]
        out.append(weights)
        sigma.append(np.sqrt(cov[i, i]))
    return np.array(out), np.array(sigma)


def inject(exp, frame):
    """Insert many separated spectra. Each line and continuum has formal S/N=5."""
    valid = (exp.dq == 0) & np.isfinite(exp.science) & np.isfinite(exp.error) & (exp.error > 0.)
    image = exp.science.copy()
    mask = np.zeros(image.shape, bool)
    placed = []
    for p in probes(frame, valid):
        idx, spatial, line = p.profile()
        raw = p.spectrum(exp, exp.science)
        fit = estimator(raw.rate_error, line)
        if fit is None:
            continue
        weight, error = fit
        rate = 5.*(error[0]*(1.+.2*ROWS/120.)+error[1]*line)
        image[idx] += spatial*rate[:, None]
        mask[idx] = True
        coverage = (spatial*valid[idx]).sum(axis=1)@line
        raw_snr = (weight@np.nan_to_num(raw.rate))/error
        row = dict(file=exp.path.name, region=p.region, x=p.x, y=p.y, sigma=p.sigma,
                   tilt=p.tilt, line_coverage=coverage, cont_dn_s=5.*error[0], line_dn_s=5.*error[1],
                   raw_cont_snr=raw_snr[0], raw_line_snr=raw_snr[1])
        placed.append((p, row, weight/error[:, None]))
    return replace(exp, science=image), mask, placed


def check(task):
    path, target, root, modes, options, unregularized = task
    options = dict(options)
    template = options.pop("stack", None)
    if template:
        from roman_wfi_grizli.cross_order_stack import update
        with np.load(template) as ref:
            profile = ref["profile"]
    if path.name.startswith("r01048"):
        cat = Table.read(Path(__file__).with_name("cross_fields_stars.csv"))
    else:
        cat = stars(path.name)
    # Ablate only the last additive smoothing correction in this worker.
    setting = nullcontext()
    if unregularized:
        setting = patch.object(inner, "regularize", lambda model, interior: np.zeros_like(model))
    with open_exposure(path) as exp, setting:
        candidates = co._candidates(exp, cat, max_mag=14., max_ruwe=None, margin=3200,
                                    limit=None, photometry=True)
        s = candidates[candidates["star"] == str(target)][0]
        frame = co._project(exp, s["ra"], s["dec"])
        changed, mask, placed = inject(exp, frame)
        if not placed:
            raise ValueError(f"No usable positions for {path.name}")
        print(path.name, len(placed), "sources", flush=True)
        core = np.zeros_like(mask)
        for probe, _, _ in placed:
            core[probe.pixels(2.5)] = True
        masks = dict(open=None, core=core, masked=mask)
        for label in modes:
            exclusion = masks[label]
            before = co._model_exposure(exp, cat, 14., True, exclusion, "hybrid", **options)
            after = co._model_exposure(changed, cat, 14., True, exclusion, "hybrid", **options)
            if template:
                for result in (before, after):
                    change = update(result, target, profile)
                    result.model += change
                    result.cleaned -= change
            if label == "masked":
                np.testing.assert_array_equal(before.model, after.model)
            for p, row, weight in placed:
                base = p.spectrum(exp, before.cleaned).rate
                added = p.spectrum(exp, after.cleaned).rate
                need = (weight != 0.).any(axis=0)
                if not np.all(np.isfinite(base[need]) & np.isfinite(added[need])):
                    raise ValueError(f"Nonfinite extracted bins at {p} in {path.name}")
                additive = weight@np.nan_to_num(base)
                response = weight@np.nan_to_num(added-base)/5.
                for i, kind in enumerate(("cont", "line")):
                    row[f"{label}_{kind}_snr"] = additive[i]
                    row[f"{label}_{kind}_ratio"] = response[i]
            del before, after
            print(path.name, label, flush=True)
    data = Table(rows=[r for _, r, _ in placed])
    data.write(root/(path.stem+"_science.csv"), overwrite=True)
    return data


MODES = ("open", "core", "masked")


def run(exposures, root, workers=1, modes=MODES, *, unregularized=False, **options):
    root.mkdir(exist_ok=True, parents=True)
    paths = {f.name: f for f in exposures}
    jobs = [(paths[r["file"]], r["star"], root, modes, options, unregularized)
            for r in sample_rows() if r["file"] in paths]
    if not jobs:
        raise ValueError("No matching validation exposures.")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        data = vstack(list(pool.map(check, jobs)))
    data.write(root/"cross_science.csv", overwrite=True)
    return data


def summarize(previous, current, modes=MODES, *, unregularized=None):
    """Compare reductions only at identical probes, reporting median and 95th percentile."""
    keys = ("file", "region", "x", "y", "tilt", "sigma", "line_coverage", "cont_dn_s", "line_dn_s")
    models = {"previous": previous} if previous is not None else {}
    if unregularized is not None:
        models["unregularized"] = unregularized
    for data in models.values():
        for key in keys:
            np.testing.assert_array_equal(data[key], current[key], err_msg=f"Probe mismatch in {key}")
    models["current"] = current
    groups = dict(all=np.ones(len(current), bool), compact=current["sigma"] == 1.1,
                  resolved=current["sigma"] == 3., partial=current["line_coverage"] < .95)
    for name in ("front", "inner", "wings", "control"):
        groups[name] = current["region"] == name
    rows = []
    for group, select in groups.items():
        if not select.any():
            continue
        tests = [("raw", "raw", current)]
        tests.extend((model, mode, data) for mode in modes for model, data in models.items())
        for model, mode, data in tests:
            row = dict(group=group, n=select.sum(), model=model, mode=mode)
            for term in ("cont", "line"):
                snr = data[f"{mode}_{term}_snr"][select]
                row[f"{term}_abs_snr50"], row[f"{term}_abs_snr95"] = np.percentile(abs(snr), [50, 95])
                if term == "line":
                    row["line_abs_snr_max"] = abs(snr).max()
                    row["line_above5"] = (snr > 5).sum()
                    row["line_below_minus5"] = (snr < -5).sum()
                change = (np.nan, np.nan)
                if mode != "raw":
                    error = 100.*abs(data[f"{mode}_{term}_ratio"][select]-1.)
                    change = np.percentile(error, [50, 95])
                row[f"{term}_error50_pct"], row[f"{term}_error95_pct"] = change
            rows.append(row)
    result = Table(rows=rows)
    for col in result.itercols():
        if col.dtype.kind == "f":
            col.format = ".6g"
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposures", type=Path, nargs="+")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES, help="target exclusion tests")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--previous", action="store_true", help="reproduce the earlier bright-star correction")
    version.add_argument("--unregularized", action="store_true", help="omit only the final inner-wing smoothing")
    version.add_argument("--compare", type=Path, help="compare against a previous cross_science.csv")
    parser.add_argument("--stack", type=Path, help="test the experimental residual template on the primary")
    parser.add_argument("--ablation", type=Path, help="also include a cross_science.csv from --unregularized")
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    if args.ablation and not args.compare:
        parser.error("--ablation requires --compare")
    if args.stack and (args.previous or args.unregularized):
        parser.error("--stack requires the full current model")
    data = run(args.exposures, args.o, args.workers, args.modes, stack=args.stack, shape_fit=not args.previous,
               unregularized=args.unregularized)
    if not (args.previous or args.unregularized):
        ablation = Table.read(args.ablation) if args.ablation else None
        previous = Table.read(args.compare) if args.compare else None
        summary = summarize(previous, data, args.modes, unregularized=ablation)
        summary.write(args.o/"cross_science_summary.csv", overwrite=True)
