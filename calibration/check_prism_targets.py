"""Check the SCA1 proposal on the example quasar and a stack of EDF-N H-alpha lines."""

import argparse
from dataclasses import replace
from pathlib import Path

from astropy.coordinates import SkyCoord
from astropy.table import Table, join, unique
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import least_squares

from check_prism_sca1 import MODEL, basis, centroids, fit, offsets, proposal
from roman_wfi_grizli.extraction import extract
from roman_wfi_grizli.field import _DetectorMap
from roman_wfi_grizli.products import open_exposure


QUASAR = "r0104202001001013001_0001_wfi01_prism_cal.asdf"
STACKS = ("proposal", "proposal_shift", "quadratic_shift", "field")


def traces(mapping, x, y, pointing, coeff, wavelength=None):
    raw = MODEL.trace(1, x, y, wavelength=wavelength)
    corrected = proposal(raw)

    def translate(trace, shift):
        return replace(trace, x=trace.x + shift[0], y=trace.y + shift[1])

    return dict(raw=raw, proposal=corrected, source=translate(raw, offsets(x, y)),
                proposal_shift=translate(corrected, pointing),
                quadratic_shift=translate(raw, basis(x, y) @ coeff + pointing),
                field=translate(raw, mapping.offset(x, y) + pointing))


def quasar(exp, models, output):
    raw, field = models["raw"], models["field"]
    print("Quasar centroid fits", centroids(exp, raw, field.x[0] - raw.x[0], field.y[0] - raw.y[0]))
    spectra = {name: extract(exp.science, exp.error, t, dq=exp.dq, sigma=1.35, half_width=6)
               for name, t in models.items()}
    ref = spectra["field"]
    rows = ref.y[(ref.wavelength > 8500) & (ref.wavelength < 17000)]
    for r in spectra.values():
        good = np.isfinite(r.rate) & np.isfinite(r.rate_error) & (r.rate_error > 0)
        rows = np.intersect1d(rows, r.y[good])
    total = ref.rate[np.isin(ref.y, rows)].sum()
    result = Table({"row": rows})
    for name, r in spectra.items():
        idx = np.searchsorted(r.y[::-1], rows)
        for key in ("x", "wavelength", "rate", "rate_error"):
            result[f"{name}_{key}"] = getattr(r, key)[::-1][idx]
        print(name, len(rows), "common rows, rate relative to field", result[name + "_rate"].sum()/total)
    result.write(output / "quasar.csv")


def galaxies(root):
    def read(name):
        return Table.read(root / (name + ".ecsv"), format="ascii.basic", guess=False)

    g, h, d = (read(name) for name in ("euclid_deep_galcand", "euclid_deep_halpha", "desi_dr1"))
    g = g[(g["spe_z"] > .6) & (g["spe_z"] < 1.68) & (g["spurious_flag"] == 0) & (g["spe_z_prob"] > .97)]
    h = h[(h["spe_line_snr_gf"] > 10) & (h["spe_line_flux_gf"] > 3.e-16)]
    g = join(g, h, keys="object_id")
    d = d[(d["spectype"] == "GALAXY") & (d["zwarn"] == 0) & (d["deltachi2"] > 15)
          & (np.asarray(d["zcat_primary"], str) == "True")]
    sky = SkyCoord(g["right_ascension"], g["declination"], unit="deg")
    idx, sep, _ = sky.match_to_catalog_sky(SkyCoord(d["target_ra"], d["target_dec"], unit="deg"))
    g["desi_z"] = d["z"][idx]
    keep = (sep.arcsec < .5) & (abs(g["spe_z"] - g["desi_z"]) < .003)
    return unique(g[keep], keys="object_id")


def stamp(exp, x, y):
    """Interpolate the same window around each prediction and subtract local continuum."""
    i, j = int(np.rint(x)), int(np.rint(y))
    box = np.s_[j-18:j+19, i-12:i+13]
    image, err = exp.science[box].astype(float), exp.error[box]
    valid = np.isfinite(image) & np.isfinite(err) & (err > 0) & ((exp.dq[box] & 515) == 0)
    dy, dx = np.mgrid[-16:17, -9:10]
    coords = (dy + 18 + (y-j), dx + 12 + (x-i))
    total = map_coordinates(np.where(valid, image, 0.), coords, order=1)
    weight = map_coordinates(valid.astype(float), coords, order=1)
    values = total / np.where(weight > .7, weight, np.nan)
    values -= np.nanmedian(values[abs(dy[:, 0]) >= 10], axis=0)
    return values[abs(dy[:, 0]) <= 9]


def fit_line(data):
    dy, dx = np.mgrid[-9:10, -9:10]

    def residual(params):
        base, signal, x, y, sx, sy = params
        profile = np.exp(-.5*((dx-x)**2/sx**2 + (dy-y)**2/sy**2))
        return (base + signal*profile - data).ravel()

    bounds = ([-np.inf, 0., -5., -5., .5, .5], [np.inf, np.inf, 5., 5., 6., 6.])
    return least_squares(residual, [0., data.max(), 0., 0., 1.5, 2.], bounds=bounds).x


def stack_lines(cutouts, ids, output):
    # Resample whole galaxies to keep repeated observations together.
    groups = [np.flatnonzero(ids == i) for i in np.unique(ids)]
    rng = np.random.default_rng(42)
    stack = np.nanmedian(cutouts, axis=0)
    np.save(output / "stacks.npy", stack)
    draws = []
    for _ in range(250):
        idx = np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))])
        draws.append([fit_line(image)[3] for image in np.nanmedian(cutouts[idx], axis=0)])
    print(len(ids), "measurements of", len(groups), "galaxies")
    for name, image, boot in zip(STACKS, stack, np.array(draws).T):
        print(name, "background, amplitude, X, Y, widths", fit_line(image).round(4),
              "Y percentile interval", np.percentile(boot, [16, 84]).round(3))


def run(data, stars, catalogues, output):
    output.mkdir(exist_ok=True, parents=True)
    cat = galaxies(catalogues)
    coeff = fit(stars)
    records, cutouts = [], []
    for row in unique(stars, keys="file"):
        pointing = np.array([row["point_x"], row["point_y"]])
        with open_exposure(data / row["file"]) as exp:
            mapping = _DetectorMap(exp, MODEL)
            if exp.path.name == QUASAR:
                xy = exp.detector_position((268.57510476, 64.84913012))
                quasar(exp, traces(mapping, *xy, pointing, coeff), output)
            ra, dec = exp.wcs(2043.5, 2043.5)
            near = cat[(abs(cat["right_ascension"] - ra) < .23) & (abs(cat["declination"] - dec) < .11)]
            if not len(near):
                continue
            x, y = exp.wcs.invert(near["right_ascension"], near["declination"], with_bounding_box=False)
            for galaxy, sx, sy in zip(near, np.atleast_1d(x), np.atleast_1d(y)):
                if not (65 < sx < 4025 and 150 < sy < 3850):
                    continue
                wave = 6564.61 * (1 + galaxy["desi_z"])
                models = traces(mapping, sx, sy, pointing, coeff, [wave])
                cutouts.append([stamp(exp, models[k].x[0], models[k].y[0]) for k in STACKS])
                records.append((row["file"], galaxy["object_id"], sx, sy, wave))
    lines = Table(rows=records, names=("file", "id", "x", "y", "wave"))
    lines.write(output / "halpha.csv")
    stack_lines(np.array(cutouts), np.asarray(lines["id"]), output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="programme 1042 L2 directory")
    parser.add_argument("--matches", type=Path, required=True, help="EDF-N stellar measurements")
    parser.add_argument("--catalogues", type=Path, required=True, help="Euclid and DESI EDF-N ECSV directory")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.data, Table.read(args.matches), args.catalogues, args.output)
