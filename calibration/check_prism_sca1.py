"""Test the proposed P127 +1 correction on WFI01 without installing a new model."""

import argparse
from dataclasses import replace
from pathlib import Path

from astropy.table import Table, vstack
import numpy as np
import yaml

from build_maps import pairs
from prism_quadratic import MODEL, basis
from prism_stars import band_fits, clean, locate
from roman_wfi_grizli.field import register_field
from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.roman_trace import AbsoluteFlux


DETECTOR = yaml.safe_load(MODEL.path.read_bytes())["roman"]["detector_model"]
OVERLAY = yaml.safe_load(Path(__file__).with_name("prism_sca1.yaml").read_bytes())
COEFF = OVERLAY["roman"]["optical_model"]["trace_corrections"]["1"][1]


def offsets(x, y):
    """Evaluate both displacements on the same zero-based input coordinates."""
    u = (x + 1 - DETECTOR["crpix1"]) / (DETECTOR["naxis1"] / 2)
    v = (y + 1 - DETECTOR["crpix2"]) / (DETECTOR["naxis2"] / 2)
    return tuple(a + b*u + c*v for a, b, c in (COEFF["dx_pix"], COEFF["dy_pix"]))


def proposal(trace):
    """Apply the overlay once, after conversion to detector pixels."""
    dx, dy = offsets(trace.x, trace.y)
    return replace(trace, x=trace.x + dx, y=trace.y + dy)


def blue_row(trace, response):
    """Recover the exact integer row used by gaia._measure for prism dy."""
    rows = np.arange(np.ceil(trace.y[-1]), np.floor(trace.y[0]) + 1)
    wave = np.interp(rows, trace.y[::-1], trace.wavelength[::-1])
    sens = response.response("WFI01", wave, abs(np.gradient(wave))) * (wave / 14000.)**-3.1
    return rows[sens > .125 * sens.max()][-1]


def centroids(exp, trace, dx, dy):
    """Measure X independently in three bands using one common set of detector rows."""
    result = {}
    for band, center, sigma, x, y in band_fits(exp, trace, dx, dy):
        # Compare X at the nominal wavelengths assigned by the measured blue
        # edge, holding the data and the wavelength bins fixed for every model.
        predicted, _ = offsets(x, y)
        result[f"{band}_raw"] = center
        result[f"{band}_proposal"] = center - (np.median(predicted) if len(x) else np.nan)
        result[f"{band}_sigma"] = sigma
    return result


def measure(exp, response, gaia):
    if (exp.element, exp.detector) != ("P127", "WFI01"):
        raise ValueError("This overlay is only for first-order P127 on WFI01.")
    stars = locate(exp, response, gaia)
    if stars is None:
        raise ValueError(f"No consistent stellar matches in {exp.path.name}.")
    xy = pairs(stars, "x", "y")
    stars["source_x"], stars["source_y"] = offsets(*xy.T)
    traces = MODEL.trace(1, *xy.T)
    measurements = []
    for star, x, y in zip(stars, traces.x, traces.y):
        trace = replace(traces, x=x, y=y)
        edge = blue_row(trace, response)
        result = centroids(exp, trace, star["dx"], star["dy"])
        result["edge_row"] = edge
        result["edge_proposal"] = star["dy"] - offsets(np.interp(edge, y[::-1], x[::-1]), edge)[1]
        measurements.append(result)
    for key in measurements[0]:
        stars[key] = [row[key] for row in measurements]
    return stars


def pointing(path, absflux, gaia):
    """Estimate a common translation from simultaneous files excluding WFI01."""
    anchors = [path.with_name(path.name.replace("wfi01", f"wfi{sca:02d}")) for sca in (2, 7, 10, 12)]
    field = register_field(anchors, absflux=absflux, catalogue=gaia, optmodel="ctx0001")
    return field.nstars, len(field.detectors), *field.shift


def run(data, catalogue, absflux):
    response = AbsoluteFlux(absflux)
    gaia = Table.read(catalogue)
    for path in sorted(data.glob("*_wfi01_prism_cal.asdf")):
        with open_exposure(path) as exp:
            stars = measure(exp, response, gaia)
        values = pointing(path, absflux, gaia)
        for name, value in zip(("nstar", "nsca", "point_x", "point_y"), values):
            stars[name] = value
        print(path.name, len(stars), "SCA1 matches,", stars["nstar"][0], "external stars", flush=True)
        yield stars


def residuals(stars):
    """Signed errors in pixels, measured minus predicted. X uses the middle band."""
    raw = pairs(stars, "middle_raw", "dy")
    return {"raw": raw, "proposal": pairs(stars, "middle_proposal", "edge_proposal"),
            "source": raw - pairs(stars, "source_x", "source_y"),
            "map": raw - pairs(stars, "map_x", "map_y")}


def fit(training, columns=6):
    """Fit translations on 23 October only, after subtracting independent pointing."""
    stars = clean(training[training["date"] == "2026-10-23"])
    delta = residuals(stars)["raw"] - pairs(stars, "point_x", "point_y")
    design = basis(stars["x"], stars["y"])[:, :columns]
    coeff, _, rank, _ = np.linalg.lstsq(design, delta, rcond=None)
    if rank != columns:
        raise ValueError("Insufficient coverage in the 23 October training sample.")
    return coeff


def spatial_check(stars, training):
    # Exclude every Gaia ID matched on the pedigree date, even failed centroids.
    # The static map used four separate 30 November exposures.
    ids = training["star"][training["date"] == "2026-10-23"]
    test = clean(stars[~np.isin(stars["star"], ids) & (stars["date"] != "2026-11-30")])
    print("Transfer sample with external pointing", len(test), "measurements,", len(set(test["star"])), "stars")
    shifts = pairs(test, "point_x", "point_y")
    errors = residuals(test)
    for columns, label in ((3, "refit affine"), (6, "quadratic")):
        coeff = fit(training, columns)
        errors[label] = errors["raw"] - basis(test["x"], test["y"])[:, :columns] @ coeff
        print(label, "X and Y coefficients", coeff.round(6))
    for label, delta in errors.items():
        print(label, "median absolute X, Y", np.median(abs(delta - shifts), axis=0).round(3))


def compare_upstream(upstream):
    """Apply the proposal literally to the one-based roman_disperser arrays."""
    upstream.wl_grid = np.linspace(.75, 1.85, 121)
    x, y = np.meshgrid(*[np.linspace(0, 4087, 9)]*2)
    raw = MODEL.trace(1, x.ravel(), y.ravel(), wavelength=np.linspace(7500, 18500, 121))
    corrected = proposal(raw)
    errors = []
    for i, (sx, sy) in enumerate(zip(x.ravel(), y.ravel())):
        fpa = upstream.coords.convert_sca_to_fpa(sx + 1, sy + 1, 1)
        t = upstream._get_beam_trace(*fpa, sca=1, order="1")
        a, b = t["trace_sca_x"][0], t["trace_sca_y"][0]
        u, v = (a - 2044.5)/2044., (b - 2044.5)/2044.
        tx = a - 27.915 + 4.668*u + 7.593*v
        ty = b + 4.411 + 6.642*u - 34.909*v
        errors.append(np.hypot(tx - 1 - corrected.x[i], ty - 1 - corrected.y[i]))
    np.testing.assert_allclose(errors, 0., atol=1.e-9)
    print("Samples and maximum difference in pixels", raw.x.size, np.max(errors))


def summarize(stars):
    stars = clean(stars)
    shift = pairs(stars, "point_x", "point_y")
    print(len(set(stars["file"])), "frames,", len(stars), "measurements,", len(set(stars["star"])), "stars")
    for label, delta in residuals(stars).items():
        print(label, "median absolute X, Y / 90th percentile / median absolute after external shift")
        print(*[np.nanpercentile(abs(d), q, axis=0).round(3)
                for d, q in ((delta, 50), (delta, 90), (delta - shift, 50))])
    for label in ("raw", "proposal"):
        tilt = np.array(stars[f"red_{label}"] - stars[f"blue_{label}"])
        print(label, "red minus blue X residual (16th, 50th, 84th)", np.percentile(tilt, [16, 50, 84]).round(4))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="directory of L2 exposures for one programme")
    parser.add_argument("--gaia-catalogue", type=Path)
    parser.add_argument("--absflux", type=Path)
    parser.add_argument("--training", type=Path, help="EDF-N matches CSV for the spatial transfer check")
    parser.add_argument("--upstream", action="store_true", help="also check against installed roman_disperser")
    parser.add_argument("--matches", type=Path, required=True, help="new measurements CSV, or replay without --data")
    args = parser.parse_args()
    if args.data:
        if not (args.gaia_catalogue and args.absflux):
            parser.error("--data requires --gaia-catalogue and --absflux")
        table = vstack(list(run(args.data, args.gaia_catalogue, args.absflux)))
        table.write(args.matches)
    else:
        table = Table.read(args.matches)
    summarize(table)
    if args.training:
        spatial_check(table, Table.read(args.training))
    if args.upstream:
        from roman_disperser.optical_model import RomanOpticalModel
        compare_upstream(RomanOpticalModel(str(MODEL.path)))
