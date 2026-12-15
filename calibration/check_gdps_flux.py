"""Compare G150 response scales and the quasar notebook's independent data."""

import argparse
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import asdf
from astropy import units as u
from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import gdps
from roman_wfi_grizli.extraction import _cutout, _sample_trace, calibrate, combine
from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.roman_trace import AbsoluteFlux, _bundled_model, _model_xy


def image_flux(image, x, y):
    """Approximate L3 aperture flux in µJy, without an aperture correction."""
    i, j = int(x), int(y)
    crop = image["data"][j-22:j+23, i-22:i+23]
    if crop.shape != (45, 45):
        return np.nan
    wcs = image["meta"]["wcs"]
    world = np.array(wcs([x, x+1, x], [y, y, y+1]))
    jacobian = np.radians(world[:, 1:] - world[:, :1])
    area = abs(np.linalg.det(jacobian)) * np.cos(np.radians(world[1, 0]))
    yy, xx = np.indices(crop.shape)
    radius = np.hypot(xx+i-22-x, yy+j-22-y)
    sky = (radius > 15) & (radius < 22) & np.isfinite(crop)
    if not sky.any() or not np.isfinite(crop[radius <= 12]).all():
        return np.nan
    background = np.median(crop[sky])
    return np.sum(crop[radius <= 12] - background) * area * 1.e12


def median_flux(wavelength, flux, limits=(13000, 16500)):
    """Median f_nu in µJy."""
    density = flux * u.erg / u.s / u.cm**2 / u.AA
    fjy = density.to_value(u.uJy, equivalencies=u.spectral_density(wavelength*u.AA))
    return np.nanmedian(fjy[(wavelength > limits[0]) & (wavelength < limits[1])])


def star_ratios(data, mosaics, matches, old, new):
    """Independent box extractions for stars in PFAC exposure 0018."""
    stars = Table.read(matches)
    selected = np.char.endswith(np.asarray(stars["file"], str), "grism_cal.asdf")
    selected &= np.char.startswith(np.asarray(stars["file"], str), "r0108801001001011001_0018_")
    stars = stars[selected & (np.asarray(stars["accepted"], str) == "True")]
    model = _bundled_model("G150", "gdps")
    if not len(stars) or not np.all(stars["optmodel_sha256"] == model.sha256):
        raise ValueError("Expected GDPS measurements from PFAC exposure 0018.")
    stars["imaging"] = np.nan
    for path in sorted(mosaics.rglob("*_f158_coadd.asdf")):
        with asdf.open(path) as af:
            image = af["roman"]
            x, y = image["meta"]["wcs"].invert(stars["ra"].data, stars["dec"].data, with_bounding_box=False)
            ny, nx = image["data"].shape
            for i in np.flatnonzero((x > 24) & (y > 24) & (x < nx-24) & (y < ny-24)):
                flux = image_flux(image, x[i], y[i])
                if np.isfinite(flux):
                    stars["imaging"][i] = flux

    stars = stars[np.isfinite(stars["imaging"]) & (stars["imaging"] > 0)]
    offsets = np.arange(-12, 13)
    for group in stars.group_by("file").groups:
        with open_exposure(data / group["file"][0]) as exp:
            for star in group:
                ref = _model_xy(exp, model, (star["x"], star["y"]), (star["ra"], star["dec"]))
                t = model.trace(exp.detector, *ref)
                t = replace(t, x=t.x + star["dx"], y=t.y + star["dy"])
                axis, along, cross, w, lo, hi, _ = _sample_trace(t, exp.science.shape, 1)
                band = (w > 14000) & (w < 17500)
                _, _, _, values, _, _, good, _ = _cutout(
                    exp.science, exp.error, exp.dq, 515, None, axis,
                    along[band], cross[band], offsets, None)
                aperture = abs(offsets) <= 5
                clean = good[aperture].all(axis=0) & (good.sum(axis=0) >= 19)
                if clean.sum() < 160:
                    continue
                sky = np.where(good & (abs(offsets[:, None]) >= 8), values, np.nan)
                rate = np.sum(values[aperture][:, clean] - np.nanmedian(sky[:, clean], axis=0), axis=0)
                wave, width = w[band][clean], (hi-lo)[band][clean]
                ratios = []
                for response in (old, new):
                    flux = rate / response.response(exp.detector, wave, width)
                    ratios.append(median_flux(wave, flux, (14000, 17500)) / star["imaging"])
                yield star["star"], exp.detector, star["imaging"], *ratios


def plot_ratios(stars, path):
    """Compare both science responses on the same stars and trace positions."""
    from matplotlib.figure import Figure
    from matplotlib.ticker import NullLocator

    fig = Figure(figsize=(10, 4.5))
    ax = fig.add_axes([.09, .16, .69, .65])
    detectors = sorted(set(stars["detector"]))
    ink = "#1f344b"
    fig.text(.09, .91, "G150 absolute flux compared with F158 imaging", color=ink,
             fontsize=16, weight="bold")
    fig.text(.09, .85, f"PFAC   ·   {len(stars)} stars   ·   same detector rates and GDPS trace for both responses",
             fontsize=10, color="#526579")
    ax.set(yscale="log", ylim=(.31, 26), xlim=(.35, len(detectors)+.65),
           xlabel="WFI detector", ylabel="G150 / F158 flux density")
    ticks = [.4, .6, 1, 2, 4, 8, 12, 20]
    ax.set_yticks(ticks, labels=[str(x) for x in ticks])
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_xticks(np.arange(len(detectors))+1, labels=[key[-2:] for key in detectors])
    ax.grid(axis="y", color="#e3eaf0")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, pad=5, colors=ink)
    ax.axhline(1, color=ink, lw=1, ls="--")
    for key, label, color in [("GDPS", "GDPS 20261214", "#b45122"), ("CRDS", "CRDS 0001", "#106d80")]:
        for i, detector in enumerate(detectors, 1):
            ratio = stars[key].data[stars["detector"] == detector]
            x = i + np.linspace(-.27, .27, len(ratio))
            ax.scatter(x, ratio, color=color, s=12, lw=0, alpha=.65)
        median = np.median(stars[key])
        ax.axhline(median, color=color, lw=1.2)
        ax.text(1.02, median, f"{label}\nMedian {median:.2f}×", transform=ax.get_yaxis_transform(),
                color=color, weight="bold", va="center", linespacing=1.45)
    fig.savefig(path, dpi=160)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("grism", type=Path, help="Two-exposure G150 FITS from quasar.ipynb")
    parser.add_argument("prism", type=Path, help="Two-exposure P127 FITS from quasar.ipynb")
    parser.add_argument("ground", type=Path, help="CRDS roman_wfi_grism_absflux_0001.asdf")
    parser.add_argument("--images", type=Path, nargs="+", help="Corresponding L3 imaging coadds")
    parser.add_argument("--pfac", nargs=3, type=Path, metavar=("L2", "L3", "MATCHES"),
                        help="1088 grism files, 1084 F158 coadds and PFAC matches CSV")
    parser.add_argument("--ratios", type=Path, help="Save PFAC stellar ratios as CSV and a companion PNG")
    args = parser.parse_args()
    if args.ratios and not args.pfac:
        parser.error("--ratios requires --pfac")
    old, new = AbsoluteFlux(args.ground), AbsoluteFlux(gdps.ABSFLUX_PATH)
    wave = np.arange(10500., 18750., 250.)
    ratios = [old.response(det, wave, 10.) / new.response(det, wave, 10.) for det in range(1, 19)]
    print("G150 in-flight / ground flux at fixed rate (5, 50, 95 percentiles)",
          np.percentile(ratios, [5, 50, 95]))
    print("Median flux density in µJy from 1.30 to 1.65 µm")
    with fits.open(args.grism) as grism, fits.open(args.prism) as prism:
        sky = grism[0].header["RA"], grism[0].header["DEC"]
        position = prism[0].header["RA"], prism[0].header["DEC"]
        if not np.allclose(position, sky, atol=1e-8, rtol=0):
            raise ValueError("Spectra refer to different positions.")
        if grism[0].header["OPTSHA"] != gdps.OPTMODEL_SHA256 or prism[0].header["DISPERSE"] != "P127":
            raise ValueError("Supply the GDPS G150 and P127 products, in that order.")
        for response in (old, new):
            native = []
            for hdu in grism:
                if hdu.name == "SPECTRUM":
                    columns = ("wavelength", "wave_lo", "wave_hi", "rate", "rate_error")
                    result = SimpleNamespace(**{key: hdu.data[key] for key in columns})
                    calibrate(result, response, hdu.header["DETECTOR"])
                    native.append(result)
            combined = combine(native)
            print(response.path.name, median_flux(combined.wavelength, combined.flux))
        spec = prism["COMBINED"].data
        print(prism[0].header["ABSFLUX"], median_flux(spec["wavelength"], spec["flux"]))
    for path in args.images or []:
        with asdf.open(path) as af:
            image = af["roman"]
            flux = image_flux(image, *image["meta"]["wcs"].invert(*sky))
            print(path.name, "12-pixel aperture", flux, "µJy")
    if args.pfac:
        rows = list(star_ratios(*args.pfac, old, new))
        if not rows:
            raise ValueError("No matching PFAC imaging and spectra.")
        result = Table(rows=rows, names=("star", "detector", "F158", "CRDS", "GDPS"))
        print(len(result), "stars on", len(set(result["detector"])), "detectors")
        for key in ("CRDS", "GDPS"):
            print(key, "G150 / F158 (16, 50, 84 percentiles)",
                  np.percentile(result[key].data, [16, 50, 84]))
        if args.ratios:
            result.write(args.ratios, format="ascii.csv")
            plot_ratios(result, args.ratios.with_suffix(".png"))


if __name__ == "__main__":
    main()
