"""Register four Roman G150 exposures and jointly extract the PFAC lens and images A–D.

Run `python lens.py` from the installed workshop checkout. The first run
downloads about 855 MB. Use --offline to require previously staged files.
"""

import argparse
from contextlib import ExitStack
from pathlib import Path
import warnings

from astropy.io import fits
from matplotlib.figure import Figure
import numpy as np

from roman_wfi_grizli.download import CRDS_REFERENCES, download
from roman_wfi_grizli.extract_wfi import main as extract

CATALOGS = Path(__file__).resolve().parent / "examples" / "pfac_lens"
STARS = CATALOGS / "stars.csv"
COMPONENTS = CATALOGS / "components.csv"
ARCHIVE = "s3://stpubdata/roman/public/1088/L2"
EXPOSURES = tuple(f"r0108801001001011001_{seq:04d}_wfi{det:02d}_grism_cal.asdf"
                  for seq, det in ((18, 4), (33, 1), (38, 1), (43, 4)))
# The stellar offsets were measured relative to this particular optical model.
OPTMODEL = "roman_wfi_grism_optmodel_ctx0001.yaml"
ABSFLUX = "roman_wfi_grism_absflux_0001.asdf"
OIII = (1.5062, 1.5207)  # Approximate [O III] doublet positions in the lensed images, µm.


def extract_lens(data, references, output, *, offline=False, overwrite=False,
                 gaia=False, gaia_catalogue=None, field=False):
    """Use one full-band exposure per dither with local or simultaneous stellar matches."""
    if field and (gaia or gaia_catalogue is not None):
        raise ValueError("Choose field registration or local Gaia measurements.")
    if gaia and (offline or gaia_catalogue is not None):
        raise ValueError("Online Gaia lookup conflicts with offline mode or a local Gaia catalogue.")
    if field:
        registration = []
        for name in EXPOSURES:
            solution = CATALOGS / "field" / (name.split("_")[1] + ".ecsv")
            registration += ["--field-registration", str(solution)]
    elif gaia or gaia_catalogue is not None:
        registration = ["--gaia"] if gaia else ["--gaia-catalogue", str(gaia_catalogue)]
        registration += ["--save-registration-stars", str(output / "gaia_stars.csv")]
    else:
        registration = ["--registration-stars", str(STARS)]

    def stage(directory, archive, name):
        path = directory / name
        if path.is_file() and path.stat().st_size:
            return path
        if offline:
            raise FileNotFoundError(f"Missing {path}. Run without --offline to download it.")
        print(f"Downloading {name}", flush=True)
        return download(f"{archive}/{name}", path)

    exposures = [stage(data, ARCHIVE, name) for name in EXPOSURES]
    model = stage(references, CRDS_REFERENCES, OPTMODEL)
    response = stage(references, CRDS_REFERENCES, ABSFLUX)

    # Fit the distortion correction once per exposure, then evaluate it at
    # each component. The joint fit solves for five rates and sky per row.
    # Keep a wide cutout to show all four neighbours. The RMS limits here
    # are example quality cuts in X and Y pixels for these four exposures.
    args = [
        *map(str, exposures), "--optmodel", str(model), "--absflux", str(response),
        *registration, "--max-registration-rms", "1", "2",
        "--components", str(COMPONENTS), "--half-width", "14",
        "--output", str(output),
    ]
    if overwrite:
        args.append("--overwrite")
    extract(args)


def lens_stack(lens):
    """Bin valid lens cutouts for display only, with identical weights for data and model."""
    pad = lens[0].header["FITPAD"]
    edges = np.arange(-pad - .5, pad + 1.5), np.linspace(1.45, 1.56, 101)
    sums = np.zeros((3, len(edges[0]) - 1, len(edges[1]) - 1))
    for hdu in lens:
        if hdu.name != "SPECTRUM":
            continue
        i, table = hdu.ver, hdu.data
        x = lens["DETECTOR_X", i].data - table["x"]
        wave = np.broadcast_to(table["wavelength"] / 1e4, x.shape)
        sky_sub = lens["SCIENCE", i].data - table["background"]
        others = lens["CONTAMINATION", i].data
        err = lens["ERROR", i].data
        good = lens["VALID", i].data.astype(bool) & np.isfinite(sky_sub + others) & (err > 0)
        weight = 1 / err[good]**2
        for total, values in zip(sums, (weight, weight * sky_sub[good], weight * others[good])):
            total += np.histogram2d(x[good], wave[good], bins=edges, weights=values)[0]

    weights, data, model = sums
    weights[weights == 0] = np.nan
    extent = (edges[1][0], edges[1][-1], edges[0][0], edges[0][-1])
    return data / weights, model / weights, extent


def on_lens_grid(lens, image):
    """Locate a source's [O III] λ5007 on the lens cutout via the same G150 detector row."""
    positions = []
    for hdu in image:
        if hdu.name != "SPECTRUM":
            continue
        source = hdu.data
        target = lens["SPECTRUM", hdu.ver].data
        # Both Y and wavelength increase along these G150 traces.
        row = np.interp(OIII[1] * 1e4, source["wavelength"], source["y"])
        wave = np.interp(row, target["y"], target["wavelength"]) / 1e4
        dx = np.interp(row, source["y"], source["x"]) - np.interp(row, target["y"], target["x"])
        positions.append((wave, dx))
    return np.median(positions, axis=0)


def make_figure(output):
    """Compare the two registration fits and inspect the five-component extraction."""
    ink, teal, amber = "#192f45", "#007e79", "#ba5428"
    fig = Figure(figsize=(13, 9.2))
    fig.suptitle("PFAC lens   /   Roman WFI G150", x=.073, y=.975, ha="left",
                 color=ink, weight="bold", fontsize=20)
    grid = fig.add_gridspec(1, 2, width_ratios=(1, 1.28), left=.073, right=.972,
                            bottom=.085, top=.88, wspace=.23)
    left = grid[0].subgridspec(2, 1, height_ratios=(1, 2.15), hspace=.40)
    right = grid[1].subgridspec(3, 1, hspace=.36)
    bars = fig.add_subplot(left[0])
    spectra = left[1].subgridspec(5, 1, hspace=.08)
    with ExitStack() as stack:
        products = {name: stack.enter_context(fits.open(output / f"g150_{name}.fits"))
                    for name in ("A", "B", "C", "D", "lens")}
        lens = products["lens"]
        headers = [h.header for h in lens if h.name == "SPECTRUM"]
        if "REGCAT" not in lens[0].header and any(h.get("CRDS_CTX") != "roman_0104.pmap" for h in headers):
            warnings.warn("The L2 context differs from the stellar measurements. Check the WCS "
                          "and remeasure offsets if it changed.")

        field = headers[0]["REGMETH"] == "FIELD"
        if field:
            series = [("X", [h["REGSHX"] for h in headers]), ("Y", [h["REGSHY"] for h in headers])]
            bars.axhline(0, color=ink, lw=.7)
        else:
            series = [(label, [np.hypot(h[key + "RMSX"], h[key + "RMSY"]) for h in headers])
                      for key, label in [("PLAN", "Plane only"), ("REG", "GWCS + plane")]]
        for (label, values), shift, color in zip(series, [-.18, .18], ["#abbccd", teal]):
            group = bars.bar(np.arange(len(headers)) + shift, values, .35, label=label, color=color)
            bars.bar_label(group, fmt="%.2f", padding=2, fontsize=9, color=ink)
        bars.margins(y=.16)
        bars.set_xticks(range(len(headers)), [f"{h['EXPOSURE'].split('_')[1]}\n{h['REGNSTAR']} stars"
                                              for h in headers])
        bars.set_ylabel("Shift (pixels)" if field else "Held-out RMS (pixels)")
        bars.set_title("Shift from four other detectors" if field else "Stellar registration",
                       loc="left", color=ink, weight="bold")
        bars.legend(loc="lower right", bbox_to_anchor=(1.03, .99), ncol=2, frameon=False, fontsize=9)
        bars.spines[["top", "right"]].set_visible(False)

        data, model, extent = lens_stack(lens)
        markers = {name: on_lens_grid(lens, products[name]) for name in "ABCD"}
        for j, (name, product) in enumerate(products.items()):
            ax = fig.add_subplot(spectra[j])
            # The 1D spectra already account for neighbours. Keep each wavelength grid.
            table = product["COMBINED"].data
            wave = table["wavelength"] / 1e4
            flux, err = table["flux"] * 1e18, table["flux_error"] * 1e18
            color = amber if name == "lens" else teal
            ax.fill_between(wave, flux - err, flux + err, color=color, alpha=.17, lw=0)
            ax.plot(wave, flux, color=color, lw=1.2)
            ax.text(.02, .30 if name == "lens" else .78, name.capitalize(),
                    transform=ax.transAxes, color=ink, weight="bold")
            ax.set(xlim=(1.46, 1.55), ylim=(-2, 5.9), yticks=[0, 4])
            ax.axhline(0, color="#bdc9d2", lw=.65, zorder=-1)
            ax.tick_params(labelbottom=name == "lens", bottom=name == "lens")
            ax.spines[["top", "right", "bottom"]].set_visible(False)
            if name != "lens":
                for line in OIII:
                    ax.axvline(line, ls="--", lw=1, color=amber)
            else:
                ax.axvline(markers["B"][0], ls=":", lw=1.5, color=ink)
                ax.text(markers["B"][0] + .0015, .4, "B λ5007", color=ink, fontsize=9)
                ax.set_xlabel("Observed wavelength per source (µm)")
            if j == 0:
                ax.set_title("Joint spectra    ·    [O III] guides for A–D", loc="left",
                             color=ink, weight="bold")
            if j == 2:
                ax.set_ylabel(r"$f_\lambda$   ($10^{-18}$ erg s$^{-1}$ cm$^{-2}$ Å$^{-1}$)")

    for j, (title, cutout) in enumerate([
        ("Sky-subtracted data", data),
        ("Fitted neighbours   ·   A–D", model),
        ("After subtracting A–D", data - model),
    ]):
        ax = fig.add_subplot(right[j])
        mesh = ax.imshow(cutout, extent=extent, origin="lower", aspect="auto",
                         cmap="magma", vmin=-.04, vmax=.18, interpolation="nearest")
        ax.set_title(title, loc="left", weight="bold", color=ink)
        ax.tick_params(labelbottom=j == 2)
        if j == 1:
            ax.set_ylabel("Offset from lens (pixels)")
            for name, point in markers.items():
                ax.annotate(name, xy=point, xytext=(-24, 0), textcoords="offset points",
                            va="center", color="white", weight="bold",
                            arrowprops=dict(arrowstyle="-", color="white", shrinkB=5))
    ax.set_xlabel("Observed wavelength on the lens trace (µm)")
    bar = fig.colorbar(mesh, cax=fig.add_axes((.795, .94, .175, .012)), orientation="horizontal")
    bar.ax.tick_params(labelsize=8, length=2)
    bar.ax.set_title("Rate per pixel (DN/s)", fontsize=9, color=ink)
    wave_b, dx_b = markers["B"]
    print(f"Image B [O III] at {OIII[1]:.4f} µm falls at {wave_b:.4f} µm "
          f"on the lens grid, {dx_b:+.1f} pixels from its trace.")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--reference-dir", type=Path, default=Path("references"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/lens"))
    parser.add_argument("--offline", action="store_true", help="use only existing inputs")
    stars = parser.add_mutually_exclusive_group()
    stars.add_argument("--field", action="store_true", help="use saved pointing fits from four other detectors")
    stars.add_argument("--gaia", action="store_true", help="query Gaia DR3 and measure new stellar offsets")
    stars.add_argument("--gaia-catalogue", type=Path, help="measure offsets from local Gaia DR3 sources")
    parser.add_argument("--overwrite", action="store_true", help="replace previous demo products")
    args = parser.parse_args()
    figure = args.output_dir / "lens.png"
    if figure.exists() and not args.overwrite:
        parser.error(f"{figure} already exists. Use --overwrite to replace it.")
    try:
        extract_lens(args.data_dir, args.reference_dir, args.output_dir,
                     offline=args.offline, overwrite=args.overwrite,
                     gaia=args.gaia, gaia_catalogue=args.gaia_catalogue, field=args.field)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    make_figure(args.output_dir).savefig(figure, dpi=140)
    print(figure)


if __name__ == "__main__":
    main()
