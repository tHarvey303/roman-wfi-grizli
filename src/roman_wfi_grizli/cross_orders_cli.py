"""Model broad bright-star cross orders in each G150 L2 exposure independently."""
import argparse
from pathlib import Path

from astropy.io import fits
import numpy as np
from scipy import ndimage as ndi

from .cross_orders import _blocks, model_cross_orders


def preview(result, output, *, dpi=160):
    """Compare the detector and residual on the same display stretch."""
    from matplotlib import colormaps
    from matplotlib.colors import AsinhNorm
    from matplotlib.figure import Figure

    image = _blocks(result.cleaned+result.model, result.valid)
    residual = _blocks(result.cleaned, result.valid)
    model = _blocks(result.model, np.ones_like(result.valid))
    finite = np.isfinite(image)
    if not finite.any():
        raise ValueError("No valid pixels for preview.")
    diff = np.diff(image, axis=0)
    pairs = np.isfinite(diff)
    sigma = max(1.e-6, float(1.05*np.median(abs(diff[pairs])))) if pairs.any() else 1.e-6
    outside = finite & (model < .12*sigma)
    sky = np.percentile(image[outside if outside.sum() >= 5000 else finite], 25)+.85*sigma
    wide = "used_wide" in result.stars.colnames and result.stars["used_wide"].any()
    if wide:
        # Show both signs of the large residuals around very bright stars.
        norm = AsinhNorm(linear_width=max(.041, .75*sigma), vmin=-max(.28, 1.1*sigma),
                         vmax=max(2.1, 14*sigma))
    else:
        norm = AsinhNorm(linear_width=.75*sigma, vmin=-1.1*sigma, vmax=14*sigma)
    label = {"predict": "Predicted cross orders", "hybrid": "Prediction + fitted correction",
             "empirical": "Fitted cross orders"}[result.method]
    panels = [("Original G150", image-sky), (label, model), ("After stellar subtraction", residual-sky)]
    if result.sky is not None:
        panels.append(("After stars and sky", _blocks(result.cleaned-result.sky, result.valid)))
    fig = Figure(figsize=(5.33*len(panels), 6.35), facecolor="#f5f6fa")
    axes = fig.subplots(1, len(panels))
    fig.subplots_adjust(left=.018, right=.982, bottom=.105, top=.91, wspace=.028)
    common = dict(fontsize=13, weight="bold", color="#182840", loc="left", pad=10)
    for ax, (title, plane) in zip(axes, panels):
        # Light smoothing for display only. Preserve masked regions.
        good = np.isfinite(plane)
        smoothed = ndi.gaussian_filter(np.nan_to_num(plane), .75)
        smoothed /= np.maximum(.01, ndi.gaussian_filter(good.astype(float), .75))
        smoothed[~good] = np.nan
        im = ax.imshow(smoothed, origin="lower", norm=norm, cmap=colormaps["inferno"].with_extremes(bad="#303746"),
                       interpolation="nearest")
        ax.set_title(title, **common)
        ax.set_axis_off()
    fig.text(.018, .076, result.exposure.name, fontsize=11, color="#263954")
    n = np.count_nonzero(result.used)
    fig.text(.018, .039, f"{n} stars modelled   ·   4 × 4 pixel bins for display   ·   Detector Y increases upwards",
             fontsize=10, color="#41526a")
    bar = fig.colorbar(im, cax=fig.add_axes([.668, .077, .314, .016]), orientation="horizontal")
    ticks = [norm.vmin, -.1, 0., .05, .2, .6, norm.vmax] if wide else [0., sigma, 3*sigma, 7*sigma, 14*sigma]
    bar.set_ticks(ticks, labels=[f"{v:.3f}" for v in ticks])
    bar.ax.tick_params(labelsize=8, length=2)
    bar.set_label("DN/s above sky   ·   shared asinh scale", size=9, labelpad=2)
    fig.savefig(output, dpi=dpi)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("exposures", type=Path, nargs="+", help="one or more G150 _cal.asdf files")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gaia", action="store_true", help="query Gaia DR3 for each exposure")
    source.add_argument("--gaia-catalogue", type=Path, help="local Gaia file including off-detector stars")
    ir = parser.add_mutually_exclusive_group()
    ir.add_argument("--twomass", action="store_true", help="query IRSA for 2MASS JHKs and match to Gaia")
    ir.add_argument("--twomass-catalogue", type=Path, help="local 2MASS point-source catalogue")
    parser.add_argument("--method", choices=("auto", "predict", "hybrid", "empirical"), default="auto",
                        help="auto uses hybrid with stellar colours, otherwise empirical. "
                             "predict uses no detector pixels to estimate the cross orders")
    parser.add_argument("--max-mag", type=float, default=14., help="Gaia G magnitude limit (default 14)")
    parser.add_argument("--fixed-shape", action="store_true", help="disable local surface brightness refinement")
    parser.add_argument("--mask", type=Path, help="FITS mask of pixels to exclude from fitting (one exposure only)")
    parser.add_argument("--protect", nargs=2, type=float, action="append", metavar=("RA", "DEC"),
                        help="exclude the predicted first order at these sky coordinates in degrees (repeatable)")
    parser.add_argument("--protect-radius", type=float, metavar="PIXELS",
                        help="mask radius around each protected trace (default 8 native pixels)")
    parser.add_argument("--background", action="store_true",
                        help="fit a separate absolute SKY extension from CLEAN. Mask extended targets first")
    parser.add_argument("--residual-star", metavar="SOURCE_ID",
                        help="experimental extra fit of recurring ridges for one bright Gaia source in hybrid mode")
    parser.add_argument("--preview", action="store_true", help="save a before/model/after PNG per exposure")
    parser.add_argument("-o", "--output-dir", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)
    if args.mask and len(args.exposures) > 1:
        parser.error("--mask requires a single exposure")
    if args.protect_radius is not None and not args.protect:
        parser.error("--protect-radius requires --protect")
    if len({p.stem for p in args.exposures}) != len(args.exposures):
        parser.error("input file stems must be unique")
    paths = [args.output_dir/f"{p.stem}_cross_orders.fits" for p in args.exposures]
    inputs = {p.resolve() for p in [*args.exposures, args.mask, args.gaia_catalogue, args.twomass_catalogue] if p}
    for path in paths + ([p.with_suffix(".png") for p in paths] if args.preview else []):
        if path.resolve() in inputs:
            parser.error(f"output would overwrite an input file {path}")
        if path.exists() and not args.overwrite:
            parser.error(f"{path} exists. Use --overwrite to replace it.")
    try:
        args.output_dir.mkdir(exist_ok=True, parents=True)
        for exposure, path in zip(args.exposures, paths):
            result = model_cross_orders(exposure, catalogue=args.gaia_catalogue, max_mag=args.max_mag,
                                        method=args.method, twomass=True if args.twomass else args.twomass_catalogue,
                                        adaptive=not args.fixed_shape,
                                        background=args.background, protect=args.protect, residual_star=args.residual_star,
                                        protect_radius=8. if args.protect_radius is None else args.protect_radius,
                                        mask=fits.getdata(args.mask) if args.mask else None)
            used = result.used
            print(f"{exposure.name}  |  {result.method}  |  {used.sum()} stars modelled")
            if used.any() and result.method == "empirical":
                summary = result.stars[used]["star", "g_mag", "x", "y", "used0", "used1", "amp0", "amp1"]
                for col in ("g_mag", "x", "y"):
                    summary[col].format = ".2f"
                for part in (0, 1):
                    amp = summary[f"amp{part}"]
                    amp[~summary[f"used{part}"]] = np.nan
                    amp.format = ".4f"
                summary.pprint(max_width=-1)
            elif used.any():
                keys = ["star", "g_mag", "x", "y", "sed_source", "used0", "used1", "used2",
                        "used_wide", "pm_missing"]
                summary = result.stars[used][keys]
                for col in ("g_mag", "x", "y"):
                    summary[col].format = ".2f"
                summary.pprint(max_width=-1)
            result.write(path, overwrite=args.overwrite)
            print(path, flush=True)
            if args.preview:
                preview(result, path.with_suffix(".png"))
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    main()
