"""Validate the optional sky surface on held-out 128 × 128 patches.

This test holds the stellar model fixed. It measures the background step
alone. Pass native cross-order FITS products or uncorrected G150 L2 ASDFs.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import cross_order_background as background
from roman_wfi_grizli.cross_orders import _blocks
from roman_wfi_grizli.products import open_exposure


# Examples with no projected H < 8.7 star in the Gaia colour estimate.
CONTROLS = (
    "r0104206003001004003_0001_wfi01", "r0104206003001004001_0001_wfi17",
    "r0106102002001002001_0004_wfi14", "r0106102002001002001_0006_wfi07",
    "r0108801001001011001_0039_wfi02", "r0108801001001011001_0009_wfi18",
)


def reduce_tiles(grid, step):
    """Median of valid 4 × 4 pixel cells, requiring half a tile."""
    ny, nx = grid.shape
    a = np.pad(grid, ((0, -ny % step), (0, -nx % step)), constant_values=np.nan)
    cells = a.reshape(a.shape[0]//step, step, a.shape[1]//step, step).transpose(0, 2, 1, 3)
    cells = cells.reshape(*cells.shape[:2], -1)
    keep = np.isfinite(cells).sum(axis=2) >= step*step//2
    result = np.full(keep.shape, np.nan)
    result[keep] = np.nanmedian(cells[keep], axis=1)
    return result


def compare(cleaned, valid, stellar):
    y, x = np.ogrid[:cleaned.shape[0], :cleaned.shape[1]]
    held = (y//128 + 2*(x//128)) % 5 == 1
    train = valid & ~held
    pred = background.estimate(cleaned, train)
    scalar = np.nanmedian(_blocks(cleaned, train))
    row = dict(sky=scalar)
    # Use the same samples in both comparisons. Score the absolute
    # value of the median in each held-out patch in DN/s per pixel.
    for subset in ("all", "faint"):
        keep = valid & held
        if subset == "faint" and stellar is not None:
            keep &= stellar < .01
        for method, model in (("constant", scalar), ("surface", pred)):
            values = reduce_tiles(_blocks(cleaned-model, keep), 32)
            values = abs(values[np.isfinite(values)])
            row[subset+"_tiles"] = len(values)
            q = np.percentile(values, [50, 90]) if values.size else (np.nan, np.nan)
            row[subset+"_p50_"+method], row[subset+"_p90_"+method] = q
        if stellar is None:
            for field in list(row):
                if field.startswith("all_"):
                    row[field.replace("all_", "faint_")] = row[field]
            break
    return row


def inject(cleaned, valid, sky):
    """Inject spectra of several widths. Only the sky is re-estimated."""
    changed = cleaned.copy()
    mask = valid.copy()
    probes = []
    for row, y in enumerate((640, 1560, 2500, 3440)):
        for col, x in enumerate((630, 1550, 2490, 3430)):
            sigma = (1.2, 4., 12., 48.)[(row+col) % 4]
            half = int(np.ceil(5.*sigma))+4
            i, j = np.ogrid[-175:176, -half:half+1]
            patch = np.s_[y-175:y+176, x-half:x+half+1]
            if y+176 > cleaned.shape[0] or x+half+1 > cleaned.shape[1] or valid[patch].mean() < .85:
                continue
            profile = .03*np.exp(-.5*((j-.012*i)/sigma)**2)
            changed[patch] += profile
            mask[patch] = False
            probes.append((x, y, sigma, patch, profile))
    delta = background.estimate(changed, valid)-sky
    # Identical target masks must make the fitted sky independent of
    # every changed pixel, including the extended emission.
    np.testing.assert_array_equal(background.estimate(changed, mask),
                                  background.estimate(cleaned, mask))
    rows = []
    for x, y, sigma, patch, profile in probes:
        ok = valid[patch]
        mean = (ok*profile).sum(axis=1, keepdims=True)/ok.sum(axis=1, keepdims=True).clip(1)

        def fraction(offset):
            w = ok*(profile-offset)
            return 1.-np.sum(w*delta[patch])/np.sum(w*profile)

        rows.append(dict(x=x, y=y, sigma=sigma, direct=fraction(0.), local=fraction(mean)))
    return rows


def process(task):
    path, output, injections, products = task
    if path.suffix == ".asdf":
        with open_exposure(path) as exp:
            if exp.element != "G150":
                raise ValueError(f"{path} is not a G150 exposure.")
            cleaned = exp.science.copy()
            valid = (exp.dq == 0) & np.isfinite(cleaned) & (exp.error > 0) & np.isfinite(exp.error)
            stellar = None
    else:
        with fits.open(path) as h:
            cleaned = h["CLEAN"].data
            valid = h["VALID"].data.astype(bool)
            stellar = h[0].data
    stats = dict(file=path.name, **compare(cleaned, valid, stellar))
    rows = []
    if products or injections:
        sky = background.estimate(cleaned, valid)
        if products:
            np.savez(output/(path.stem+"_sky.npz"), clean=reduce_tiles(_blocks(cleaned, valid), 8),
                     background=reduce_tiles(_blocks(sky, valid), 8),
                     subtracted=reduce_tiles(_blocks(cleaned-sky, valid), 8))
        if injections:
            rows = [dict(file=path.name, **r) for r in inject(cleaned, valid, sky)]
    print(path.name, stats["faint_tiles"], stats["faint_p90_constant"], stats["faint_p90_surface"],
          len(rows), flush=True)
    return stats, rows


def gallery(root, stats):
    """Show comparable stretches for the four measurements and two controls."""
    from matplotlib import colormaps
    from matplotlib.colors import AsinhNorm
    from matplotlib.figure import Figure

    requested = ("r0103303001001005001_0003_wfi08", "r0103303001001005001_0003_wfi04",
                 "r0106102002001002001_0006_wfi04", "r0103301003001002001_0001_wfi09",
                 CONTROLS[3], CONTROLS[5])
    by_id = {r["file"].split("_grism")[0]: r for r in stats}
    selected = [by_id[key] for key in requested if key in by_id] or list(stats)[:6]
    height = .93+3.01*len(selected)+.7
    width = 12.35
    fig = Figure(figsize=(width, height), facecolor="#f7f8fb")
    colors = colormaps["coolwarm"].with_extremes(bad="#303746")
    norm = AsinhNorm(linear_width=.013, vmin=-.07, vmax=.07)

    def label(x, y, text, size, bold=False):
        fig.text(x/width, 1.-y/height, text, va="center", fontsize=size,
                 color="#152e49" if bold else "#475e72", weight="bold" if bold else "regular")

    label(.2, .27, "G150    /    Diffuse background", 16, True)
    label(.2, .70, "90th percentile of |residual|", 10)
    for j, title in enumerate(("Constant sky removed", "Fitted sky variation", "Fitted sky removed")):
        label(3.+3.08*j, .70, title, 12, True)
    for i, row in enumerate(selected):
        name = row["file"]
        control = name.endswith(".asdf")
        top = .93+3.01*i
        label(.2, top+.48, f'{name.split("_")[2].upper()}   /   {int(name[1:6])}', 13, True)
        label(.2, top+.86, "Original L2" if control else "After stellar fit", 11)
        label(.2, top+1.30, f'{row["faint_p90_constant"]:.4f} → {row["faint_p90_surface"]:.4f}', 12, True)
        label(.2, top+1.66, "DN/s per pixel", 10)
        label(.2, top+2.10, f'{row["faint_tiles"]} held-out patches', 10)
        with np.load(root/(Path(name).stem+"_sky.npz")) as data:
            planes = [data["clean"]-row["sky"], data["background"]-row["sky"], data["subtracted"]]
        for j, p in enumerate(planes):
            ax = fig.add_axes([(3.+3.08*j)/width, 1.-(top+2.95)/height, 2.95/width, 2.95/height])
            im = ax.imshow(p, origin="lower", norm=norm, cmap=colors, interpolation="nearest")
            ax.set_axis_off()
    label(.2, height-.42, "Full fits shown    ·    32 × 32 display bins    ·    DN/s per pixel", 10)
    bar = fig.colorbar(im, cax=fig.add_axes([.54, .39/height, .445, .13/height]), orientation="horizontal")
    ticks = [-.07, -.03, -.01, 0., .01, .03, .07]
    bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    bar.ax.tick_params(labelsize=8, length=2)
    fig.savefig(root/"background.png", dpi=113)
    fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", nargs="*", type=Path)
    parser.add_argument("--control-root", type=Path, help="add six original ASDFs under PROGRAM/L2")
    parser.add_argument("--inject", action="store_true", help="test flux recovery with artificial continua")
    parser.add_argument("--products", action="store_true", help="write 32-pixel medians and a comparison figure")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("-o", type=Path, required=True)
    args = parser.parse_args()
    if args.control_root:
        args.files.extend(args.control_root/f[2:6]/"L2"/(f+"_grism_cal.asdf") for f in CONTROLS)
    if not args.files:
        parser.error("Pass model FITS files, L2 ASDFs or --control-root.")
    args.o.mkdir(exist_ok=True, parents=True)
    jobs = [(f, args.o, args.inject, args.products) for f in args.files]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        stats, rows = zip(*pool.map(process, jobs))
    Table(rows=stats).write(args.o/"background.csv", overwrite=True)
    if args.products:
        gallery(args.o, stats)
    if args.inject and any(rows):
        Table(rows=[r for group in rows for r in group]).write(args.o/"injections.csv", overwrite=True)
