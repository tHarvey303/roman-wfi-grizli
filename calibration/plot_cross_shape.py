"""Make the G150 gallery, the single-detector comparison slider and the PDF."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from html import escape
import json
from pathlib import Path
import warnings

from astropy.table import Table
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import AsinhNorm
from matplotlib.figure import Figure
import numpy as np
from PIL import Image
from scipy import ndimage as ndi

from calibration.plot_cross_bright import NORM, page, planes, summary
from calibration.plot_cross_fronts import CMAP, _display


def render(job):
    root, row, _, _ = job
    page(job)
    name = Path(row["file"]).stem
    images = planes(root, row)
    ridge = root/"ridges"/(name+"_residual.npy")
    if ridge.exists():
        images["ridge"] = _display(np.load(ridge)-row["sky"])
    for label, rate in images.items():
        # Scientific scalar images for the blink view, detector Y increasing upwards.
        rgba = CMAP(NORM(np.ma.masked_invalid(rate[::-1])), bytes=True)
        Image.fromarray(rgba[:, :, :3]).save(root/f"{name}_{label}.png")


def structure(root, rows):
    """Look for repeated, non-vertical features after aligning independent stars."""
    manifest = Table.read(Path(__file__).with_name("cross_fields.csv"))
    u, v = np.meshgrid(np.arange(-720., 721., 4.), np.arange(-480., 2481., 4.))
    stacks = {k: [] for k in ("previous", "hybrid", "flat")}
    if all((root/"ridges"/(Path(r["file"]).stem+"_residual.npy")).exists() for r in rows):
        stacks["ridge"] = []
    for row in rows:
        s = manifest[manifest["file"] == row["file"]][0]
        h = (s["x1"]-s["x0"])/1350.
        k = (s["y1"]-s["y0"])/1350.
        along = v+.65*h*u
        x = s["x0"]+u*(1.+.55*(k-1.))+h*along
        y = s["y0"]+k*along
        flux = 1024.*10.**(-.4*row["h_est"])
        with np.load(root/(Path(row["file"]).stem+"_display.npz")) as arrays:
            for key, items in stacks.items():
                if key == "ridge":
                    image = np.load(root/"ridges"/(Path(row["file"]).stem+"_residual.npy"))-row["sky"]
                else:
                    image = arrays[key]-(0. if key == "flat" else row["sky"])
                stamp = ndi.map_coordinates(image, [(y-1.5)/4., (x-1.5)/4.], order=1, cval=np.nan)
                items.append(stamp/flux)

    fig = Figure(figsize=(4.5*len(stacks), 9.5), facecolor="#f7f8fb")
    axes = fig.subplots(1, len(stacks), sharey=True)
    fig.subplots_adjust(left=.077, right=.985, bottom=.155, top=.88, wspace=.06)
    norm = AsinhNorm(linear_width=.008, vmin=-.25, vmax=.25)
    titles = ["Previous residual", "New residual", "After stars and sky", "With optional ridge fit"]
    for ax, title, stack in zip(axes, titles, stacks.values()):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "All-NaN slice")
            median = np.nanmedian(stack, axis=0)
        median[(np.isfinite(stack).sum(axis=0) < 4) | (abs(u) < 18.)] = np.nan
        im = ax.imshow(median, extent=(-722, 722, -482, 2482), origin="lower", aspect="auto",
                       norm=norm, cmap="RdBu_r", interpolation="nearest")
        ax.set_facecolor("#bbc3ce")
        ax.set_title(title, fontsize=14, weight="bold", color="#182840", loc="left")
        ax.set_xlabel("Transverse offset u (pixels)")
        ax.set_xticks([-600, -300, 0, 300, 600])
    axes[0].set_ylabel("Along the dispersion direction v (pixels)")
    fig.text(.077, .951, f"Roman G150    /    Median residual around {len(rows)} program 1048 stars",
             fontsize=18, weight="bold", color="#182840")
    fig.text(.077, .918, "Blue shows excess subtraction. Red shows remaining light. Grey marks the axis "
             "and pixels with fewer than four valid measurements.", color="#43586d", fontsize=11)
    bar = fig.colorbar(im, cax=fig.add_axes((.22, .073, .60, .017)), orientation="horizontal")
    values = [-.25, -.1, -.03, -.01, 0., .01, .03, .1, .25]
    bar.set_ticks(values, labels=[f"{n:g}" for n in values])
    bar.set_label("Median rate divided by estimated H-band flux density  (DN/s per pixel per Jy)")
    fig.savefig(root/"structure.png", dpi=125)
    fig.clear()


def gallery(root, table):
    entries = []
    path = root/"rescal"/"cross_stack_metrics.csv"
    scores = {r["file"]: r for r in Table.read(path)} if path.exists() else {}
    groups = {"reported": "Development", "test": "New targets", "check": "Additional placements"}
    for i, row in enumerate(table):
        stem = Path(row["file"]).stem
        tag = f'{i+1:02d}   {int(stem[1:6])}  /  {stem.split("_")[2].upper()}  ·  H ≈ {row["h_est"]:.2f}'

        ridge = (root/(stem+"_ridge.png")).exists() and (root/"ridges"/(stem+"_cross_orders.fits")).exists()
        metrics = scores.get(row["file"]) if ridge else None

        def score(key):
            a, b = [abs(row[key+"_"+s]) for s in ("previous", "hybrid")]
            if not np.isfinite(a+b):
                return ["Low coverage", "—"]
            val = np.nan if metrics is None else abs(metrics[key.removesuffix("_p90")+"_aligned"])
            return [f"{a:.3f} → {b:.3f}", f"{val:.3f}" if np.isfinite(val) else "—"]

        entries.append(dict(stem=stem, tag=tag, group=groups[row["sample"]], ridge=ridge,
                            star=str(row["star"]), total=score("all_p90"),
                            center=score("center_p90"), axis=score("inner_p90"), outer=score("outer_p90"),
                            front=score("front"), trough=score("trough")))
    options = "".join(f'<option value="{i}">{escape(e["tag"])} · {e["group"]}</option>'
                      for i, e in enumerate(entries))
    template = Path(__file__).with_name("cross_shape_gallery.html").read_text(encoding="utf-8")
    page_html = template.replace("<!--OPTIONS-->", options).replace("/*DATA*/", json.dumps(entries))
    (root/"index.html").write_text(page_html, encoding="utf-8")


def document(root, table):
    with PdfPages(root/"shape.pdf", metadata={"Title": "Roman G150 bright stars and diffuse light"}) as pdf:
        for row in table:
            with Image.open(root/(Path(row["file"]).stem+"_cross_orders.png")) as photo:
                fig = Figure(figsize=(20, 10.55))
                ax = fig.add_axes((0., 0., 1., 1.))
                ax.imshow(np.asarray(photo.convert("RGB")), interpolation="none")
                ax.set_axis_off()
                pdf.savefig(fig)
                fig.clear()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    rows = Table.read(args.root/"cross_shape_metrics.csv")
    tasks = [(args.root, row, i+1, 128) for i, row in enumerate(rows)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(render, tasks))
    summary(args.root, rows[rows["sample"] == "reported"], args.root/"shape.jpg")
    structure(args.root, rows[rows["sample"] == "test"])
    gallery(args.root, rows)
    document(args.root, rows)
