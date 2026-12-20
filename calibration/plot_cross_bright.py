"""Generate the bright-star comparisons from validate_cross_bright --products."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from html import escape
from pathlib import Path

from astropy.table import Table
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import AsinhNorm
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
import numpy as np

from calibration.plot_cross_fronts import CMAP, INK, MUTED, _display


COLUMNS = dict(raw="Original G150", model="Revised model", predict="After prediction alone",
               previous="Previous residual", hybrid="Revised residual")
INNER = dict(raw="Original G150", model="Stellar model", previous="Previous residual",
             hybrid="New residual", flat="After stars and sky")
NORM = AsinhNorm(linear_width=.041, vmin=-.28, vmax=2.1)
PAPER = "#f7f8fb"


def planes(root, row):
    columns = INNER if "inner_cells" in row.colnames else COLUMNS
    with np.load(root/(Path(row["file"]).stem+"_display.npz")) as arrays:
        return {k: _display(arrays[k]-(0. if k in ("model", "flat") else row["sky"])) for k in columns}


def zoom(x, y, n):
    def start(position, half):
        return 4*int(np.clip(position-half, 0, n-2*half)//4)
    return start(x, 768), start(y, 384), 1536, 768


def page(task, pdf=None):
    root, row, number, dpi = task
    name = row["file"]
    images = planes(root, row)
    inner = "flat" in images
    n = 4*images["raw"].shape[0]
    x, y = row["x0"], row["y0"]
    first = zoom(x, y+125, n)
    offset = 1330 if y < n-880 else -1250
    second = zoom(x, y+offset if inner else (y+2520 if y < 1300 else y-1400), n)
    crops = [(0, 0, n, n), first, second]
    width, height = 20., 10.55
    fig = Figure(figsize=(width, height), facecolor=PAPER)

    def label(left, top, text, size, bold=False):
        fig.text(left/width, 1.-top/height, text, fontsize=size, va="center",
                 color=INK if bold else MUTED, weight="bold" if bold else "regular")

    tag = "Gaia colour" if row["sed_source"] == "Gaia" else "Gaia + 2MASS"
    label(.2, .30, f'{number:02d}    /    Program {int(name[1:6])}    /    {name.split("_")[2].upper()}'
          f'     ·     H ≈ {row["h_est"]:.2f}     ·     {tag}', 16, True)
    label(10.6, .30, name, 11)
    label(.2, 5.09, f'A    Near the bow or detector edge     ·     X {first[0]}–{first[0]+1536}'
          f'     ·     Y {first[1]}–{first[1]+768}', 11, True)
    label(.2, 7.46, f'B    Extended light     ·     X {second[0]}–{second[0]+1536}'
          f'     ·     Y {second[1]}–{second[1]+768}', 11, True)
    for i, (k, title) in enumerate((INNER if inner else COLUMNS).items()):
        left = .2+i*3.94
        label(left, .76, title, 13, True)
        for j, (x0, y0, w, h) in enumerate(crops):
            top, high = [(.96, 3.84), (5.30, 1.92), (7.67, 1.92)][j]
            ax = fig.add_axes([left/width, 1.-(top+high)/height, 3.84/width, high/height])
            patch = images[k][y0//4:(y0+h)//4, x0//4:(x0+w)//4]
            im = ax.imshow(patch, extent=[x0, x0+w, y0, y0+h], origin="lower", norm=NORM,
                           interpolation="nearest", cmap=CMAP)
            ax.set_axis_off()
            if i == j == 0:
                for code, (a, b, ww, hh) in zip("AB", crops[1:]):
                    ax.add_patch(Rectangle((a+5, b+5), ww-10, hh-10, linewidth=1.,
                                           edgecolor="#90f7fa", facecolor="none"))
                    ax.text(a+33, b+hh-36, code, va="top", fontsize=9, weight="bold",
                            color="#90f7fa", bbox=dict(fc=INK, ec="none", pad=2))
    label(.2, 9.91, "Held-out columns    /    90th percentile of absolute residual    ·    DN/s per pixel", 11, True)
    if inner:
        def score(key):
            old, new = row[key+"_p90_previous"], row[key+"_p90_hybrid"]
            return f"{old:.3f} → {new:.3f}" if np.isfinite(old+new) else "low coverage"
        label(.2, 10.25, f'60–700 px    {score("all")}     ·     Inner 60–170 px    {score("center")}', 11)
    else:
        label(.2, 10.25, f'Previous {row["all_p90_previous"]:.3f}     ·     Prediction alone '
              f'{row["all_p90_predict"]:.3f}     ·     Revised {row["all_p90_hybrid"]:.3f}', 11)
    label(7.5, 9.91, f'Full-data fits shown    ·    Sky {row["sky"]:.3f} DN/s', 10)
    label(7.5, 10.25, '4 × 4 display bins    ·    Detector Y increases upwards', 10)
    label(13., 9.91, "Shared asinh scale in DN/s above sky", 10)
    bar = fig.colorbar(im, cax=fig.add_axes([13./width, .325/height, 6.72/width, .12/height]),
                       orientation="horizontal")
    ticks = [-.28, -.1, 0., .05, .2, .6, 2.1]
    bar.set_ticks(ticks, labels=[f"{t:g}" for t in ticks])
    bar.ax.tick_params(labelsize=8, length=2)
    if pdf is not None:
        pdf.savefig(fig, dpi=dpi)
    else:
        fig.savefig(root/(Path(name).stem+"_cross_orders.png"), dpi=dpi)
    fig.clear()


def summary(root, rows, output):
    keys = ("raw", "model", "previous", "hybrid")
    fig = Figure(figsize=(13.35, 18.4), facecolor=PAPER)
    for i, row in enumerate(rows):
        images = planes(root, row)
        name = row["file"]
        top = .957-.155*i
        for j, key in enumerate(keys):
            ax = fig.add_axes([.125+.218*j, top-.153, .211, .153])
            ax.imshow(images[key], origin="lower", norm=NORM, cmap=CMAP, interpolation="antialiased")
            if i == 0:
                ax.set_title(COLUMNS[key], color=INK, weight="bold", fontsize=14, loc="left", pad=9)
            ax.set_axis_off()
        fig.text(.017, top-.05, f'{name.split("_")[2].upper()}', color=INK, fontsize=14, weight="bold")
        fig.text(.017, top-.067, f'Program {int(name[1:6])}', color=MUTED, fontsize=10)
        fig.text(.017, top-.083, f'H ≈ {row["h_est"]:.2f}', color=MUTED, fontsize=11)
        fig.text(.017, top-.106, f'{row["all_p90_previous"]:.3f} → {row["all_p90_hybrid"]:.3f}',
                 color=INK, fontsize=10, weight="bold")
    fig.text(.017, .011, "Left labels give the 90th percentile of absolute residuals on hidden columns in DN/s per pixel."
             "    ·    All panels share the same asinh scale.    ·    Detector Y increases upwards.",
             fontsize=10.4, color=MUTED)
    fig.savefig(output, dpi=116)
    fig.clear()


def gallery(root, rows):
    items = []
    links = []
    for i, row in enumerate(rows):
        stem = escape(Path(row["file"]).stem)
        tag = f'{int(stem[1:6])}  /  {stem.split("_")[2].upper()}'
        links.append(f'<a href="#case{i+1}"><b>{i+1:02d} &nbsp; {tag}</b><br>H ≈ {row["h_est"]:.2f} · '
                     f'{row["all_p90_previous"]:.3f} → {row["all_p90_hybrid"]:.3f}</a>')
        title = "Reported examples" if row["sample"] == "reported" else "Additional detector placements"
        if not i or rows[i-1]["sample"] != row["sample"]:
            items.append(f"<h2>{title}</h2>")
        items.append(f'<section id="case{i+1}"><h3>{i+1:02d} &nbsp; {stem}</h3>'
                     f'<a href="{stem}_cross_orders.png"><img width="2920" height="1540" loading="lazy" '
                     f'src="{stem}_cross_orders.png" '
                     f'alt="Full detector and two zooms for {stem}"></a>'
                     f'<a href="{stem}_cross_orders.png">Enlarge</a> &nbsp; '
                     f'<a href="{stem}_cross_orders.fits">Model and cleaned rates (FITS)</a> &nbsp; '
                     f'<a href="#overview">Back to overview ↑</a></section>')
    (root/"index.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>G150 bright stars</title>
<style>body{font:16px/1.5 system-ui;color:#162943;background:#f7f8fb;max-width:1800px;margin:2.5%}
h2{border-top:2px solid #9ab0be;padding-top:1em}h3{overflow-wrap:anywhere}a{color:#155a90}
img{display:block;width:100%;height:auto}section{margin-bottom:3em}p{max-width:92ch}
nav{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:.5em}
nav a{font-size:.92em;display:block;padding:.8em;border:1px solid #d5dfe6;background:white;
text-decoration:none;border-radius:6px}nav a:hover,nav a:focus{background:#e2f4ff}
nav a:nth-child(-n+6){border-left:4px solid #256887}</style>
<h1 id="overview">G150 bright stars</h1>
<p>All panels use the same stretch. The full fits use all eligible pixels. The values below each
comparison come from separate fits that excluded eight columns in every 64. Lower is better.
Dark blue marks invalid pixels. Select a comparison to enlarge it.</p>
<p><a href="bright.jpg">Six reported frames</a> &nbsp; <a href="bright.pdf">All comparisons (PDF)</a>
 &nbsp; <a href="cross_bright_metrics.csv">Measurements</a>
 &nbsp; <a href="cross_bright_injections.csv">Injected spectra</a></p>
<p><b>90th percentile of absolute residuals</b> &nbsp; Previous → revised, in DN/s per pixel</p>
<nav>"""+"\n".join(links)+"</nav>\n"+"\n".join(items)+"</html>\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    table = Table.read(args.root/"cross_bright_metrics.csv")
    summary(args.root, table[table["sample"] == "reported"], args.root/"bright.jpg")
    jobs = [(args.root, row, i+1, 146) for i, row in enumerate(table)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(page, jobs))
    with PdfPages(args.root/"bright.pdf") as document:
        for job in jobs:
            page(job, pdf=document)
    gallery(args.root, table)
