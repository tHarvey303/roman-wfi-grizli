"""Reproduce the P127 detector comparison from the two small validation tables."""

from pathlib import Path

from astropy.table import Table
import matplotlib.pyplot as plt
import numpy as np


def plot(stars, lines, output):
    detectors = np.arange(1, 19)
    if not np.array_equal(stars["detector"], lines["detector"]):
        raise ValueError("The stellar and galaxy rows must be in the same detector order.")
    blue, orange, ink = "#007493", "#c65624", "#18344c"
    fig, axes = plt.subplots(4, 1, figsize=(11.6, 8.3), sharex=True)
    fig.subplots_adjust(left=.085, bottom=.08, right=.98, top=.85, hspace=.55)
    fig.text(.055, .947, "Roman P127   /   Quadratic trace corrections by detector",
             fontsize=17, weight="bold", color=ink)
    fig.text(.055, .907, "First order    •    Pointing estimated from other detectors    •    "
             "Residuals in pixels, measured minus predicted", fontsize=11, color="#3f5b73")
    titles = ["Median absolute X error   ·   stellar centroids",
              "Median absolute Y error   ·   stellar blue edges",
              "Change in stellar X residual   ·   red minus blue",
              "Signed Y residual   ·   EDF-N Hα stacks at DESI redshifts"]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=11, loc="left", color=ink, weight="bold")
        ax.set_xlim(.5, 18.5)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dde6ed", linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, labelcolor=ink, labelbottom=True)
        ax.set_xticks(detectors, [f"{i:02d}" for i in detectors])
        for i in (2, 4, 6, 8, 10, 12, 14, 16, 18):
            ax.axvspan(i-.5, i+.5, color="#f4f7f9", zorder=-1)
        ax.axhline(0, color="#849aab", lw=1, zorder=1)
    for ax, quantity in zip(axes, ("med_x", "med_y", "tilt")):
        for field, name, color, dx, marker in (("edfn", "Later EDF-N", blue, -.11, "o"),
                                               ("pfac", "Independent PFAC", orange, .11, "D")):
            ax.scatter(detectors + dx, stars[f"{field}_{quantity}"], label=name, color=color,
                       s=32, marker=marker, zorder=3)
    axes[0].set_ylim(-.012, .4)
    axes[1].set_ylim(-.025, .95)
    axes[2].set_ylim(-.3, .56)
    axes[0].legend(loc="lower right", bbox_to_anchor=(1., 1.), ncol=2, frameon=False, borderaxespad=0)
    y = lines["quad_y"]
    axes[3].errorbar(detectors, y, yerr=[y - lines["quad_y_p16"], lines["quad_y_p84"] - y],
                     color=blue, capsize=3, fmt="o", ms=5, label="16th–84th percentile by galaxy")
    axes[3].legend(loc="lower right", bbox_to_anchor=(1., 1.), frameon=False, borderaxespad=0)
    axes[3].set_ylim(-.76, .97)
    axes[3].set_xlabel("WFI detector", color=ink, labelpad=8)
    fig.savefig(output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    root = Path(__file__).parent
    plot(Table.read(root / "prism_quadratic_validation.csv"), Table.read(root / "prism_quadratic_lines.csv"),
         root / "prism_quadratic.png")
