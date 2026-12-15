"""Plot the WFI11 demonstration and the G150 stellar shape checks in two fields."""

import argparse
from pathlib import Path

from astropy.table import Table
from matplotlib.figure import Figure
import numpy as np


def detector_shifts(path):
    rows = Table.read(path)
    if not np.array_equal(np.unique(rows["wave"]), [11100, 12800, 14500, 16200, 17900]):
        raise ValueError("Expected five wavelength intervals.")
    dx = np.asarray(rows["dx"]).reshape(-1, 5)
    sigma = np.asarray(rows["sigma"]).reshape(-1, 5)
    # Exclude incomplete profiles and fits that hit a bound.
    valid = ((abs(dx) < 1.74999) & (sigma > .28001) & (sigma < 1.99999)).all(axis=1)
    detector = rows["detector"][::5]
    drift = dx[:, -1] - dx[:, 0]
    bow = dx[:, 2] - .5*(dx[:, -1] + dx[:, 0])
    print(path.name, valid.sum(), "profiles, median absolute midpoint deviation",
          np.median(abs(bow[valid])))
    return np.array([np.median(drift[valid & (detector == f"WFI{i:02d}")]) for i in range(1, 19)])


def plot(directory):
    rows = Table.read(directory / "wfi11_shape.csv")
    target = rows[rows["source"] == "target"]
    wave = target["wave"] / 1e4
    stars = np.asarray(rows["dx"][rows["source"] != "target"]).reshape(-1, len(wave))
    low, med, high = np.percentile(stars - np.median(stars, axis=1, keepdims=True),
                                    [16, 50, 84], axis=0)
    x = target["trace_x"]
    shifts = np.median(stars[:, -6:], axis=1) - np.median(stars[:, :6], axis=1)
    print("WFI11, median red minus blue", np.median(shifts), "target median", np.median(target["dx"]))
    edfn = detector_shifts(directory / "edfn_shape.csv")
    pfac = detector_shifts(directory / "pfac_shape.csv")
    print("Correlation across detector medians", np.corrcoef(edfn, pfac)[0, 1])

    fig = Figure(figsize=(10.5, 7.2))
    top, bottom = fig.subplots(2, 1)
    fig.subplots_adjust(left=.105, right=.97, hspace=.79, top=.88, bottom=.095)
    ink, blue, teal, amber = "#192f47", "#235a99", "#008477", "#b65120"
    for ax in (top, bottom):
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, labelsize=10, colors=ink)
        ax.grid(axis="y", color="#dde6ee", lw=.9)
        ax.set_axisbelow(True)
        ax.axhline(0, color="#8191a0", lw=1, zorder=1)
    top.set_title("G150 on WFI11    |    Pixel rounding and measured trace offsets",
                  loc="left", fontsize=14, color=ink, weight="bold", pad=34)
    top.plot(wave, target["dx"] + x - np.rint(x), color="#8495aa", lw=1.5,
             marker=".", label="Quasar relative to rounded column")
    top.plot(wave, target["dx"], color=amber, lw=1.7, marker=".", label="Quasar relative to model")
    top.fill_between(wave, low, high, color=teal, alpha=.16, lw=0)
    top.plot(wave, med, color=teal, lw=2.2, label="14 stars, constant offsets removed")
    top.set(xlim=(1.02, 1.89), ylim=(-.55, .73), xlabel="Wavelength (µm)", ylabel="X offset (pixels)")
    bottom.set_title("Residual tilt    |    Two fields observed on all 18 detectors",
                     loc="left", fontsize=14, color=ink, weight="bold", pad=34)
    detectors = np.arange(1, 19)
    bottom.vlines(detectors, edfn, pfac, color="#b4c3cd", lw=2)
    bottom.scatter(detectors, edfn, color=blue, s=44, label="EDF-N  ·  1042", zorder=3)
    bottom.scatter(detectors, pfac, color=amber, s=42, marker="D", label="PFAC  ·  1088", zorder=3)
    bottom.set(xlim=(.5, 18.5), ylim=(-.28, .46), xlabel="WFI detector",
               ylabel="Red − blue X offset (pixels)", xticks=detectors,
               xticklabels=[f"{d:02d}" for d in detectors])
    for ax in (top, bottom):
        ax.legend(ncol=3, loc="lower left", bbox_to_anchor=(0, 1.01), fontsize=9.5,
                  frameon=False, handlelength=2, labelcolor=ink, borderaxespad=0)
    return fig


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.directory).savefig(args.output, dpi=155)
