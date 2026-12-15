"""Plot the detector residuals and two science checks from the EDF-N measurements."""

import argparse
from pathlib import Path

from astropy.table import Table
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binned_statistic_2d

from check_prism_sca1 import clean, pairs, residuals
from check_prism_targets import QUASAR, STACKS
from roman_wfi_grizli.products import open_exposure


ORANGE, BLUE, GREEN = "#cc4b14", "#116693", "#178070"


def plot(stars, quasar, stacks, data, output):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.titleweight": "bold", "axes.titlepad": 11, "axes.titlesize": 12,
                         "text.color": "#192d3e", "axes.labelcolor": "#192d3e"})
    fig = plt.figure(figsize=(13.1, 7.7))
    grid = fig.add_gridspec(2, 3, left=.065, bottom=.08, top=.829, right=.985, wspace=.29,
                            hspace=.45, width_ratios=(1, 1, 1.16), height_ratios=(1.28, 1))
    fig.text(.064, .949, "Roman P127   /   SCA1 trace correction", fontsize=18, weight="bold")
    fig.text(.064, .908, f"EDF-N    •    {len(stars):,} stellar spectra    •    "
             "Residuals are measured minus predicted. The maps remove pointing measured on four other detectors.",
             color="#425b70", fontsize=11)

    delta = residuals(stars)["proposal"] - pairs(stars, "point_x", "point_y")
    for i, label in enumerate(("X centroid", "Y blue edge")):
        ax = fig.add_subplot(grid[0, i])
        values = binned_statistic_2d(stars["x"], stars["y"], delta[:, i], "median", bins=8,
                                     range=((0, 4088), (0, 4088))).statistic
        ax.imshow(values.T, origin="lower", extent=[0, 4088, 0, 4088], cmap="RdBu_r", vmin=-9, vmax=9)
        for (x, y), v in np.ndenumerate(values):
            ax.text((x+.5)*511, (y+.5)*511, f"{v:.1f}", ha="center", va="center", fontsize=8,
                    color="white" if abs(v) > 5.2 else "#172536")
        ax.set(title=f"{label} residual (px)", xlabel="Source X (px)", ylabel="Source Y (px)",
               xticks=[0, 2044, 4088], yticks=[0, 2044, 4088])

    ax = fig.add_subplot(grid[0, 2])
    for key, name, color in (("raw", "Ground model", BLUE), ("proposal", "Proposal", ORANGE)):
        tilt = stars[f"red_{key}"] - stars[f"blue_{key}"]
        ax.hist(tilt, np.arange(-.21, .805, .02), color=color, alpha=.8,
                label=f"{name}   {np.median(tilt):+.3f} px")
    ax.set(title="Change in X residual across the band", ylabel="Spectra", xlabel="Red minus blue (px)",
           xlim=(-.2, .8))
    ax.set_ylim(0, ax.get_ylim()[1]*1.3)
    ax.legend(frameon=False, loc="upper right")

    ax = fig.add_subplot(grid[1, :2])
    with open_exposure(data / QUASAR) as exp:
        image = exp.science[2618:2753, 766:778].T
        ax.imshow(image, origin="lower", extent=(2617.5, 2752.5, 765.5, 777.5), aspect="auto",
                  cmap="Greys", interpolation="nearest", vmin=.65, vmax=3.85)
    ax.plot(quasar["row"], quasar["proposal_x"], color=ORANGE, lw=2, label="Proposal")
    ax.plot(quasar["row"], quasar["field_x"], color="#48d4d7", lw=2, ls="--", label="Field registration")
    ax.set(title="DESI quasar on 31 October    /    Native detector pixels", ylabel="Detector X (px)",
           xlim=(2752.5, 2617.5), xlabel="Detector Y (px)     ·     Wavelength increases to the right")
    ax.legend(framealpha=.98, ncol=2, loc="lower left", fontsize=9)

    ax = fig.add_subplot(grid[1, 2])
    ax.axvline(0, color=".7", lw=1, zorder=-1)
    for key, name, color, ls in [("proposal", "Proposal", ORANGE, "-"),
                                 ("field", "Field registration", BLUE, "-"),
                                 ("quadratic_shift", "Quadratic + pointing", GREEN, "--")]:
        line = stacks[STACKS.index(key)][:, 7:12].mean(axis=1)
        ax.plot(np.arange(-9, 10), line, color=color, ls=ls, label=name, lw=2)
    ax.set(title="Hα blend at the DESI redshifts", xlabel="Y relative to prediction (px)",
           ylabel="Mean central signal (DN/s)", xticks=[-8, -4, 0, 4, 8])
    ax.set_ylim(top=ax.get_ylim()[1]*1.45)
    ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.savefig(output, dpi=165)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--matches", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(clean(Table.read(args.matches)), Table.read(args.targets / "quasar.csv"),
         np.load(args.targets / "stacks.npy"), args.data, args.output)
