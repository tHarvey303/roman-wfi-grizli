"""Teaching figures for first_spectrum.ipynb. All fits happen in the notebook."""

import numpy as np
from matplotlib import colormaps
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.quicklook import (
    FLUX_LABEL, TRACE_CMAP, load_product, nominal_view, set_display_limits, trace_norm,
)


def _limits(a, b, length):
    """Include both predictions and a 12-pixel margin on each side."""
    low, high = np.floor(min(a.min(), b.min())), np.ceil(max(a.max(), b.max()))
    return max(0, int(low) - 12), min(length, int(high) + 13)


def plot_registration(filename, sky, stars, predicted, registered):
    """Show detector positions and a sideways strip of the actual L2 pixels."""
    x0, y0, _ = predicted
    x1, y1, _ = registered[:3]
    with open_exposure(filename, lazy=True) as image:
        target = image.detector_position(sky)
        height, width = image.science.shape
        left, right = _limits(x0, x1, width)
        bottom, top = _limits(y0, y1, height)
        box = np.s_[bottom:top, left:right]
        pixels = np.array(image.science[box], dtype=float)
        pixels[image.dq[box] != 0] = np.nan

    fig = Figure(figsize=(12, 3.75), layout="constrained")
    field, strip = fig.subplots(1, 2, width_ratios=(1, 3.25))
    for ax in (field, strip):
        ax.tick_params(colors="#45586c", labelsize=9)
        ax.yaxis.set_major_locator(MaxNLocator(5, integer=True))
        ax.spines[:].set_visible(False)

    field.set_title(f"Stars on {image.detector}", loc="left", weight="bold", pad=10)
    field.set(xlim=(0, width), ylim=(0, height), aspect="equal",
              xlabel="Detector X (px)", ylabel="Detector Y (px)")
    field.set_facecolor("#eff3f7")
    keep = np.char.lower(np.asarray(stars["accepted"], dtype=str)) == "true"
    field.scatter(stars["x"][~keep], stars["y"][~keep], marker="x", s=18, color="#93a2b3")
    field.scatter(stars["x"][keep], stars["y"][keep], color="#007e79", s=34, label="Matched")
    field.scatter(*target, marker="*", color="#bc420f", s=145, label="Target")
    field.legend(loc="upper center", bbox_to_anchor=(.5, -.22), ncol=2,
                 fontsize=9, frameon=False, handletextpad=.1, columnspacing=.7)

    # Subtract a median for contrast only. The extraction uses the original L2 file.
    strip.set_title("Where does the spectrum fall?", loc="left", weight="bold", pad=10)
    if len(registered) == 4:
        dx, dy = registered[3]
        strip.set_title(f"Target shift   ΔX {dx:+.3f} px   ΔY {dy:+.3f} px",
                        loc="right", fontsize=11, color="#00645f", pad=10)
    valid = pixels[np.isfinite(pixels)]
    if not valid.size:
        raise ValueError("No unflagged pixels in the trace window. Check another exposure.")
    pixels -= np.median(valid)
    scale = max(1e-8, np.percentile(np.abs(pixels[np.isfinite(pixels)]), 85))
    strip.imshow(pixels.T, extent=(bottom-.5, top-.5, left-.5, right-.5),
                 origin="lower", aspect="auto", interpolation="nearest",
                 cmap=colormaps["gray"].with_extremes(bad="#263749"),
                 vmin=-1.25*scale, vmax=4*scale)
    strip.set(xlabel="Detector Y (px)", ylabel="Detector X (px)")
    strip.plot(y0, x0, "--", color="#ffbd61", lw=1.6, label="Optical model")
    strip.plot(y1, x1, ":", color="#51ffe0", lw=1.9, label="Registered trace")
    strip.set(xlim=(bottom-.5, top-.5), ylim=(left-.5, right-.5))
    strip.legend(loc="upper center", bbox_to_anchor=(.5, -.20), ncol=2, fontsize=9,
                 facecolor="#233346", framealpha=1, edgecolor="none", labelcolor="white")
    return fig


def plot_comparison(spectrum, joint):
    """Compare two flux-calibrated extractions on one set of display scales."""
    before, after = [nominal_view(load_product(p)) for p in (spectrum, joint)]
    fig = Figure(figsize=(12, 5), layout="constrained")
    flux, first, second = fig.subplots(3, 1, sharex=True, height_ratios=(2, 1, 1))
    norm = trace_norm(before.image)
    scale = norm.vmax
    values = []
    for product, label, color, ax in (
        (before, "Target alone", "#c36123", first),
        (after, "Joint fit", "#225b88", second),
    ):
        trace = product.combined
        good = np.isfinite(trace.value) & np.isfinite(trace.rms) & (trace.rms > 0)
        flux.step(trace.wave / 1e4, np.where(good, trace.value, np.nan),
                  where="mid", color=color, label=label, lw=1.2)
        if good.sum() > 25:
            # Low sensitivity at the ends can otherwise hide the whole spectrum.
            low, high = np.quantile(trace.wave[good], [.04, .96])
            good &= (trace.wave >= low) & (trace.wave <= high)
        if good.any():
            values.append(trace.value[good])
        mesh = ax.pcolormesh(product.wave_edges / 1e4, product.cross_edges, product.image,
                             cmap=TRACE_CMAP, norm=norm)
        ax.axhline(0, color="#364c61", ls=":", lw=.9)
        ax.set_ylabel(label + "\noffset (px)", color=color)
    set_display_limits(flux, values)
    flux.set_title("How much does the neighbour change the spectrum?", loc="left", weight="bold")
    flux.set_ylabel(FLUX_LABEL)
    flux.legend(ncol=2, frameon=False)
    flux.grid(axis="y", alpha=.2)
    second.set_xlim(before.wave_edges[[0, -1]] / 1e4)
    second.set_xlabel("Wavelength (µm)")
    for ax in (flux, first, second):
        ax.spines[:].set_color("#a1b1be")
        ax.tick_params(colors="#45586c")
    bar = fig.colorbar(mesh, ax=[first, second], label="DN/s", pad=.01, aspect=14)
    bar.set_ticks([-scale, 0, scale], labels=[f"{-scale:.2g}", "0", f"{scale:.2g}"])
    bar.minorticks_off()
    return fig
