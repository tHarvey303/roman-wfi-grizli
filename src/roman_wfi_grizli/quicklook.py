"""Plot Roman G150/P127 extraction FITS products and optional WCS image stamps."""

import argparse
from dataclasses import dataclass, replace
from pathlib import Path

import asdf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.textpath import TextPath
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.wcs import WCS
import numpy as np
import roman_datamodels  # Registers Roman ASDF and GWCS tags.
from scipy.ndimage import map_coordinates
from scipy.signal import find_peaks
from scipy.sparse import csr_matrix
from scipy.special import ndtr

from .line_diagnostics import BANDPASS, match_emission_lines
from .products import archived_dispersion_position_angle


COLORS = {"G150": "#235881", "P127": "#ad482c"}
FLUX_LABEL = r"$f_\lambda$ ($10^{-18}$ cgs per Å)"
RATE_LABEL = "DN/s/Å"
INK = "#203042"
MUTED = "#536477"
RULE = "#9caebd"
GRID = "#e3eaf0"
MARKER = "#4d6877"
LINE_MARKER = "#0c726b"
TRACE_CMAP = matplotlib.colormaps["RdBu_r"].with_extremes(bad="#edf1f3")
STAMP_CMAP = matplotlib.colormaps["magma"].with_extremes(bad="#7e8795")


@dataclass
class Spectrum:
    wave: np.ndarray
    lo: np.ndarray
    hi: np.ndarray
    value: np.ndarray
    rms: np.ndarray

    @classmethod
    def from_table(cls, table, calibrated, combined=False):
        wave, lo, hi = (table[key].astype(float) for key in ("wavelength", "wave_lo", "wave_hi"))
        value, rms = (table[key].astype(float) for key in (
            ("flux", "flux_error") if calibrated or combined else ("rate", "rate_error")
        ))
        factor = 1e18 if calibrated else (1 if combined else 1 / (hi - lo))
        return cls(wave, lo, hi, value * factor, rms * factor)


@dataclass
class Product:
    element: str
    calibrated: bool
    sky: tuple | None
    combined: Spectrum
    native: list
    image: np.ndarray
    wave_edges: np.ndarray
    cross_edges: np.ndarray
    dispersion_angles: tuple = ()
    aperture_angles: tuple = ()


@dataclass
class Feature:
    wavelength: float
    half_width: float
    scores: dict
    element: str


def trace_norm(image):
    """Keep faint structure visible without saturating the continuum ridge."""
    pixels = image[np.isfinite(image)]
    body, peak = np.percentile(abs(pixels), [94, 99.5]) if pixels.size else (1., 1.)
    scale = max(peak, np.finfo(float).eps)
    return matplotlib.colors.AsinhNorm(linear_width=max(body / 4, scale / 100), vmin=-scale, vmax=scale)


def _wavelength_overlap(lo, hi, edges):
    """Fraction of each display interval covered by each native wavelength bin."""
    # The union of the two sets of edges partitions the wavelength axis
    # into intervals that each belong to at most one bin of either grid.
    knots = np.unique(np.concatenate((lo, hi, edges)))
    left = knots[:-1]
    src = np.searchsorted(lo, left, side="right") - 1
    dst = np.searchsorted(edges, left, side="right") - 1
    keep = (src >= 0) & (left < hi[src]) & (dst >= 0) & (dst < len(edges) - 1)
    fraction = np.diff(knots)[keep] / np.diff(edges)[dst[keep]]
    return csr_matrix((fraction, (dst[keep], src[keep])), shape=(len(edges) - 1, len(lo)))


def stack_cutouts(hdus, spectra, wave_edges, cross_edges, *, return_components=False):
    """Rectify native DN/s cutouts for display and combine independent exposures.

    Each spatial sample is a one-pixel window centred on a fractional trace
    offset. Neighbouring samples are correlated. The native FITS arrays and
    the extracted spectra are never resampled in place.
    """
    centers = (np.asarray(cross_edges[:-1]) + cross_edges[1:]) / 2
    weight = np.zeros((len(centers), len(wave_edges) - 1))
    summed = np.zeros((2, *weight.shape))
    for i, t in enumerate(spectra, start=1):
        table = hdus["SPECTRUM", i]
        cross = "Y" if table.header["DISPAXIS"].lower() == "x" else "X"
        detector = hdus[f"DETECTOR_{cross}", i].data
        signal = hdus["SCIENCE", i].data - table.data["background"][None, :]
        model = hdus["CONTAMINATION", i].data
        rms = hdus["ERROR", i].data
        good = (hdus["VALID", i].data.astype(bool) & np.isfinite(signal) & np.isfinite(model)
                & np.isfinite(rms) & (rms > 0))

        # Cutout rows are consecutive detector pixels. Split a unit window
        # between the two it overlaps, even as the cutout origin steps.
        pos = table.data[cross.lower()][None, :] - detector[0] + centers[:, None]
        lower = np.floor(pos).astype(int)
        frac = pos - lower
        columns = np.arange(len(t.wave))
        coverage, data, neighbours, variance = np.zeros((4, *pos.shape))
        for row, overlap in ((lower, 1 - frac), (lower + 1, frac)):
            idx = row.clip(0, len(detector) - 1), columns
            use = (row >= 0) & (row < len(detector)) & good[idx]
            area = np.where(use, overlap, 0.)
            coverage += area
            data += area * np.where(use, signal[idx], 0.)
            neighbours += area * np.where(use, model[idx], 0.)
            variance += (area * np.where(use, rms[idx], 0.))**2

        # Use geometric weights within an exposure, so the noise of a
        # bright pixel cannot shift the trace. Propagate squared weights
        # on both axes before inverse-variance combining exposures.
        projection = _wavelength_overlap(t.lo, t.hi, wave_edges)
        covered = (projection @ coverage.T).T
        var = (projection.power(2) @ variance.T).T
        # A sliver next to a masked pixel must not stand in for a full pixel.
        usable = (covered >= .5) & (var > 0)
        norm = np.divide(covered, var, out=np.zeros_like(var), where=usable)
        weight += covered * norm
        summed[0] += (projection @ data.T).T * norm
        summed[1] += (projection @ neighbours.T).T * norm
    images = np.divide(summed, weight, out=np.full_like(summed, np.nan), where=weight > 0)
    return images if return_components else images[0] - images[1]


def load_product(path):
    with fits.open(path) as hdus:
        header = hdus[0].header
        element = header["DISPERSE"]
        count = header["NEXTEXP"]
        sky = (header["RA"], header["DEC"]) if "RA" in header and "DEC" in header else None
        calibrated = "flux" in hdus["SPECTRUM", 1].columns.names
        exposures = [hdus["SPECTRUM", i] for i in range(1, count + 1)]
        native = [Spectrum.from_table(exposure.data, calibrated) for exposure in exposures]
        dispersion_angles, aperture_angles = [], []
        for exposure in exposures:
            angle = exposure.header.get("DISP_PA")
            if angle is None and (source := exposure.header.get("EXPOSURE")):
                angle = archived_dispersion_position_angle(source, exposure.data["x"], exposure.data["y"])
            dispersion_angles.append(angle if angle is not None else np.nan)
            aperture_angles.append(exposure.header.get("PA_APER", np.nan))
        if "COMBINED" in hdus:
            combined = Spectrum.from_table(hdus["COMBINED"].data, calibrated, combined=True)
        else:
            combined = native[0]
        # Keep the 1D grid, including the prism's strongly varying bin widths.
        wave_edges = np.r_[combined.lo, combined.hi[-1]]
        radius = min(header.get("APERHW", 5) + header.get("BGWIDTH", 5), 7)
        # An odd oversampling factor retains a sample exactly at zero.
        cross_edges = np.linspace(-radius - .5, radius + .5, 5 * (2 * radius + 1) + 1)
        image = stack_cutouts(hdus, native, wave_edges, cross_edges)
    return Product(element, calibrated, sky, combined, native, image, wave_edges, cross_edges,
                   tuple(dispersion_angles), tuple(aperture_angles))


def nominal_view(product):
    """Restrict the plotted spectrum and trace to the nominal bandpass."""
    lower, upper = BANDPASS[product.element]
    bins = np.flatnonzero((product.wave_edges[:-1] < upper) & (product.wave_edges[1:] > lower))
    if not bins.size:
        return product
    spectrum = product.combined
    in_band = (spectrum.wave >= lower) & (spectrum.wave <= upper)
    spectrum = replace(spectrum, value=np.where(in_band, spectrum.value, np.nan))
    edges = np.clip(product.wave_edges[bins[0]:bins[-1]+2], lower, upper)
    return replace(product, combined=spectrum, image=product.image[:, bins], wave_edges=edges)


def sample_image(data, x, y):
    """Interpolate only a small native patch around the requested sky stamp."""
    finite = np.isfinite(x) & np.isfinite(y)
    out = np.full(x.shape, np.nan)
    if not np.any(finite):
        return out
    ny, nx = data.shape
    x0 = max(0, int(np.floor(x[finite].min())))
    y0 = max(0, int(np.floor(y[finite].min())))
    x1 = min(nx, int(np.ceil(x[finite].max())) + 1)
    y1 = min(ny, int(np.ceil(y[finite].max())) + 1)
    if x0 >= x1 or y0 >= y1:
        return out
    patch = np.asarray(data[y0:y1, x0:x1], dtype=float)
    out[finite] = map_coordinates(patch, [y[finite] - y0, x[finite] - x0], order=1,
                                  mode="constant", cval=np.nan, prefilter=False)
    return out


def load_stamp(path, sky, radius):
    axis = np.linspace(-radius, radius, 101)
    west, north = np.meshgrid(axis, axis)
    origin = SkyCoord(*sky, unit="deg")
    world = origin.spherical_offsets_by(-west * u.arcsec, north * u.arcsec)
    ra, dec = world.ra.deg, world.dec.deg
    if path.suffix.lower() == ".asdf":
        with asdf.open(path) as af:
            tree = af["roman"]
            x, y = tree["meta"]["wcs"].invert(ra, dec, with_bounding_box=False)
            return sample_image(tree["data"], x, y)
    with fits.open(path) as hdus:
        image = hdus["SCI"] if "SCI" in hdus else next(
            (h for h in hdus if h.header.get("NAXIS") == 2), None
        )
        if image is None:
            raise ValueError(f"{path} contains no two-dimensional FITS image")
        wcs = WCS(image.header).celestial
        if not wcs.has_celestial:
            raise ValueError(f"{path} has no celestial image WCS")
        x, y = wcs.world_to_pixel(world)
        return sample_image(image.data, x, y)


def line_score(product, center):
    """Signed local S/N of a compact feature from the individual native spectra."""
    # Use native dispersion widths. For a coadd with tiny edge bins, use
    # the nearby widths from the individual exposures instead.
    step = np.median([np.interp(center, v.wave, v.hi - v.lo) for v in product.native])
    sigma = 1.6 * step
    half = max(100, 8 * step)
    dot = information = 0.0
    for s in product.native:
        i, j = np.searchsorted(s.wave, (center - half, center + half))
        w, lo, hi, y, error = (a[i:j] for a in (s.wave, s.lo, s.hi, s.value, s.rms))
        use = np.isfinite(y) & np.isfinite(error) & (error > 0)
        if np.count_nonzero(use) < 7 or not (np.any(w[use] < center - 2*sigma) and
                                            np.any(w[use] > center + 2*sigma)):
            continue
        w, lo, hi, y, error = (a[use] for a in (w, lo, hi, y, error))
        q, _ = np.linalg.qr(np.column_stack([np.ones(w.size), (w-center)/half]) / error[:, None])
        kernel = (ndtr((hi-center)/sigma) - ndtr((lo-center)/sigma)) / ((hi-lo)*error)
        model = kernel - q @ (q.T @ kernel)
        dot += model @ (y / error)
        information += model @ model
    return (dot / np.sqrt(information) if information > 0 else np.nan), step


def select_features(products, manual, count, minimum):
    if manual:
        features = [(w * 1e4, products[0]) for w in manual]
    else:
        entries = []
        if count == 0:
            return []
        for p in products:
            t = p.combined
            valid = np.isfinite(t.value) & np.isfinite(t.rms) & (t.rms > 0)
            # Skip the weak-response edges of the usable band.
            if valid.sum() < 15:
                continue
            lo, hi = np.quantile(t.wave[valid], (0.025, 0.975))
            good_response = t.rms < 4 * np.median(t.rms[valid])
            waves = t.wave[valid & good_response & (t.wave >= lo) & (t.wave <= hi)]
            scores = np.array([line_score(p, w)[0] for w in waves])
            peaks, _ = find_peaks(np.nan_to_num(abs(scores), nan=0.0), height=minimum)
            for i in peaks:
                entries.append((abs(scores[i]), waves[i], p))
        features = [(w, p) for _, w, p in sorted(entries, key=lambda a: a[0], reverse=True)]
    selected = []
    for center, source in features:
        scores = {p.element: line_score(p, center) for p in products}
        if manual:
            source = max(products, key=lambda p: np.nan_to_num(abs(scores[p.element][0]), nan=-1))
        half = max(90, 5 * scores[source.element][1])
        if not manual and any(abs(center - v.wavelength) < (v.half_width + half) / 1.4 for v in selected):
            continue
        selected.append(Feature(center, half, {k: v[0] for k, v in scores.items()}, source.element))
        if not manual and len(selected) == count:
            break
    return selected


def draw_spectrum(ax, product, limits=None, label=None):
    t = product.combined
    visible = np.isfinite(t.value) & np.isfinite(t.rms) & (t.rms > 0)
    if limits is not None:
        visible &= (t.hi >= limits[0]) & (t.lo <= limits[1])
    if not np.any(visible):
        return None
    ax.axhline(0, color="#778493", lw=.55, zorder=0)
    color = COLORS[product.element]
    idx = np.flatnonzero(visible)
    stretches = np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1)
    for stretch in stretches:
        edges = np.r_[t.lo[stretch], t.hi[stretch[-1]]] / 1e4
        vals, err = t.value[stretch], t.rms[stretch]
        ax.stairs(vals, edges, baseline=None, color=color, lw=1.05, label=label)
        label = None
        ax.fill_between(edges, np.r_[vals-err, vals[-1]-err[-1]], np.r_[vals+err, vals[-1]+err[-1]],
                        step="post", color=color, alpha=.19, linewidth=0)
    ax.set_ylabel(FLUX_LABEL if product.calibrated else RATE_LABEL)
    scale_bins = visible.copy()
    if limits is None and np.count_nonzero(visible) > 25:
        edges = np.quantile(t.wave[visible], (.04, .96))
        scale_bins &= (t.wave >= edges[0]) & (t.wave <= edges[1])
    # A few weak-response bins at a filter edge can dominate the display scale.
    # Keep drawing their data, but scale the panel using more sensitive bins.
    sensitive = scale_bins & (t.rms < 6 * np.median(t.rms[visible]))
    if np.count_nonzero(sensitive) >= 3:
        scale_bins = sensitive
    return np.r_[t.value[scale_bins] - t.rms[scale_bins], t.value[scale_bins] + t.rms[scale_bins]]


def set_display_limits(ax, values, *, include_zero=True):
    values = [v for v in values if v is not None]
    if not values:
        return
    lo, hi = np.percentile(np.concatenate(values), [1, 99.7])
    if include_zero:
        lo, hi = min(lo, 0), max(hi, 0)
    margin = .09 * (hi-lo) if hi > lo else max(abs(hi)*.05, .01)
    ax.set_ylim(lo-margin, hi+margin)


def panel_axes(fig, left, bottom, width, height, **kwargs):
    """Place a panel in inches so paired axes can share exact plot bounds."""
    fw, fh = fig.get_size_inches()
    return fig.add_axes((left/fw, bottom/fh, width/fw, height/fh), **kwargs)


def panel_text(fig, x, y, text, **kwargs):
    fw, fh = fig.get_size_inches()
    return fig.text(x/fw, y/fh, text, color=INK, **kwargs)


def angle_range(angles):
    """Smallest circular interval containing the sampled position angles."""
    angles = np.sort(np.asarray(angles) % 360.)
    gaps = np.diff(np.r_[angles, angles[0]+360])
    end = int(np.argmax(gaps))
    start = angles[(end+1) % len(angles)]
    stop = angles[end]
    a = f"{round(start, 1) % 360:.1f}°"
    b = f"{round(stop, 1) % 360:.1f}°"
    if a == b:
        return a
    return f"{a} → {b}" if start > stop else f"{a}–{b}"


def angle_diagnostics(products):
    rows = []
    for product in products:
        angles = np.asarray(product.dispersion_angles, dtype=float)
        kind = "Dispersion PA"
        if not np.any(np.isfinite(angles)):
            angles = np.asarray(product.aperture_angles, dtype=float)
            kind = "Recorded aperture PA"
        angles = angles[np.isfinite(angles)]
        if angles.size:
            if len(angles) < len(product.native):
                kind += f" · {len(angles)}/{len(product.native)} exposures"
            rows.append((product.element, angles, kind))
    return rows


def plot_angles(fig, diagnostics, left, bottom, width):
    column_width = 1.75
    start = left + (width-column_width*len(diagnostics))/2
    for i, (element, angles, kind) in enumerate(diagnostics):
        x = start + column_width*i
        ax = panel_axes(fig, x, bottom+.07, .53, .53)
        ax.set(xlim=(-1.12, 1.12), ylim=(-1.12, 1.12), aspect="equal")
        ax.set_axis_off()
        ax.add_patch(plt.Circle((0, 0), .80, fill=False, lw=.65, color=RULE))
        ax.plot([-.8, .8], [0, 0], color=GRID, lw=.7)
        ax.plot([0, 0], [-.8, .8], color=GRID, lw=.7)
        ax.text(0, .87, "N", color=MUTED, fontsize=6.5, ha="center", va="bottom")
        ax.text(-.85, 0, "E", color=MUTED, fontsize=6.5, ha="right", va="center")
        color = COLORS[element]
        for theta in np.deg2rad(angles):
            endpoint = -.78*np.sin(theta), .78*np.cos(theta)
            ax.annotate("", xy=endpoint, xytext=(0., 0.),
                        arrowprops=dict(arrowstyle="-|>", color=color, alpha=.62,
                                        lw=.9, mutation_scale=6., shrinkA=0., shrinkB=0.))
        panel_text(fig, x+.59, bottom+.49, element, fontsize=9.6, weight="bold", va="center")
        panel_text(fig, x+.59, bottom+.32, angle_range(angles), fontsize=9, va="center")
        panel_text(fig, x+.59, bottom+.22, kind.replace(" · ", "\n"),
                   fontsize=7.6, alpha=.76, va="top")


def style_axis(ax, *, grid=False):
    ax.tick_params(length=3, width=.6, color=RULE, labelcolor=MUTED, labelsize=8, pad=3)
    ax.xaxis.label.set(color=MUTED, fontsize=9)
    ax.yaxis.label.set(color=MUTED, fontsize=9)
    for side in ax.spines.values():
        side.set_linewidth(.6)
        side.set_color(RULE)
    if grid:
        ax.spines[['top', 'right']].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color=GRID, lw=.65)


def annotate_lines(spectrum_ax, trace_ax, matches, width, height, limits):
    wavelengths = np.array([match.wavelength for match in matches]) / 1e4
    predicted = (wavelengths-limits[0]) / (limits[1]-limits[0]) * width
    # Keep labels in wavelength order, sliding close neighbors apart. The
    # leaders still point to the exact predicted wavelength.
    margins = np.array([TextPath((0, 0), match.name, size=8).get_extents().width
                        for match in matches]) / 144 + .05
    labels = np.clip(predicted, margins, width-margins)
    for i in range(1, len(labels)):
        labels[i] = max(labels[i], labels[i-1]+margins[i-1]+margins[i])
    labels[-1] = min(labels[-1], width-margins[-1])
    for i in range(len(labels)-2, -1, -1):
        labels[i] = min(labels[i], labels[i+1]-margins[i]-margins[i+1])

    for match, wavelength, position in zip(matches, wavelengths, labels):
        for ax in (spectrum_ax, trace_ax):
            ax.axvline(wavelength, color=LINE_MARKER, linestyle="--", linewidth=.85, alpha=.9)
        spectrum_ax.annotate(
            match.name, xy=(wavelength, 1), xycoords=spectrum_ax.get_xaxis_transform(),
            xytext=(position / width, 1+.115/height), textcoords="axes fraction",
            color=LINE_MARKER, fontsize=8, ha="center", va="bottom",
            arrowprops=dict(arrowstyle="-", color=LINE_MARKER, linewidth=.7, shrinkB=0),
            annotation_clip=False,
        )


def plot_spectral_pair(fig, product, features, left, top, width, height, *, matches=()):
    trace_height = height * .32
    bottom = top - height
    spectrum_height = height - trace_height - .07 - (.28 if matches else 0)
    trace_ax = panel_axes(fig, left, bottom, width, trace_height)
    spectrum_ax = panel_axes(fig, left, bottom + trace_height + .07, width,
                             spectrum_height, sharex=trace_ax)
    mode = product.element
    count = len(product.native)
    panel_text(fig, left, top + .13, f"{mode}   ·   {count} exposure{'s' if count != 1 else ''}",
               fontsize=11, weight="bold")
    set_display_limits(spectrum_ax, [draw_spectrum(spectrum_ax, product)])
    spectrum_ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    spectrum_ax.tick_params(axis="x", bottom=False, labelbottom=False)
    style_axis(spectrum_ax, grid=True)

    norm = trace_norm(product.image)
    mesh = trace_ax.pcolormesh(
        product.wave_edges/1e4, product.cross_edges, product.image, cmap=TRACE_CMAP,
        norm=norm, rasterized=True,
    )
    trace_ax.axhline(0, ls=":", lw=.7, color=MARKER)
    limits = product.wave_edges[[0, -1]] / 1e4
    matched_waves = {match.wavelength for match in matches}
    for feature in features:
        center = feature.wavelength / 1e4
        if limits[0] <= center <= limits[1]:
            half = feature.half_width / 1e4
            spectrum_ax.axvspan(center-half, center+half, color=MARKER, alpha=.075, zorder=0)
            if feature.wavelength not in matched_waves:
                for ax in (spectrum_ax, trace_ax):
                    ax.axvline(center, color=MARKER, ls="--", lw=.85, alpha=.92)
    if matches:
        annotate_lines(spectrum_ax, trace_ax, matches, width, spectrum_height, limits)
    trace_ax.set(xlim=limits, xlabel="Wavelength (µm)", ylabel="Offset (px)")
    trace_ax.xaxis.set_major_locator(MaxNLocator(nbins=7))
    trace_ax.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True, symmetric=True))
    style_axis(trace_ax)

    cax = panel_axes(fig, left + width + .11, bottom, .085, trace_height)
    colorbar = fig.colorbar(mesh, cax=cax, ticks=[norm.vmin, 0, norm.vmax], format="%.2g")
    colorbar.outline.set(color=RULE, linewidth=.55)
    colorbar.ax.tick_params(labelsize=7.5, labelcolor=MUTED, color=RULE, length=2, pad=2)
    cax.set_title("DN/s", color=MUTED, fontsize=7.5, loc="left", pad=4)


def plot_stamp(ax, name, data, radius):
    extent = (-radius, radius, -radius, radius)
    good = data[np.isfinite(data)]
    if good.size:
        low, high = np.percentile(good, [20, 99.5])
        scale = max((high-low)/5, np.finfo(float).eps)
        ax.imshow(np.arcsinh((data-low)/scale), origin="lower", cmap=STAMP_CMAP,
                  extent=extent, vmin=-.55, vmax=np.arcsinh(5))
    else:
        ax.set_facecolor("#242d3b")
        ax.text(.5, .61, "No image coverage", color="white", fontsize=8,
                ha="center", transform=ax.transAxes)
    ax.plot(0, 0, marker="+", color="#6ee5dd", markersize=10, markeredgewidth=1.15)
    ax.set(xlim=extent[:2], ylim=extent[2:], xticks=[], yticks=[])
    ax.set_title(name, loc="left", color=INK, fontsize=9, pad=5)
    for spine in ax.spines.values():
        spine.set(color=RULE, linewidth=.65)


def annotate_stamp(ax, radius):
    # N is up and E is left in the sampled WCS stamp.
    settings = dict(transform=ax.transAxes, color="white", fontsize=7, zorder=5)
    ax.plot([.17, .17, .08], [.88, .75, .75], color="white", lw=.75, transform=ax.transAxes)
    ax.text(.17, .895, "N", ha="center", va="bottom", **settings)
    ax.text(.068, .75, "E", ha="right", va="center", **settings)
    order = 10. ** np.floor(np.log10(radius))
    arcsec = order * (5 if radius/order >= 5 else 2 if radius/order >= 2 else 1)
    right = .92
    left = right - arcsec / (2 * radius)
    ax.plot([left, right], [.084, .084], color="white", lw=1.25, transform=ax.transAxes)
    ax.text((left+right)/2, .108, f"{arcsec:g}″", ha="center", va="bottom", **settings)


def plot_feature(fig, products, feature, left, bottom, width, height, *, matches=()):
    ax = panel_axes(fig, left, bottom, width, height)
    limits = (feature.wavelength-feature.half_width, feature.wavelength+feature.half_width)
    primary = next(p for p in products if p.element == feature.element)
    values = []
    for product in products:
        if product.calibrated != primary.calibrated:
            continue
        sn = feature.scores.get(product.element, np.nan)
        label = f"{product.element}  {sn:+.1f}σ" if np.isfinite(sn) else product.element
        values.append(draw_spectrum(ax, product, limits, label))
    if any(v is not None for v in values):
        set_display_limits(ax, values, include_zero=False)
        ax.legend(loc="lower right", bbox_to_anchor=(1.03, 1.025), ncols=len(products),
                  borderaxespad=0, frameon=False, handlelength=1.1, handletextpad=.45,
                  columnspacing=.9, labelcolor=MUTED, fontsize=8)
    else:
        ax.text(.5, .52, "No valid samples", ha="center", va="center", color=MUTED,
                fontsize=9, transform=ax.transAxes)
        ax.set_yticks([])
    name = next((match.name for match in matches if abs(match.wavelength-feature.wavelength) < .5), "")
    title = f"{feature.wavelength/1e4:.4f} µm"
    ax.set_title(f"{name} · {title}" if name else title, loc="left", pad=7,
                 color=INK, weight="bold", fontsize=10)
    ax.axvline(feature.wavelength/1e4, color=LINE_MARKER if name else MARKER, ls="--", lw=.85)
    ax.set(xlim=np.asarray(limits)/1e4, xlabel="Wavelength (µm)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.4f}"))
    if any(v is not None for v in values):
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
    style_axis(ax, grid=True)


def plot_quicklook(products, stamps, features, sky, radius, title, output, *, line_matches=()):
    # One feature sits beside the spectra. Several features read as a row
    # of comparable zooms below them.
    side_count = len(features) if len(features) == 1 or (not stamps and len(features) == 2) else 0
    below = features[side_count:]
    sidebar = bool(stamps or side_count)
    angles = angle_diagnostics(products)
    angle_height = .69 if angles else 0
    angles_in_sidebar = bool(angles and sidebar and not below)
    side_width = 3.50
    left = .77
    main_width = 6.39 if sidebar else 7.72
    side_left = left + main_width + 1.08
    width = side_left + side_width + .22 if sidebar else left + main_width + .85

    stamp_columns = min(len(stamps), 2)
    if len(products) > 1 and len(stamps) == 2 and side_count == 0:
        stamp_columns = 1
    stamp_rows = int(np.ceil(len(stamps)/stamp_columns)) if stamps else 0
    stamp_size = 1.65
    if stamp_columns == 1:
        stamp_size = 2.36 if len(stamps) == 1 and side_count == 0 else 1.96
    stamp_height = stamp_rows*(stamp_size+.27) + .21 if stamps else 0
    side_zoom_height = 2.16
    side_height = stamp_height + side_count*side_zoom_height
    if side_count or angles_in_sidebar:
        side_height += .13
    if angles_in_sidebar:
        side_height += angle_height
    mode_gap = .68
    min_pair_height = (1.98 if len(products) > 1 else 2.45) + (.32 if line_matches else 0)
    body_height = max(len(products)*min_pair_height + (len(products)-1)*mode_gap, side_height)
    pair_height = (body_height-(len(products)-1)*mode_gap)/len(products)

    below_cols = min(len(below), 3)
    below_rows = (len(below)+2)//3
    bottom_margin = .49 + (0 if angles_in_sidebar else angle_height)
    bottom_zoom_height = 1.94
    below_height = below_rows*bottom_zoom_height + (.16 if below else 0)

    heading, *subheading = (title or "Roman WFI quicklook").splitlines()
    if sky is not None and not subheading:
        subheading = [f"ICRS {sky[0]:.6f}°, {sky[1]:+.6f}°"]
    header_height = .87 + .21*len(subheading)
    bottom = bottom_margin + below_height
    top = bottom + body_height
    height = top + header_height
    fig = plt.figure(figsize=(width, height), facecolor="white")

    panel_text(fig, left, height-.24, heading, fontsize=17, weight="bold", va="top")
    for i, line in enumerate(subheading):
        panel_text(fig, left, height-.54-.21*i, line, fontsize=9.6, va="top", alpha=.78)
    divider_y = (top + .32)/height
    fig.add_artist(Line2D([left/width, (width-.22)/width], [divider_y, divider_y],
                          transform=fig.transFigure, color=GRID, lw=.9))
    for i, product in enumerate(products):
        y = top-i*(pair_height+mode_gap)
        matches = sorted((match for match in line_matches if match.element == product.element),
                         key=lambda match: match.wavelength)
        plot_spectral_pair(fig, product, features, left, y, main_width, pair_height, matches=matches)

    if stamps:
        panel_text(fig, side_left, top+.13, "Direct images", fontsize=11, weight="bold")
        for i, (name, data) in enumerate(stamps):
            row, col = divmod(i, stamp_columns)
            row_count = min(stamp_columns, len(stamps) - row*stamp_columns)
            row_width = row_count*stamp_size + (row_count-1)*.19
            x = side_left + (side_width-row_width)/2 + col*(stamp_size+.19)
            y = top - .22 - stamp_size - row*(stamp_size+.27)
            ax = panel_axes(fig, x, y, stamp_size, stamp_size)
            plot_stamp(ax, name, data, radius)
            if i == 0:
                annotate_stamp(ax, radius)
    for i, feature in enumerate(features[:side_count]):
        y = top - stamp_height - (i+1)*side_zoom_height + .31
        plot_feature(fig, products, feature, side_left, y, side_width, 1.46, matches=line_matches)

    if below:
        space = .53
        slot = min(3.55, (width-left-.24-space*(below_cols-1))/below_cols)
        zoom_left = (width - below_cols*slot - (below_cols-1)*space)/2 + .20
        for i, feature in enumerate(below):
            row, col = divmod(i, below_cols)
            x = zoom_left + col*(slot+space)
            y = bottom_margin + (below_rows-1-row)*bottom_zoom_height
            plot_feature(fig, products, feature, x, y, slot, 1.42, matches=line_matches)

    if angles_in_sidebar:
        plot_angles(fig, angles, side_left, top-side_height, side_width)
    elif angles:
        plot_angles(fig, angles, left, .14, width-left-.22)

    fig.savefig(output, dpi=175, facecolor=fig.get_facecolor())
    plt.close(fig)

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectra", type=Path, nargs="+", help="extraction FITS, one per disperser")
    parser.add_argument("--image", nargs=2, action="append", metavar=("LABEL", "PATH"),
                        help="repeat for Roman ASDF or celestial FITS direct images")
    parser.add_argument("--sky", nargs=2, type=float, metavar=("RA", "DEC"),
                        help="image stamp center in ICRS degrees; defaults to the extraction header")
    parser.add_argument("--stamp-radius", type=float, default=1.25, help="stamp half-width in arcseconds")
    parser.add_argument("--feature", type=float, action="append", metavar="MICRON",
                        help="explicit feature center in µm; repeat to override automatic selection")
    parser.add_argument("--max-features", type=int, default=3, help="maximum number of automatic zooms")
    parser.add_argument("--min-sn", type=float, default=4.0, help="minimum absolute local S/N for automatic zooms")
    parser.add_argument("--redshift", type=float, help="known redshift for emission-line annotations")
    parser.add_argument("--line-min-sn", type=float, default=5.0, help="minimum local S/N for line annotations")
    parser.add_argument("--title", help="figure title")
    parser.add_argument("-o", "--output", type=Path, required=True, help="PNG or PDF output")
    args = parser.parse_args(argv)
    if args.max_features < 0 or not np.isfinite(args.min_sn) or args.min_sn <= 0:
        parser.error("--max-features must be nonnegative and --min-sn must be positive")
    if not np.isfinite(args.stamp_radius) or args.stamp_radius <= 0:
        parser.error("--stamp-radius must be positive")
    if args.feature and not np.all(np.isfinite(args.feature) & (np.asarray(args.feature) > 0)):
        parser.error("feature wavelengths must be positive and finite")
    if args.redshift is not None and (not np.isfinite(args.redshift) or args.redshift <= -1):
        parser.error("--redshift must be finite and greater than -1")
    if not np.isfinite(args.line_min_sn) or args.line_min_sn <= 0:
        parser.error("--line-min-sn must be positive and finite")
    try:
        products = sorted((load_product(path) for path in args.spectra), key=lambda p: p.element)
        if len({p.element for p in products}) != len(products):
            raise ValueError("supply one extraction FITS per disperser")
        sky = args.sky or next((p.sky for p in products if p.sky is not None), None)
        if args.image and sky is None:
            raise ValueError("use --sky to locate image cutouts when extraction coordinates are absent")
        stamps = [(name, load_stamp(Path(path), sky, args.stamp_radius)) for name, path in args.image or []]
        features = select_features(products, args.feature, args.max_features, args.min_sn)
        matches = (match_emission_lines(products, args.redshift, min_sn=args.line_min_sn)
                   if args.redshift is not None else [])
        title = args.title
        if args.redshift is not None:
            title = f"{title or 'Roman WFI quicklook'}\nz = {args.redshift:g}"
            if sky is not None:
                title += f"  ·  ICRS {sky[0]:.6f}°, {sky[1]:+.6f}°"
        plot_quicklook(products, stamps, features, sky, args.stamp_radius, title, args.output,
                       line_matches=matches)
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"{parser.prog}: {error}\n")
    print(args.output)


if __name__ == "__main__":
    main()
