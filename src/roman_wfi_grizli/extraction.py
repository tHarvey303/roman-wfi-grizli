"""Detector-native extraction with Grizli's Horne weighting."""

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import ndtr


@dataclass
class Extraction:
    """Native detector bins in increasing wavelength order (Å).

    The 2D cutout includes the sideband rows when a background was fitted.
    """

    wavelength: np.ndarray
    wave_lo: np.ndarray
    wave_hi: np.ndarray
    x: np.ndarray
    y: np.ndarray
    rate: np.ndarray
    rate_error: np.ndarray
    flux: np.ndarray | None
    flux_error: np.ndarray | None
    background: np.ndarray
    background_error: np.ndarray
    n_valid: np.ndarray
    profile_coverage: np.ndarray
    science: np.ndarray
    error: np.ndarray
    contamination: np.ndarray
    valid: np.ndarray
    profile: np.ndarray
    detector_x: np.ndarray
    detector_y: np.ndarray
    dispersion_axis: str
    neighbor_rate: np.ndarray | None = None
    neighbor_rate_error: np.ndarray | None = None
    target_neighbor_covariance: np.ndarray | None = None


@dataclass
class CombinedSpectrum:
    """Inverse-variance combination of rebinned flux densities."""

    wavelength: np.ndarray
    wave_lo: np.ndarray
    wave_hi: np.ndarray
    flux: np.ndarray
    flux_error: np.ndarray
    n_exposures: np.ndarray
    calibrated: bool


@dataclass
class _OptimalBeam:
    """State consumed by Grizli's optimal extraction method."""

    lam: np.ndarray
    optimal_profile: np.ndarray

    @property
    def sh_beam(self):
        return self.optimal_profile.shape


def _sample_trace(trace, shape, sigma):
    wave, x, y = (np.asarray(v, dtype=float) for v in (trace.wavelength, trace.x, trace.y))
    if wave.ndim != 1 or wave.size < 2 or x.shape != wave.shape or y.shape != wave.shape:
        raise ValueError("trace wavelength, x and y must be matching 1D arrays of length >= 2")
    if not np.all(np.isfinite(wave)) or not np.all(np.diff(wave) > 0):
        raise ValueError("trace wavelengths must be finite and strictly increasing")
    # GDPS masks both coordinates beyond the distortion domain. Only trim
    # invalid ends, never interpolate through an internal gap.
    samples = np.flatnonzero(~(np.isnan(x) & np.isnan(y)))
    if samples.size < 2:
        raise ValueError("trace has fewer than two defined positions")
    span = slice(samples[0], samples[-1] + 1)
    wave, x, y = wave[span], x[span], y[span]
    if not np.all(np.isfinite([x, y])):
        raise ValueError("trace coordinates must be finite within their valid range")
    candidates = []
    for name, along, cross, size in (("x", x, y, shape[1]), ("y", y, x, shape[0])):
        delta = np.diff(along)
        if np.all(delta > 0) or np.all(delta < 0):
            candidates.append((name, along, cross, size))
    if not candidates:
        raise ValueError("trace must be monotone along a detector axis for native-column extraction")
    axis, along, cross, size = max(candidates, key=lambda item: np.ptp(item[1]))
    order = np.argsort(along)
    low = max(0, int(np.ceil(along[order[0]] + 0.5)))
    high = min(size - 1, int(np.floor(along[order[-1]] - 0.5)))
    centers = np.arange(low, high + 1)
    if centers.size == 0:
        raise ValueError("trace has no complete wavelength bin along the detector")
    if along[0] > along[-1]:
        centers = centers[::-1]
    spline = PchipInterpolator(along[order], wave[order], extrapolate=False)
    wavelengths = spline(centers)
    a, b = spline(centers - 0.5), spline(centers + 0.5)
    cross_center = PchipInterpolator(along[order], cross[order], extrapolate=False)(centers)

    widths = getattr(trace, "fwhm", None)
    if sigma is None and widths is not None:
        widths = np.asarray(widths, dtype=float)
        if widths.shape != np.shape(trace.wavelength):
            raise ValueError("trace FWHM must match trace wavelength")
        widths = widths[span]
        good = np.isfinite(widths) & (widths > 0)
        if np.any(good):
            sigma = np.interp(wavelengths, wave[good], widths[good]) / np.sqrt(8 * np.log(2))
    if sigma is None:
        sigma = 1.0
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), wavelengths.shape)
    if not np.all(np.isfinite(sigma) & (sigma > 0)):
        raise ValueError("cross-dispersion PSF sigma must be positive and finite")
    return axis, centers, cross_center, wavelengths, np.minimum(a, b), np.maximum(a, b), sigma


def _cutout(science, error, dq, bad_bits, contamination, axis, centers, cross_center, offsets,
            neighbor_profile):
    cross_pixels = np.floor(cross_center + 0.5).astype(int)[None, :] + offsets[:, None]
    along_pixels = np.broadcast_to(centers, cross_pixels.shape)
    x, y = (along_pixels, cross_pixels) if axis == "x" else (cross_pixels, along_pixels)
    ny, nx = science.shape
    inside = (x >= 0) & (x < nx) & (y >= 0) & (y < ny)
    detector = y[inside], x[inside]
    values = np.full(x.shape, np.nan)
    rms = np.full(x.shape, np.nan)
    contam = np.zeros(x.shape)
    values[inside] = science[detector]
    rms[inside] = error[detector]
    if contamination is not None:
        contam[inside] = contamination[detector]
    valid = inside & np.isfinite(values) & np.isfinite(rms) & (rms > 0) & np.isfinite(contam)
    if dq is not None:
        valid[inside] &= (np.asarray(dq[detector], dtype=np.uint64) & bad_bits) == 0
    neighbor = None
    if neighbor_profile is not None:
        neighbor = np.zeros(x.shape)
        neighbor[inside] = neighbor_profile[detector]
        valid &= np.isfinite(neighbor)
        neighbor = np.nan_to_num(neighbor, nan=0.0)
    return x, y, cross_pixels, values, rms, contam, valid, neighbor


def _validate_images(science, error, dq, bad_bits, contamination, min_profile_coverage):
    science = np.asarray(science)
    error = np.asarray(error)
    if science.ndim != 2 or science.shape != error.shape or 0 in science.shape:
        raise ValueError("science and one-sigma error must be matching 2D arrays")
    if dq is not None:
        dq = np.asarray(dq)
        if dq.shape != science.shape or not np.issubdtype(dq.dtype, np.integer):
            raise ValueError("DQ must be an integer array with the same shape as science")
    if contamination is not None:
        contamination = np.asarray(contamination)
        if contamination.shape != science.shape:
            raise ValueError("contamination must have the same shape as science")
    if not isinstance(bad_bits, (int, np.integer)) or not 0 <= bad_bits <= np.iinfo(np.uint64).max:
        raise ValueError("bad_bits must be an unsigned integer mask")
    if not 0 <= min_profile_coverage <= 1:
        raise ValueError("minimum profile coverage must be between zero and one")
    return science, error, dq, contamination


def calibrate(result, absflux, detector):
    """Apply a Roman ABSFLUX response on this source's native wavelength bins."""
    response = absflux.response(detector, result.wavelength, result.wave_hi - result.wave_lo)
    good = np.isfinite(response) & (response > 0)
    result.flux = np.divide(result.rate, response, out=np.full_like(response, np.nan), where=good)
    result.flux_error = np.divide(result.rate_error, response, out=np.full_like(response, np.nan), where=good)


def extract(science, error, trace, *, dq=None, bad_bits=0xFFFFFFFF, contamination=None,
            neighbor_profile=None, sigma=None, half_width=5, background_width=5,
            min_profile_coverage=0.5):
    """Use ``GrismDisperser.optimal_extract`` on a Roman detector cutout.

    Science and one-sigma errors are co-registered arrays of count rates.
    DQ is a bit mask, and an optional contamination model has science units.
    A dimensionless neighbor profile supplies the fraction of a neighbor's
    flux in each detector pixel. Fit its amplitude independently per native
    bin and marginalize over it in the target uncertainty. A zero column
    disables the neighbor, and NaNs mask individual pixels.
    The cross-dispersion profile is a pixel-integrated Gaussian centered on
    the optical-model trace. ``sigma`` overrides the reference PSF width in
    detector pixels. The fallback without either width is one pixel.

    ``half_width`` sets the extraction aperture around the nearest detector
    pixel. With ``background_width`` positive, jointly fit a local constant
    per dispersion pixel, including that many sideband pixels on either
    side. The reported uncertainty marginalizes over the background.
    A bin requires at least ``min_profile_coverage`` of the total normalized
    profile in usable aperture pixels.
    """
    from grizli.model import GrismDisperser

    science, error, dq, contamination = _validate_images(
        science, error, dq, bad_bits, contamination, min_profile_coverage)
    if neighbor_profile is not None:
        neighbor_profile = np.asarray(neighbor_profile)
        if neighbor_profile.shape != science.shape:
            raise ValueError("neighbor profile must have the same shape as science")
        if (neighbor_profile.dtype.kind not in "fiub" or np.any(neighbor_profile < 0)
                or np.any(np.isinf(neighbor_profile))):
            raise ValueError("neighbor profile must contain nonnegative fractions or NaNs")
    for width in (half_width, background_width):
        if not isinstance(width, (int, np.integer)) or width < 0:
            raise ValueError("extraction and background widths must be nonnegative integers")

    axis, centers, cross_center, wave, lo, hi, sigma = _sample_trace(trace, science.shape, sigma)
    width = half_width + background_width
    offsets = np.arange(-width, width + 1)
    x, y, cross_pixels, values, rms, contam, valid, neighbor = _cutout(
        science, error, dq, bad_bits, contamination, axis, centers, cross_center, offsets,
        neighbor_profile,
    )
    aperture = np.abs(offsets) <= half_width
    ivar = np.zeros_like(rms)
    ivar[valid] = 1.0 / rms[valid] ** 2
    signal = np.where(valid, values - contam, 0.0)
    delta = cross_pixels - cross_center
    profile = ndtr((delta + 0.5) / sigma) - ndtr((delta - 0.5) / sigma)

    background = np.zeros_like(wave)
    background_error = np.zeros_like(wave)
    fit_profile = profile
    if background_width:
        has_aperture = valid[aperture].any(axis=0)
        has_background = valid[~aperture].any(axis=0)
        valid[:, ~(has_aperture & has_background)] = False
        ivar[:, ~(has_aperture & has_background)] = 0.0
        weight_sum = ivar.sum(axis=0)
        weighted_profile = np.zeros_like(wave)
        np.divide((signal * ivar).sum(axis=0), weight_sum, out=background, where=weight_sum > 0)
        np.divide((profile * ivar).sum(axis=0), weight_sum, out=weighted_profile, where=weight_sum > 0)
        # Project the data and profile orthogonally to the constant background
        # in inverse-variance space. Grizli then fits the source amplitude.
        signal = signal - background
        fit_profile = profile - weighted_profile

    if neighbor is not None:
        # Remove the neighbor from both the data and the target template in
        # the same weighted space used for the constant background.
        neighbor_mean = np.zeros_like(wave)
        if background_width:
            np.divide((neighbor * ivar).sum(axis=0), weight_sum, out=neighbor_mean, where=weight_sum > 0)
        centered_neighbor = neighbor - neighbor_mean
        neighbor_information = (centered_neighbor**2 * ivar).sum(axis=0)
        active = np.any((neighbor > 0) & (ivar > 0), axis=0)
        unprojected_neighbor = (neighbor**2 * ivar).sum(axis=0)
        neighbor_fit = neighbor_information > 1e-12 * unprojected_neighbor
        neighbor_from_data = np.divide((centered_neighbor * signal * ivar).sum(axis=0),
                                       neighbor_information, out=np.zeros_like(wave), where=neighbor_fit)
        neighbor_from_target = np.divide((centered_neighbor * fit_profile * ivar).sum(axis=0),
                                         neighbor_information, out=np.zeros_like(wave), where=neighbor_fit)
        target_information = (fit_profile**2 * ivar).sum(axis=0)
        signal = signal - centered_neighbor * neighbor_from_data
        fit_profile = fit_profile - centered_neighbor * neighbor_from_target

    coverage = (profile[aperture] * valid[aperture]).sum(axis=0)
    denominator = (fit_profile**2 * ivar).sum(axis=0)
    good = (denominator > 0) & (coverage >= min_profile_coverage)
    if neighbor is not None:
        good &= (~active | neighbor_fit) & (denominator > 1e-12 * target_information)
    if not np.any(good):
        raise ValueError("no usable detector pixels along the trace")
    rate = np.full_like(wave, np.nan)
    rate_error = np.full_like(wave, np.nan)
    # The Roman optical model and native pixel profile supply the three beam
    # attributes used by Grizli. No legacy aXe beam geometry is needed here.
    beam = _OptimalBeam(wave[good], fit_profile[:, good])
    _, rate[good], rate_error[good] = GrismDisperser.optimal_extract(
        beam, signal[:, good], ivar=ivar[:, good]
    )
    neighbor_rate = neighbor_rate_error = target_neighbor_covariance = None
    if neighbor is not None:
        modeled = good & neighbor_fit
        neighbor_rate = np.full_like(rate, np.nan)
        neighbor_rate_error = np.full_like(rate, np.nan)
        target_neighbor_covariance = np.full_like(rate, np.nan)
        neighbor_rate[modeled] = (neighbor_from_data[modeled]
                                  - neighbor_from_target[modeled] * rate[modeled])
        neighbor_rate_error[modeled] = np.hypot(1 / np.sqrt(neighbor_information[modeled]),
                                               neighbor_from_target[modeled] * rate_error[modeled])
        target_neighbor_covariance[modeled] = -neighbor_from_target[modeled] * rate_error[modeled]**2
        contam[:, modeled] += neighbor[:, modeled] * neighbor_rate[modeled]
    if background_width:
        background[good] -= weighted_profile[good] * rate[good]
        background_error[good] = np.hypot(1 / np.sqrt(weight_sum[good]), weighted_profile[good] * rate_error[good])
        if neighbor is not None:
            background[modeled] -= neighbor_mean[modeled] * neighbor_rate[modeled]
            sky_from_target = weighted_profile[modeled] - neighbor_mean[modeled] * neighbor_from_target[modeled]
            background_error[modeled] = np.sqrt(
                1 / weight_sum[modeled] + neighbor_mean[modeled]**2 / neighbor_information[modeled]
                + (sky_from_target * rate_error[modeled])**2
            )
        background[~good] = np.nan
        background_error[~good] = np.nan

    sensitivity = getattr(trace, "sensitivity", None)
    flux = flux_error = None
    if sensitivity is not None:
        source_wave = np.asarray(trace.wavelength, dtype=float)
        sensitivity = np.asarray(sensitivity, dtype=float)
        if sensitivity.shape != source_wave.shape:
            raise ValueError("trace sensitivity must match trace wavelength")
        response = np.interp(wave, source_wave, sensitivity)
        positive = np.isfinite(response) & (response > 0)
        flux, flux_error = np.full_like(wave, np.nan), np.full_like(wave, np.nan)
        np.divide(rate, response, out=flux, where=positive)
        np.divide(rate_error, response, out=flux_error, where=positive)

    tx, ty = (centers, cross_center) if axis == "x" else (cross_center, centers)
    return Extraction(
        wave, lo, hi, tx, ty, rate, rate_error, flux, flux_error, background, background_error,
        valid.sum(axis=0), coverage, values, rms, contam, valid, profile, x, y, axis,
        neighbor_rate, neighbor_rate_error, target_neighbor_covariance,
    )


def combine(extractions, edges=None):
    """Combine independent exposures on a common wavelength grid in Å.

    The default grid starts with the native grid of the exposure with the
    widest wavelength span and extends to include coverage from the other
    exposures. A contribution requires complete bin coverage from usable
    pixels in that exposure. With no sensitivity, report count rate per Å
    and combine only exposures with comparable detector response.
    Rebinning can correlate adjacent output bins. Reported uncertainties
    are marginal one-sigma values.
    """
    results = tuple(extractions)
    if not results:
        raise ValueError("at least one extraction is required")
    calibrated = results[0].flux is not None
    if any((result.flux is not None) != calibrated for result in results):
        raise ValueError("convert all spectra to the same units before combining")
    if edges is None:
        template = max(results, key=lambda result: result.wave_hi[-1] - result.wave_lo[0])
        native = np.concatenate([np.r_[result.wave_lo, result.wave_hi[-1]] for result in results])
        blue = native[native < template.wave_lo[0] - 1e-8]
        red = native[native > template.wave_hi[-1] + 1e-8]
        edges = np.sort(np.r_[blue, template.wave_lo, template.wave_hi[-1], red])
        edges = edges[np.r_[True, np.diff(edges) > 1e-8]]
    edges = np.asarray(edges, dtype=float)
    if (edges.ndim != 1 or edges.size < 2 or not np.all(np.isfinite(edges))
            or not np.all(np.diff(edges) > 0)):
        raise ValueError("combination edges must be finite and strictly increasing")
    lo, hi = edges[:-1], edges[1:]
    span = hi - lo
    total_weight = np.zeros_like(lo)
    total_signal = np.zeros_like(lo)
    n_exposures = np.zeros_like(lo, dtype=int)
    for result in results:
        if calibrated:
            density, rms = result.flux, result.flux_error
        else:
            native_width = result.wave_hi - result.wave_lo
            density, rms = result.rate / native_width, result.rate_error / native_width
        good = np.isfinite(density) & np.isfinite(rms) & (rms > 0)
        first = np.searchsorted(result.wave_hi, lo, side="right")
        last = np.searchsorted(result.wave_lo, hi, side="left")
        for i in np.flatnonzero(last > first):
            idx = np.arange(first[i], last[i])
            idx = idx[good[idx]]
            overlap = np.minimum(result.wave_hi[idx], hi[i]) - np.maximum(result.wave_lo[idx], lo[i])
            covered = overlap.sum()
            if covered <= 0 or not np.isclose(covered, span[i], rtol=1e-8, atol=1e-8):
                continue
            fraction = overlap / covered
            variance = np.sum((fraction * rms[idx]) ** 2)
            total_signal[i] += np.dot(fraction, density[idx]) / variance
            total_weight[i] += 1.0 / variance
            n_exposures[i] += 1
    valid = total_weight > 0
    flux, flux_error = np.full_like(lo, np.nan), np.full_like(lo, np.nan)
    flux[valid] = total_signal[valid] / total_weight[valid]
    flux_error[valid] = 1.0 / np.sqrt(total_weight[valid])
    return CombinedSpectrum((lo + hi) / 2, lo, hi, flux, flux_error, n_exposures, calibrated)
