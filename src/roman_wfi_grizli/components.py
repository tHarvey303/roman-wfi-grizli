"""Simultaneous optimal extraction of a compact group of WFI traces."""

from dataclasses import dataclass

import numpy as np
from scipy.special import ndtr, stdtr

from .extraction import Extraction, _OptimalBeam, _sample_trace, _validate_images
from .roman_trace import Trace


@dataclass(frozen=True)
class Component:
    """Registered first-order trace and pixel-integrated cross-dispersion profile.

    Use sigma for a Gaussian or provide both fwhm and beta for a Moffat.
    Widths are detector pixels. The Gaussian default follows extract().
    """

    trace: Trace
    sigma: float | None = None
    fwhm: float | None = None
    beta: float | None = None

    def __post_init__(self):
        if self.fwhm is not None or self.beta is not None:
            if self.sigma is not None or self.fwhm is None or self.beta is None:
                raise ValueError("Specify either Gaussian sigma or Moffat fwhm and beta.")
            if not np.isfinite([self.fwhm, self.beta]).all() or self.fwhm <= 0 or self.beta <= .5:
                raise ValueError("Moffat profiles require finite fwhm > 0 and beta > 0.5.")


@dataclass
class JointExtraction:
    """Spectra in wavelength order and rate covariance in native detector order.

    covariance[k, i, j] is indexed by the detector coordinate bins[k] along
    dispersion and the insertion order of spectra. Rejected or absent
    components have NaN entries. Sky has been marginalized out.
    """

    spectra: dict[str, Extraction]
    bins: np.ndarray
    covariance: np.ndarray
    dispersion_axis: str


def moffat_profile(delta, fwhm, beta):
    """Integrate a normalized one-dimensional Moffat over each detector pixel."""
    df = 2*beta - 1
    scale = 2*np.sqrt(df * np.expm1(np.log(2.) / beta)) / fwhm
    return stdtr(df, (delta + .5)*scale) - stdtr(df, (delta - .5)*scale)


def spatial_fit(science, error, valid, profiles, *, fit_background=True):
    """Fit one set of amplitudes per detector bin on a common pixel mask.

    Images have shape (bins, cross-dispersion pixels), profiles add a final
    component axis. Fit the whitened design matrix directly by SVD. Its
    pseudoinverse permits components to start and end on different rows.
    """
    design = profiles
    if fit_background:
        design = np.concatenate((profiles, np.ones((*science.shape, 1))), axis=-1)
    signal = np.where(valid, science, 0.)
    inv_err = np.divide(1., error, out=np.zeros_like(error, dtype=float), where=valid)
    weighted = design * inv_err[:, :, None]
    inverse = np.linalg.pinv(weighted, rcond=1e-5)
    coeff = np.einsum("rij,rj->ri", inverse, signal * inv_err)
    covariance = inverse @ inverse.swapaxes(1, 2)
    identifiable = np.einsum("rij,rji->ri", inverse, weighted) > .999
    return design, signal, inv_err**2, coeff, covariance, identifiable


def extract_components(science, error, components, *, dq=None, bad_bits=0xFFFFFFFF,
                       contamination=None, padding=12, cutout_half_width=8,
                       fit_background=True, min_profile_coverage=.5,
                       max_variance_inflation=25.):
    """Jointly extract a mapping of names to Component objects on one detector.

    Fit the rectangle spanning the registered traces plus padding on either
    side. Each native pixel enters the fit once. Retain each component's own
    wavelength grid, including decreasing detector coordinates for P127.
    The optional fixed contamination image is in DN/s. All uncertainties
    condition on the supplied profiles, registration and fixed image.
    """
    from grizli.model import GrismDisperser

    science, error, dq, contamination = _validate_images(
        science, error, dq, bad_bits, contamination, min_profile_coverage)
    if not components:
        raise ValueError("Supply at least one named component.")
    for width in (padding, cutout_half_width):
        if not isinstance(width, (int, np.integer)) or width < 0:
            raise ValueError("Padding and cutout half-width must be nonnegative integers.")
    if not np.isfinite(max_variance_inflation) or max_variance_inflation <= 1:
        raise ValueError("Maximum variance inflation must be finite and greater than one.")

    samples = {name: _sample_trace(source.trace, science.shape, source.sigma)
               for name, source in components.items()}
    axis = next(iter(samples.values()))[0]
    if any(v[0] != axis for v in samples.values()):
        raise ValueError("All components must disperse along the same detector axis.")
    bins = np.arange(min(v[1].min() for v in samples.values()),
                     max(v[1].max() for v in samples.values()) + 1)
    size = science.shape[1 if axis == "y" else 0]
    left = max(0, int(np.floor(min(v[2].min() for v in samples.values()))) - padding)
    right = min(size, int(np.ceil(max(v[2].max() for v in samples.values()))) + padding + 1)
    if left >= right:
        raise ValueError("The group has no pixels on this detector.")
    cross_pixels = np.arange(left, right)
    detector = (bins[:, None], cross_pixels[None, :])
    if axis == "x":
        detector = detector[::-1]
    values = science[detector].astype(float)
    rms = error[detector].astype(float)
    valid = np.isfinite(values) & np.isfinite(rms) & (rms > 0)
    if dq is not None:
        valid &= (dq[detector].astype(np.uint64) & bad_bits) == 0
    fixed = np.zeros_like(values) if contamination is None else contamination[detector]
    valid &= np.isfinite(fixed)

    profiles = np.zeros((*values.shape, len(components)))
    for j, (name, source) in enumerate(components.items()):
        _, along, cross, _, _, _, sigma = samples[name]
        delta = cross_pixels[None, :] - cross[:, None]
        if source.fwhm is None:
            profile = ndtr((delta+.5)/sigma[:, None]) - ndtr((delta-.5)/sigma[:, None])
        else:
            profile = moffat_profile(delta, source.fwhm, source.beta)
        profiles[along - bins[0], :, j] = profile

    design, signal, weight, coeff, cov, identity = spatial_fit(
        values - fixed, rms, valid, profiles, fit_background=fit_background)
    n = len(components)
    predicted = fixed + np.einsum("rkj,rj->rk", profiles, coeff[:, :n])
    coverage = np.einsum("rkj,rk->rj", profiles, valid)
    self_info = np.einsum("rkj,rk->rj", profiles**2, weight)
    variance = np.diagonal(cov[:, :n, :n], axis1=1, axis2=2)
    accepted = (identity[:, :n] & (coverage >= min_profile_coverage) & (variance > 0)
                & (variance * self_info < max_variance_inflation))
    background = coeff[:, -1] if fit_background else np.zeros(len(bins))
    background_err = np.sqrt(cov[:, -1, -1]) if fit_background else np.zeros(len(bins))

    spectra = {}
    for j, (name, sample) in enumerate(samples.items()):
        _, along, cross, wave, lo, hi, _ = sample
        k = along - bins[0]
        good = accepted[k, j]
        rate, rate_error = np.full_like(wave, np.nan), np.full_like(wave, np.nan)
        if good.any():
            # Project out the other components and sky in the same weighted
            # space. Horne weighting then yields the marginal rate and error.
            selected = k[good]
            projection = cov[selected, :, j] / variance[selected, j, None]
            clean = np.einsum("rki,ri->rk", design[selected], projection).T
            beam = _OptimalBeam(wave[good], clean)
            _, rate[good], rate_error[good] = GrismDisperser.optimal_extract(
                beam, signal[selected].T, ivar=weight[selected].T)

        off = np.arange(-cutout_half_width, cutout_half_width + 1)
        cc = np.floor(cross+.5).astype(int)[None, :] + off[:, None]
        aa = np.broadcast_to(along, cc.shape)
        inside = (cc >= left) & (cc < right)
        point = k[None, :], np.clip(cc - left, 0, right - left - 1)

        def cutout(array):
            return np.where(inside, array[point], np.nan)

        usable = inside & valid[point] & good[None, :]
        # A fit constrained only by faint wings can extrapolate to enormous
        # counts in a masked core. Never report such pixels as a subtraction.
        other = predicted - profiles[:, :, j]*coeff[:, j, None]
        contamination_cutout = np.where(usable, cutout(other), np.nan)
        tx, ty, xx, yy = (cross, along, cc, aa) if axis == "y" else (along, cross, aa, cc)
        spectra[name] = Extraction(
            wave, lo, hi, tx, ty, rate, rate_error, None, None,
            background[k], background_err[k], usable.sum(axis=0), coverage[k, j],
            cutout(values), cutout(rms), contamination_cutout, usable,
            cutout(profiles[:, :, j]), xx, yy, axis)

    usable_pairs = accepted[:, :, None] & accepted[:, None, :]
    return JointExtraction(spectra, bins, np.where(usable_pairs, cov[:, :n, :n], np.nan), axis)
