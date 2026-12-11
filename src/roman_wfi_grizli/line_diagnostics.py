"""Native-bin line measurements and emission-line matches at a known redshift."""

from dataclasses import dataclass

import numpy as np
from scipy.signal import find_peaks
from scipy.special import ndtr


HA_VACUUM = 6564.614
LIGHT_SPEED = 299792.458
BANDPASS = {"G150": (10000, 19300), "P127": (7500, 18000)}


# Vacuum rest wavelengths in Å. Multiplets listed as one label use a
# representative wavelength. The [O III] check uses the stronger component.
# Optical values follow DESI FastSpecFit and SDSS, with NIR values from the
# Euclid Q1 quasar emission-line table.
EMISSION_LINES = (
    ("Mg II", 2799.94, True),
    ("[O II]", 3728.48, False),
    ("[Ne III]", 3869.86, False),
    ("Hδ", 4102.892, True),
    ("Hγ", 4341.692, True),
    ("He II", 4687.02, True),
    ("Hβ", 4862.683, True),
    ("[O III]", 5008.240, False),
    ("He I 5876", 5877.249, True),
    ("Hα", HA_VACUUM, True),
    ("[S III] 9069", 9071.10, False),
    ("[S III] 9531", 9533.20, False),
    ("He I 10830", 10833.2, True),
    ("Paγ", 10940.98, True),
    ("Paβ", 12821.43, True),
    ("Paα", 18755.80, True),
)


@dataclass(frozen=True)
class LineMatch:
    name: str
    element: str
    wavelength: float
    peak: float
    sn: float
    n_usable: int
    n_support: int


def line_fit(spectrum, center, velocity_sigma, bandpass):
    """Fit an integrated Gaussian and a sloping continuum to one exposure."""
    wave, lo, hi, value, rms = (
        spectrum.wave, spectrum.lo, spectrum.hi, spectrum.value, spectrum.rms
    )
    native_width = np.interp(center, wave, hi - lo)
    width = np.hypot(center * velocity_sigma / LIGHT_SPEED, native_width)
    half = max(220., 5.2 * width)
    valid = (np.abs(wave - center) <= half) & np.isfinite(value) & np.isfinite(rms) & (rms > 0)
    valid &= (wave >= bandpass[0]) & (wave <= bandpass[1])
    if np.count_nonzero(valid) < 7:
        return np.nan, 0., 1.
    valid &= rms <= 6. * np.median(rms[valid])
    if np.count_nonzero(valid) < 7:
        return np.nan, 0., 1.
    wave, lo, hi, value, rms = (column[valid] for column in (wave, lo, hi, value, rms))
    if (wave[0] > center - 2*width or wave[-1] < center + 2*width
            or not np.any((lo <= center) & (hi >= center))):
        return np.nan, 0., 1.
    profile = (ndtr((hi - center) / width) - ndtr((lo - center) / width)) / ((hi - lo) * rms)
    design = np.column_stack((np.ones(wave.size), (wave - center) / half))
    weighted_design = design / rms[:, None]
    normalized = value / rms
    continuum, _ = np.linalg.qr(weighted_design)
    profile -= continuum @ (continuum.T @ profile)
    side = np.abs(wave - center) > 2.2 * width
    scale = 1.
    if np.count_nonzero(side) >= 6:
        coeff = np.linalg.lstsq(weighted_design[side], normalized[side], rcond=None)[0]
        residual = (normalized - weighted_design @ coeff)[side]
        scale = max(1., 1.4826 * np.median(np.abs(residual - np.median(residual))))
    return float(profile @ normalized), float(profile @ profile), scale


def summed_score(fits_by_exposure):
    terms = [(signal, info) for signal, info in fits_by_exposure if info > 0]
    if not terms:
        return np.nan, np.nan, 0
    signal, info = np.sum(terms, axis=0)
    return signal / np.sqrt(info), signal / info, len(terms)


def _nearby_match(product, name, wavelength, widths, min_sn):
    bandpass = BANDPASS[product.element]
    lower = max(bandpass[0], product.wave_edges[0])
    upper = min(bandpass[1], product.wave_edges[-1])
    if not lower < wavelength < upper:
        return None
    step = np.median([np.interp(wavelength, s.wave, s.hi - s.lo) for s in product.native])
    tolerance = max(1.5 * step, wavelength * 1500. / LIGHT_SPEED)
    # Samples just outside the search window distinguish a peak from a rising
    # or falling wing whose maximum is outside the permitted displacement.
    shifts = np.arange(-8, 9) * (tolerance / 7)
    centers = wavelength + shifts
    matches = []
    for width in widths:
        scores, usable, supporting = [], [], []
        for center in centers:
            terms = np.array([line_fit(s, center, width, bandpass) for s in product.native])
            individual = terms[:, :2] / terms[:, 2, None]**2
            score, _, count = summed_score(individual)
            valid = individual[:, 1] > 0
            exposure_scores = individual[valid, 0] / np.sqrt(individual[valid, 1])
            scores.append(score)
            usable.append(count)
            supporting.append(np.count_nonzero(exposure_scores >= 2.))
        peaks, _ = find_peaks(np.nan_to_num(scores, nan=-np.inf), height=min_sn)
        for i in peaks:
            required = max(2, (usable[i]+1)//2) if usable[i] > 1 else 1
            if not np.all(np.isfinite(scores[i-1:i+2])) or supporting[i] < required:
                continue
            matches.append(LineMatch(name, product.element, wavelength, centers[i],
                                     scores[i], usable[i], supporting[i]))
    return max(matches, key=lambda match: match.sn, default=None)


def match_emission_lines(products, redshift, *, min_sn=5., velocity_sigma=1500.):
    """Report profiles near vacuum wavelengths redshifted by the supplied z."""
    matches = []
    for product in products:
        for name, rest, broad in EMISSION_LINES:
            widths = (0., velocity_sigma) if broad else (0.,)
            match = _nearby_match(product, name, rest * (1 + redshift), widths, min_sn)
            if match is not None:
                matches.append(match)
    return matches
