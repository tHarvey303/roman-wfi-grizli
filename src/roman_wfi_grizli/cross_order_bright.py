"""Wide-field G150 response measured from bright stars on the focal plane.

This is the total broad light, including the overlap with the bows and
order two. The stack doesn't separate scattered light from higher orders.
"""
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import numpy as np
from scipy import ndimage as ndi

from .cross_order_response import ramp


REFERENCE = "g150_cross_bright_v1.npz"
MIN_JY = .34  # H ~= 8.7, fade the extension in over the next magnitude


@cache
def _profile():
    with files(__package__).joinpath("references", REFERENCE).open("rb") as stream:
        with np.load(stream) as data:
            return data["profile"].astype(np.float32)/8000.


def _smooth(a, sigma):
    """Gaussian mean excluding the target and four 4-pixel columns on each side."""
    radius = int(np.ceil(2.7*sigma))
    x = np.arange(-radius, radius+1)
    kernel = np.where(abs(x) > 4, np.exp(-.5*(x/sigma)**2), 0.)
    along = ndi.gaussian_filter1d(a, sigma, axis=0, mode="constant", truncate=2.7)
    return ndi.correlate1d(along, kernel/kernel.sum(), axis=1, mode="constant")


@dataclass(frozen=True)
class WideField:
    rate: np.ndarray       # summed broad response in DN/s
    intensity: np.ndarray  # brightest contributing star in Jy, tapered near the limits
    distance: np.ndarray   # transverse distance from nearest bright spectrum
    interior: np.ndarray | None = None  # taper for regularizing the inner wings

    def extend(self, model):
        """Fill missing diffuse light without adding the same bow twice."""
        center = ramp(self.distance, 155., 32.)
        missing = np.maximum(0., self.rate*(1.-.24*center)-model)
        # Keep steep gradients near the axis. Away from the axis add
        # only smooth structure so as to preserve the sharp optical fronts.
        smooth = ndi.gaussian_filter(missing, 6.)
        return model + (smooth+(missing-smooth)*center)*ramp(self.intensity, MIN_JY, .86)

    def sky(self, image, model, noise):
        """Estimate one sky level from faint regions, rejecting the positive tail."""
        clean = (model < .12*noise) & (self.rate < .12*noise) & np.isfinite(image)
        if clean.sum() < 5000:
            clean = np.isfinite(image)
        values = (image-model)[clean]
        return np.percentile(values, 22)+.78*noise if values.size else 0.

    def support(self, noise):
        return ramp(self.intensity, MIN_JY, 1.3)*ramp(self.rate/noise, .05, 1.2)

    def correction(self, image, model, noise, sky):
        """Fit smooth residuals on the 4-pixel grid after front refinement."""
        valid = np.isfinite(image) & (self.distance > 18.)
        error = np.where(valid, image-sky-model, 0.)
        # Iteratively downweight spectra and outliers. Do not copy
        # individual columns, bad pixels or the bright star's spectrum.
        estimate = np.zeros_like(model)
        for sigma, fraction in ((8., .06), (5.2, .06), (3.8, .025)):
            scale = 1.9*noise+fraction*np.maximum(model+estimate, 0.)
            weight = valid/(1.+((error-estimate)/scale)**2)
            estimate = _smooth(weight*error, sigma)/_smooth(weight, sigma).clip(.05)
        # Bound both signs of the correction, fading to zero where
        # the catalogue predicts little or no diffuse light.
        limit = np.maximum(1.3*model, .048*self.intensity)
        return ndi.gaussian_filter(np.clip(estimate, -model, limit)*self.support(noise), 1.)


def project(stars, frames, shape, block):
    """Project the folded profile into each star's local GDPS coordinates."""
    stars["used_wide"] = np.zeros(len(stars), dtype=bool)
    field = None
    for i, row in enumerate(stars):
        frame = frames.get(row["star"])
        flux = float(row["sed_jy"][4])
        if frame is None or not np.isfinite(flux) or flux <= MIN_JY:
            continue
        if field is None:
            y, x = ((np.arange(n, dtype=np.float32)+.5)*block-.5 for n in shape)
            interior = np.zeros(shape, np.float32) if "used_inner" in stars.colnames else None
            field = WideField(np.zeros(shape, np.float32), np.zeros(shape, np.float32),
                              np.full(shape, np.inf, np.float32), interior)
        u, v = frame.coordinates(x, y[:, None])
        u = abs(u)
        rate = ndi.map_coordinates(_profile(), [(v+3904.)/16., u/16.], order=1)
        # Smooth low-level continuation where the folded stack is sparse.
        envelope = ramp(u, 1910., 890.)*ramp(v, -3300., -1430.)*ramp(v, 4350., 2260.)
        rate = np.maximum(rate, .017*envelope)
        if not rate.any():
            continue
        stars["used_wide"][i] = True
        field.rate[:] += flux*rate
        reach = ramp(u, 1930., 1290.)*ramp(v, -3920., -2930.)*ramp(v, 5300., 4200.)
        np.maximum(field.intensity, flux*reach, out=field.intensity)
        np.minimum(field.distance, u, out=field.distance)
        if field.interior is not None and row["used_inner"]:
            weight = (ramp(u, 240., 170.)*ramp(v, 60., 340.)*ramp(v, 2550., 2070.)
                      * ramp(flux, .36, .74))
            np.maximum(field.interior, weight, out=field.interior)
    return field if stars["used_wide"].any() else None
