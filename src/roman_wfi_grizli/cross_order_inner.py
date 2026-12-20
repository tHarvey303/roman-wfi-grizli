"""Empirical inner G150 wings and small, coherent departures from the prediction."""
from functools import cache
from importlib.resources import files

import numpy as np
from scipy import fft, ndimage as ndi

from .cross_order_response import ramp


REFERENCE = "g150_cross_inner_v1.npz"


@cache
def _profile():
    with files(__package__).joinpath("references", REFERENCE).open("rb") as stream:
        with np.load(stream) as data:
            return data["profile"].astype(np.float32)/2048.


def blend(piece, u, v, fx, fy, sed):
    """Replace the inner part of one star before adding overlapping sources.

    Signed u retains the different patterns on the two sides. The template
    interpolates the diffuse profile across the ordinary stellar spectrum.
    """
    if sed[4] <= .36:
        return False
    weight = (ramp(abs(u), 190., 64.)*ramp(v, -85., 80.)*ramp(v, 2550., 2070.)
              * ramp(sed[4], .36, .74))
    keep = weight > 0.
    if not keep.any():
        return False
    x, y = np.clip([fx/.4, fy/.22], -1., 1.)
    colour = np.clip((np.log(sed[2]/sed[4])-.14)*2.8, -1., 1.)
    features = np.array([1., x, y, x*x, y*y, x*y, colour], np.float32)
    profile = np.tensordot(features, _profile(), axes=1)
    rate = .06*sed[4]*np.sinh(profile.clip(0., 6.))
    values = ndi.map_coordinates(rate, [(v[keep]+128.)/4., (u[keep]+224.)/4.], order=1)
    piece[keep] += weight[keep]*(values-piece[keep])
    return True


def register(data, valid, prior, noise, support, distance):
    """Fit bounded Y displacements on progressively finer spatial scales.

    Use same-column differences and identical masks for the residual and
    its derivative. Smooth the normal equations over many spectra so an
    individual column cannot set the displacement.
    """
    ok = valid & (distance > 40.) & (data < 3.*prior+16.*noise)
    mask = support*ramp(distance, 48., 130.)*ramp(prior/noise, .5, 2.5)
    y, x = np.indices(prior.shape, dtype=np.float32)
    shift = np.zeros_like(prior)
    for sigma, radius, limit in ((3.5, 23, 7.), (1.7, 17, 4.), (.85, 12, 2.)):
        current = ndi.map_coordinates(prior, [y+shift, x], order=1, mode="nearest")

        def smooth(z):
            return ndi.uniform_filter(ndi.uniform_filter(z, 2*radius+1), 2*radius+1)

        def along(z):
            return ndi.uniform_filter1d(z, 25, axis=0)

        coverage = ndi.gaussian_filter(ok.astype(np.float32), sigma, truncate=2.5)

        def highpass(z):
            a = ndi.gaussian_filter(np.where(ok, z, 0.), sigma, truncate=2.5)
            return a/coverage.clip(.1)-along(a)/along(coverage).clip(.1)

        jac = highpass(np.gradient(current, axis=0))
        diff = highpass(data-current)
        wt = coverage/((2*noise/sigma+.11*current)**2+.25*diff**2)
        step = smooth(jac*diff*wt)/(smooth(jac*jac*wt)+.13/limit**2)
        shift += np.clip(step, -limit, limit)*.93
    warped = ndi.map_coordinates(prior, [y+shift, x], order=1, mode="nearest")
    return (warped-prior)*mask


def continuum(residual, noise):
    """Remove slowly varying spectral light from the front measurements."""
    ok = np.isfinite(residual)
    d = np.clip(np.where(ok, residual, 0.), -45.*noise, 45.*noise)
    level = ndi.uniform_filter1d(d, 53, axis=0, mode="constant")
    w = ndi.uniform_filter1d(ok.astype(np.float32), 53, axis=0, mode="constant")

    def across(z):
        return ndi.uniform_filter1d(z, 31, axis=1, mode="constant")

    return .98*(level/w.clip(.08)-across(level)/across(w).clip(.08))


def oblique(residual, valid, model, noise, support, distance):
    """Select coherent sloping residuals on the 2-pixel grid.

    Restrict the spatial frequencies to oblique modes and shrink weak
    modes to zero. This is a fit to data, so protect science apertures
    even when the expected source flux is small.
    """
    mask = support*ramp(distance, 18., 43.)*ramp(model/noise, .75, 4.)
    y, x = np.nonzero(mask > 0.)
    out = np.zeros_like(model)
    if not len(y):
        return out
    region = np.s_[max(0, y.min()-32):y.max()+33, max(0, x.min()-32):x.max()+33]
    data, rate, weight = residual[region], model[region], mask[region]
    ok = valid[region] & (distance[region] > 18.) & (abs(data) < 1.25*rate+9*noise)
    good = ok & (weight > .1)
    if not good.any():
        return out
    ny, nx = data.shape
    # Zero pad to decouple opposite edges. Exclude nearly vertical and
    # horizontal lines, very fine structure and broad sky variations.
    n, k = (fft.next_fast_len(size+80, real=True) for size in (ny, nx))
    fx = fft.rfftfreq(k).astype(np.float32)[None, :]
    fy = abs(fft.fftfreq(n).astype(np.float32)[:, None])
    period = 1./np.maximum(1.e-5, np.hypot(fx, fy))
    slope = fy/(fx+.0001)
    window = (ramp(period, 4., 7.)*ramp(period, 120., 55.)
              * ramp(slope, .055, .16)*ramp(slope, 6., 2.2))
    scale = 1.6*noise+.06*ndi.gaussian_filter(rate, 4)
    threshold = 2.5**2*good.sum()
    estimate = np.zeros_like(data)
    for _ in range(2):
        remaining = data-estimate*scale
        count = ndi.uniform_filter1d(ok.astype(np.float32), 77, axis=0, mode="constant")
        level = ndi.uniform_filter1d(np.where(ok, remaining, 0.), 77, axis=0, mode="constant")
        contrast = (remaining-level/count.clip(.15))/scale
        modes = fft.rfft2(np.where(good, np.clip(contrast, -8., 8.), 0.), s=(n, k))
        power = ndi.uniform_filter(abs(modes)**2, 5)
        gain = np.maximum(0., 1.-threshold/power.clip(.01))
        estimate += .94*fft.irfft2(modes*window*gain, s=(n, k))[:ny, :nx]
    out[region] = np.clip(estimate*scale, -rate, rate)*weight
    return out


def regularize(model, interior):
    """Reduce line-scale variations in bright inner wings on a 2-pixel grid.

    Only smooth the model. Exclude the leading front and preserve sharp
    edges in Y. Small ripples here can dominate a faint line extraction
    even when the average surface brightness is predicted accurately.
    """
    out = np.zeros_like(model)
    y, x = np.nonzero(interior > 0.)
    if not len(y):
        return out
    region = np.s_[max(0, y.min()-48):y.max()+49, max(0, x.min()-12):x.max()+13]
    rate = model[region]
    broad = ndi.gaussian_filter(rate, (5., 2.))
    slope = abs(ndi.uniform_filter1d(np.gradient(broad, axis=0), 16, axis=0))/(.06+broad)
    weight = interior[region]*ramp(rate, .13, .55)*ramp(slope, .048, .018)
    out[region] = weight*(ndi.gaussian_filter(rate, (10., 2.))-rate)
    return out
