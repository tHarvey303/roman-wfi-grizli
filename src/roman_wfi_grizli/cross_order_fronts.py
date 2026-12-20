"""Refine the sharp fronts of a G150 cross-order prediction in a single L2."""
import numpy as np
from scipy import ndimage as ndi

from . import cross_order_inner as inner
from .cross_order_response import ramp


def _pairs(a):
    """Average 2 × 2 pixels with centres at (0.5, 0.5), (2.5, 0.5), ..."""
    ny, nx = np.array(a.shape)//2
    b = a[:2*ny, :2*nx]
    return (b[::2, ::2]+b[1::2, ::2]+b[::2, 1::2]+b[1::2, 1::2])*.25


def _background(image, model, valid, noise):
    """Estimate a nuisance background and reject long, bright vertical traces."""
    count = _pairs(valid.astype(np.float32))
    data = _pairs(np.where(valid, image-model, 0.))/np.maximum(.25, count)
    ok = count >= .75
    # Use robust coarse cells for the background. A single global sky would
    # make a discontinuity at the edge of a wing on a bright pedestal.
    ny, nx = data.shape
    step = 32
    pad = ((0, -ny % step), (0, -nx % step))
    cells = np.pad(np.where(ok, data, np.nan), pad, constant_values=np.nan)
    cells = cells.reshape(cells.shape[0]//step, step, -1, step).transpose(0, 2, 1, 3)
    cells = cells.reshape(*cells.shape[:2], -1)
    keep = np.isfinite(cells).sum(axis=2) >= step*step//4
    if not keep.any():
        return np.full_like(data, np.nan)
    bg = np.zeros(keep.shape, np.float32)
    bg[keep] = np.nanmedian(cells[keep], axis=1)
    norm = ndi.gaussian_filter(keep.astype(np.float32), 1.25)
    sky = np.median(bg[keep])
    bg = sky + ndi.gaussian_filter(np.where(keep, bg-sky, 0.), 1.25)/norm.clip(.05)
    y, x = (np.arange(n, dtype=np.float32) for n in data.shape)
    coords = np.broadcast_arrays((y[:, None]+.5)/step-.5, (x+.5)/step-.5)
    residual = data-ndi.map_coordinates(bg, coords, order=1, mode="nearest")
    # Estimate the slowly varying continuum in each column, comparing with
    # the neighbours to avoid interpreting a whole bright wing as a spectrum.
    level = ndi.uniform_filter1d(np.where(ok, np.clip(residual, -8*noise, 8*noise), 0.), 111, axis=0)
    weight = ndi.uniform_filter1d(ok.astype(np.float32), 111, axis=0)
    local = ndi.uniform_filter1d(level, 35, axis=1)
    local /= ndi.uniform_filter1d(weight, 35, axis=1).clip(.05)
    excess = level/weight.clip(.05)-local
    damping = 1./(1.+(np.maximum(0., excess)/(1.65*noise+.15*_pairs(model)))**4)
    return np.where(ok, (residual-.35*excess)*damping, np.nan)


def _directions(prior, noise):
    """Estimate front tangents from the predicted profile and residual structure."""
    gy, gx = np.gradient(ndi.gaussian_filter(prior, 1.2))
    peak = ndi.maximum_filter(abs(gy), size=(23, 5))
    # Keep the direction independent of narrow sources in the image.
    yy = ndi.gaussian_filter(gy*gy, 3.5)
    xy = ndi.gaussian_filter(gy*gx, 3.5)
    slope = np.clip(-xy/(yy+(.025*noise)**2), -1.6, 1.6)
    strength = ramp(peak/noise, .08, .28)*ramp(prior/noise, .09, 1.15)
    return slope, strength, yy


def _steer(prior, residual, noise, strength, slope, yy):
    """Estimate orientation on the two sides of each front independently."""
    bound = prior+3*noise
    r = np.nan_to_num(np.clip(residual, -bound, bound))
    r -= ndi.gaussian_filter1d(r, 7., axis=0)
    dy, dx = np.gradient(ndi.gaussian_filter(r, (.9, .8), truncate=2.))
    scale = np.minimum(1., (prior*.4+3.*noise)/(np.hypot(dy, dx)+1.e-7))**2
    a = ndi.gaussian_filter(dy**2*scale, (4., 1.), truncate=2.)
    b = ndi.gaussian_filter(dy*dx*scale, (4., 1.), truncate=2.)
    y, x = np.nonzero(strength > 0.)
    ori = slope[y, x]
    num = np.zeros_like(ori)
    den = np.zeros_like(ori)
    for shift in (-12, 12):
        coords = [y+shift*ori, x+shift]
        num -= ndi.map_coordinates(b, coords, order=1)
        den += ndi.map_coordinates(a, coords, order=1)
    change = (num-den*ori)/(den+.09*yy[y, x]+(.24*noise)**2)
    amount = ramp(np.sqrt(yy[y, x])/noise, .25, 1.15)
    slope[y, x] += np.clip(change, -.46, .46)*amount
    return slope


def _interpolate(residual, slope, use, prior, noise, offsets, *, absolute=False):
    """Estimate the front from disjoint columns along its tangent.

    Only interpolate along Y so that masked columns cannot enter through
    a zero-weight X neighbour. Return zero correction without enough data.
    """
    iy, ix = np.nonzero(use)
    result = np.zeros_like(prior)
    offsets = np.r_[-offsets[::-1], offsets][:, None]
    for first in range(0, len(ix), 32000):
        x, y = ix[first:first+32000], iy[first:first+32000]
        t = y+offsets*slope[y, x]
        j = np.floor(t).astype(int)
        f = t-j
        i = x+offsets
        ok = (i >= 0) & (i < residual.shape[1]) & (j >= 0) & (j+1 < residual.shape[0])
        j = j.clip(0, residual.shape[0]-2)
        i = i.clip(0, residual.shape[1]-1)
        values = np.where(ok, residual[j, i]*(1.-f)+residual[j+1, i]*f, np.nan)
        keep = np.isfinite(values).sum(axis=0) >= 4
        if not keep.any():
            continue
        z = values[:, keep]
        center = np.nanmedian(z, axis=0)
        if absolute:
            scale = 2.8*noise+.05*abs(center)
        else:
            scale = 2.2*noise+.05*prior[y[keep], x[keep]]
        weight = 1./(1.+((z-center)/scale)**2)
        update = np.nansum(z*weight, axis=0)/np.nansum(weight, axis=0).clip(.05)
        if absolute:
            update -= prior[y[keep], x[keep]]
        result[y[keep], x[keep]] = update
    return result


def _neighbors(residual, slope, strength, prior, noise, *, close=False):
    """Use 16–24 pixels on either side, or 12–18 on steep bright fronts."""
    offsets = np.arange(6, 10) if close else np.arange(8, 13)
    result = _interpolate(residual, slope, strength > 0., prior, noise, offsets)
    sigma = (.5, .4) if close else (.7, .55)
    delta = 1.04*ndi.gaussian_filter(result, sigma)*strength
    return np.clip(delta, -prior, prior)


def _bright_update(science, valid, sky, prior, residual, slope, strength, noise, support, center, excess):
    """Near a bright axis the relative error of the initial model can be large."""
    delta = _neighbors(residual, slope, strength*support, prior, noise, close=True)
    if not center.any():
        return delta
    # In this region also estimate absolute light across the gap. Limit
    # the influence of saturated traces and keep part of the prior fit.
    rate = _pairs(np.where(valid, science-sky, 0.))/_pairs(valid.astype(np.float32)).clip(.25)
    keep = np.isfinite(residual) & (rate < 3.5*prior+10*noise) & (rate > -.15*prior-5*noise)
    values = np.where(keep, rate-excess, np.nan)
    direct = _interpolate(values, slope, center > 0., prior, noise, np.arange(7, 10), absolute=True)
    return delta + .75*center*(ndi.gaussian_filter(direct, (.65, .5))-delta)


def _geometry(wide, shape, noise):
    # Match partial edge cells on cutouts whose dimensions are not multiples of 4.
    y, x = (np.minimum(np.arange(n)//2, m-1) for n, m in zip(shape, wide.rate.shape))
    return wide.support(noise)[np.ix_(y, x)], wide.distance[np.ix_(y, x)]


def _update(model, delta):
    """Interpolate a signed 2-pixel correction and bound its fractional change."""
    out = model.copy()
    yy, xx = ((np.arange(n, dtype=np.float32)+.5)/2.-.5 for n in model.shape)
    for start in range(0, model.shape[0], 256):
        region = np.s_[start:start+256]
        coords = np.broadcast_arrays(yy[region, None], xx)
        update = ndi.map_coordinates(delta, coords, order=1, mode="nearest")
        out[region] += np.clip(update, -model[region], model[region])
    return out


def residual_rays(science, valid, model, noise, wide, sky):
    """Correct coherent oblique features left after the broad wing fit."""
    count = _pairs(valid.astype(np.float32))
    data = _pairs(np.where(valid, science-sky-model, 0.))/count.clip(.25)
    delta = inner.oblique(data, count >= .75, _pairs(model), noise, *_geometry(wide, data.shape, noise))
    result = _update(model, delta)
    if wide.interior is not None and wide.interior.any():
        y, x = ((np.arange(n, dtype=np.float32)+.5)/2.-.5 for n in data.shape)
        coords = np.broadcast_arrays(y[:, None], x)
        weight = ndi.map_coordinates(wide.interior, coords, order=1, mode="nearest")
        result = _update(result, inner.regularize(_pairs(result), weight))
    return result


def refine(science, valid, model, noise, *, wide=None, sky=None, shape_fit=False):
    """Correct locally shifted narrow fronts while keeping the result nonnegative."""
    if min(model.shape) < 32 or model.max() < noise:
        return model
    prior = _pairs(model)
    if wide is not None:
        support, distance = _geometry(wide, prior.shape, noise)
        if shape_fit and support.any():
            count = _pairs(valid.astype(np.float32))
            data = _pairs(np.where(valid, science-sky, 0.))/count.clip(.25)
            delta = inner.register(data, count >= .75, prior, noise, support, distance)
            model = _update(model, delta)
            prior = _pairs(model)
            del count, data, delta
    residual = _background(science, model, valid, noise)
    if not np.isfinite(residual).any():
        return model
    slope, strength, yy = _directions(prior, noise)
    if wide is not None:
        center = ramp(distance, 210., 65.)*ramp(prior/noise, 5., 14.)*support
        strength = np.maximum(strength, center)
        excess = inner.continuum(residual, noise)*support if shape_fit else 0.
        residual -= excess
    slope = _steer(prior, residual, noise, strength, slope, yy)
    if wide is None:
        delta = _neighbors(residual, slope, strength, prior, noise)
    else:
        delta = _neighbors(residual, slope, strength*(1.-support), prior, noise)
        delta += _bright_update(science, valid, sky, prior, residual, slope, strength,
                                noise, support, center, excess)
    return _update(model, delta)
