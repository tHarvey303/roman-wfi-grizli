"""Field-dependent G150 cross-order response integrated against stellar Fnu."""
from functools import cache
from importlib.resources import files

import numpy as np
from scipy import ndimage as ndi

REFERENCE = "g150_cross_response_v2.npz"


def ramp(x, start, end):
    a = np.clip((x-start)/(end-start), 0., 1.)
    return a*a*(3.-2.*a)


def features(x, y):
    """Field basis with X reflected for the other half of the spot."""
    return np.array([x, y, x*x, y*y, x*y], dtype=np.float32)


def modes(u, v):
    """Smooth distortion across the two overlapping cross-order families."""
    fade = ramp(v, 350., 850.)
    x = (u-350.)/450.
    a = (v-150.)/450.
    b = (v-1300.)/680.
    return np.array([(1.-fade)*s for s in (1., x, a, x*x, x*a)]
                    + [fade*s for s in (1., x, b, x*x, x*b, b*b)], np.float32)


@cache
def _response():
    with files(__package__).joinpath("references", REFERENCE).open("rb") as stream:
        with np.load(stream) as d:
            return (d["mean"].astype(np.float32)/12000., d["response"].astype(np.float32)/12000.,
                    d["corr"].astype(np.float32)/4000., d["warp"])


def _mapping(field, warp):
    # The reference maps canonical -> observed. Invert on a coarse grid in
    # the observed frame, interpolating displacements within each wing.
    u, v = np.meshgrid(np.arange(0., 1249., 32.), np.arange(-420., 2810., 32.))
    w = np.tensordot(field, warp, axes=1)
    delta = np.zeros((2, *u.shape), dtype=np.float32)
    for _ in range(5):
        a = np.clip(u-delta[0], 0., 940.)
        b = np.clip(v-delta[1], -260., 2580.)
        delta = np.tensordot(w, modes(a, b), axes=1)
    return delta


def predict(u, v, fx, fy, sed):
    """Broad light in DN/s in a stellar frame, independent of measured pixels.

    The response integrates two pairs of defocused spots across wavelength.
    It has been projected onto the linear interpolation basis of the six
    continuum samples. Response and gain maps use a 12-pixel grid. The
    sharp spatial profile uses a 4-pixel grid.
    """
    mean, response, corr, warp = _response()
    model = np.zeros(u.shape, dtype=np.float32)
    # J/H residual response to colour, limited to the training range.
    colour = np.clip(np.log(sed[2]/sed[4])-.2, -.34, .34)*3.
    rate = np.tensordot(np.asarray(sed, np.float32), response, axes=1)
    for sign in (-1, 1):
        keep = (sign*u > 18.) & (sign*u < 1100.) & (v > -360.) & (v < 2720.)
        if not keep.any():
            continue
        x, y = np.clip([sign*fx/.4, fy/.22], -1., 1.)
        field = features(x, y)
        gain = np.tensordot(np.array([1., *field, colour], np.float32), corr, axes=1)
        spatial = rate*np.clip(1.+gain, .5, 1.65)
        a, b = sign*u[keep], v[keep]
        offset = _mapping(field, warp)
        coarse = np.array([(b+420.)/32., a/32.])
        du, dv = [ndi.map_coordinates(d, coarse, order=1) for d in offset]
        coords = np.array([(b-dv+260.)/4., np.maximum(0., a-du)/4.])
        model[keep] = (ndi.map_coordinates(mean, coords, order=1)
                       * ndi.map_coordinates(spatial, coords/3., order=1, mode="nearest")
                       * ramp(a, 18., 68.))
    return model


def adjust(image, model, u, v, part, noise):
    """Fit a small correction per component, using same-column differences.

    Fit translations, affine terms and a linear gain together. Differencing
    along Y removes local sky offsets and suppresses unrelated continua.
    Priors shrink weak fits towards the photometric prediction.
    """
    lo, hi = (680., 2130.) if part else (-220., 710.)
    sel = np.s_[1::3, 1::3]
    eligible = (np.isfinite(image[sel]) & (abs(u[sel]) > 86.) & (abs(u[sel]) < 890.)
                & (v[sel] > lo) & (v[sel] < hi))
    gap = 8  # 96 pixels
    iy, ix = np.nonzero(eligible[gap:] & eligible[:-gap])
    if len(iy) < 120:
        return None
    y0 = np.stack([iy, iy+gap])*3+1
    x0 = np.broadcast_to(ix*3+1, y0.shape)
    m = model[y0, x0]
    if np.sum(abs(m[0]-m[1]) > .28*noise) < 60:
        return None
    a = u[y0, x0]/600.
    b = (v[y0, x0]-part*1350.)/600.
    z = image[y0, x0]
    dy, dx = np.gradient(model, 4.)
    p = np.zeros(9)
    prior = 12./np.square([3., 3., 5., 4., 5., 4., .12, .10, .10])
    for _ in range(7):
        y = y0+(p[1]+p[4]*a+p[5]*b)/4.
        x = x0+(p[0]+p[2]*a+p[3]*b)/4.
        m, gx, gy = [ndi.map_coordinates(t, [y, x], order=1, mode="nearest")
                     for t in (model, dx, dy)]
        strength = 1.+p[6]+p[7]*a+p[8]*b
        gx *= strength
        gy *= strength
        residual = z-m*strength
        err = residual[0]-residual[1]
        grad = np.array([gx, gy, gx*a, gx*b, gy*a, gy*b, m, m*a, m*b])
        jac = grad[:, 0]-grad[:, 1]
        weighted = jac/((1.42*noise+.088*np.maximum(m[0], m[1]))**2+(.53*err)**2)
        step = np.linalg.solve(weighted@jac.T+np.diag(prior), weighted@err-prior*p)
        if not np.all(np.isfinite(step)):
            return None
        p += step
        p[:6] = np.clip(p[:6], -14., 14.)
        p[6] = np.clip(p[6], -.98, 1.1)
        p[7:] = np.clip(p[7:], -.25, .25)
        if np.max(abs(step[:6])) < .03:
            break
    return p


def apply_adjustment(model, u, v, corrections):
    """Interpolate fitted shifts and gains across the overlap of the two spots."""
    out = np.zeros_like(model)
    y, x = np.nonzero(model > 0)
    a, b = u[y, x]/600., v[y, x]/600.
    blend = ramp(v[y, x], 450., 870.)
    delta = np.zeros((3, len(x)))
    for k, p in enumerate(corrections):
        if p is None:
            continue
        c = b-2.25*k
        delta += (blend if k else 1.-blend)*np.array([
            p[0]+a*p[2]+c*p[3], p[1]+a*p[4]+c*p[5], p[6]+a*p[7]+c*p[8]])
    pos = [y+delta[1]/4., x+delta[0]/4.]
    out[y, x] = np.clip(1.+delta[2], .01, 2.4)*ndi.map_coordinates(model, pos, order=1, mode="nearest")
    return out


def refine(image, prior, noise):
    """Update high-S/N regions using residuals in disjoint tangent bands."""
    mask = (prior < .06*noise) & np.isfinite(image)
    if mask.sum() < 100:
        return prior
    sky = np.percentile(image[mask], 25)+.78*noise
    residual = image-prior-sky
    # Keep slowly varying background errors out of the stellar wings.
    # Normalize the convolution across invalid pixels and protected targets.
    valid = np.isfinite(residual)
    low = ndi.gaussian_filter(np.where(valid, np.clip(residual, -4*noise, 4*noise), 0.), 18.)
    low /= np.maximum(.05, ndi.gaussian_filter(valid.astype(np.float32), 18.))
    residual -= low
    fy, fx = np.gradient(ndi.gaussian_filter(prior, 1.4))
    slope = -ndi.gaussian_filter(fx*fy, 1.5)/(ndi.gaussian_filter(fy*fy, 1.5)+.001*noise**2)
    slope = np.clip(slope, -1.2, 1.2)
    iy, ix = np.nonzero(prior > 1.3*noise)
    correction = np.zeros_like(prior)
    dx = np.r_[-10:-3, 4:11][:, None]
    for start in range(0, len(ix), 40000):
        x, y = ix[start:start+40000], iy[start:start+40000]
        z = ndi.map_coordinates(residual, [y+dx*slope[y, x], x+dx], order=1, cval=np.nan)
        ok = np.isfinite(z).sum(axis=0) >= 7
        if ok.any():
            correction[y[ok], x[ok]] = np.nanmedian(z[:, ok], axis=0)
    limit = .55*prior
    correction = ndi.gaussian_filter(np.clip(correction, -limit, limit), .65)
    strength = ramp(prior, 2.*noise, 12.*noise)
    return np.maximum(prior+strength*correction, 0.)
