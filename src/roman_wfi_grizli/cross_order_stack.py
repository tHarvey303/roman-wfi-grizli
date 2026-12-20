"""Experimental residual fit for one dominant G150 star with measured inner wings."""
from functools import cache
from importlib.resources import files

import numpy as np
from scipy import ndimage as ndi

from .cross_order_background import estimate

REFERENCE = "g150_cross_residual_v1.npz"
U, V = np.meshgrid(np.arange(-408., 409., 4., dtype=np.float32),
                   np.arange(-260., 2501., 4., dtype=np.float32))


@cache
def profile():
    with files(__package__).joinpath("references", REFERENCE).open("rb") as stream:
        with np.load(stream) as data:
            return data["profile"]


def align(image, frame):
    h = (frame.x1-frame.x0)/1350.
    k = (frame.y1-frame.y0)/1350.
    along = V+.65*h*U
    x = frame.x0+U*(1.+.55*(k-1.))+h*along
    y = frame.y0+k*along
    return ndi.map_coordinates(image, [(y-1.5)/4., (x-1.5)/4.], order=1, cval=np.nan)


def adjust(template, model, obs):
    """Local robust fit of template amplitude and two displacement derivatives."""
    scale = (.04+model)**.65
    fixed = np.clip(scale*template, -.5*model, .5*model)
    dy, dx = np.gradient(template)
    jac = np.array([template, 2.*dx, 2.*dy])*scale
    ok = np.isfinite(obs) & (abs(U) > 28.) & (V > -100.) & (V < 2210.)

    def smooth(a):
        return ndi.uniform_filter(ndi.uniform_filter(a, (35, 15)), (35, 15))

    fitted = np.zeros_like(model)
    j = np.nan_to_num(jac)
    data = np.nan_to_num(obs)
    for _ in range(3):
        wt = np.where(ok, 1./((.03+.09*model)**2+(.47*(obs-fitted))**2), 0.)
        lhs = np.stack([np.stack([smooth(wt*a*b) for b in j], axis=-1) for a in j], axis=-1)
        rhs = np.stack([smooth(wt*a*data) for a in j], axis=-1)
        coeff = np.linalg.solve(lhs+np.diag([.016, .025, .025]), rhs[..., None])[..., 0]
        coeff[..., 0] = coeff[..., 0].clip(0., 1.4)
        coeff[..., 1:] = coeff[..., 1:].clip(-1.3, 1.3)
        fitted = np.clip((j*np.moveaxis(coeff, -1, 0)).sum(axis=0), -.5*model, .5*model)
    return fixed, fitted


def update(result, target, template):
    """Native signed correction anchored to one selected bright source."""
    from . import cross_orders as co

    matches = result.stars["star"] == str(target)
    if ("used_inner" not in result.stars.colnames or matches.sum() != 1
            or not result.stars["used_inner"][matches][0]):
        raise ValueError(f"Residual star {target} must identify one bright star with visible inner wings.")
    s = result.stars[matches][0]
    frame = co._Frame(*(s[k] for k in ("x0", "y0", "x1", "y1")))
    flux = s["sed_jy"][4]
    sky = result.sky if result.sky is not None else estimate(result.cleaned, result.valid)
    m = co._blocks(result.model, np.ones_like(result.valid))
    obs = co._blocks(result.cleaned-sky, result.valid)
    _, offsets = adjust(template, align(m, frame)/flux, align(obs, frame)/flux)
    values = np.nan_to_num(offsets)*flux
    change = np.zeros_like(result.model)
    x = np.arange(max(0, int(frame.x0)-660), min(result.model.shape[1], int(frame.x0)+661))
    for start in range(0, result.model.shape[0], 256):
        y = np.arange(start, min(start+256, result.model.shape[0]))
        u, v = frame.coordinates(x, y[:, None])
        delta = ndi.map_coordinates(values, [(v+260.)/4., (u+408.)/4.], order=1)
        change[np.ix_(y, x)] = delta
    return np.clip(change, -.5*result.model, .5*result.model)
