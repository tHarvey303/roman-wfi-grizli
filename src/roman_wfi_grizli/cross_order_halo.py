"""Diffuse stellar light extending beyond the G150 bows, aligned on order two."""
from dataclasses import dataclass
from functools import cache
from importlib.resources import files

import numpy as np
from scipy import ndimage as ndi

from .cross_order_response import ramp


REFERENCE = "g150_cross_halo_v1.npz"
STEP = 12.
START = -720.


@dataclass(frozen=True)
class HaloFrame:
    """Local order-two tangent with nominal 2700 pixels per 1.5 microns."""
    x2: float
    y2: float
    slope: float
    scale: float

    def coordinates(self, x, y):
        return np.broadcast_arrays(x-self.x2-self.slope*(y-self.y2), (y-self.y2)/self.scale)

    def region(self, shape, block):
        ny, nx = shape
        x, y = int(self.x2), int(self.y2)
        return (slice(max(0, (y-840)//block), min(ny, (y+1740)//block)),
                slice(max(0, (x-1050)//block), min(nx, (x+1050)//block)))


def frame(trace, shape):
    """Use only the in-domain portions of the GDPS second-order trace.

    The tangent also provides the origin for a partial halo when 1.5 µm
    itself is outside the distortion domain. These coordinates are for a
    broad template only, never for wavelength calibration.
    """
    t = (trace.wavelength-15000.)*.18
    keep = np.flatnonzero(np.isfinite(trace.x) & np.isfinite(trace.y))
    if len(keep) < 3:
        return None
    ids = keep[np.argsort(abs(t[keep]))[:5]]
    design = np.column_stack([np.ones(len(ids)), t[ids]])
    (x, y), (dx, dy) = np.linalg.lstsq(design, np.column_stack([trace.x[ids], trace.y[ids]]),
                                       rcond=None)[0]
    ny, nx = shape
    if not (.85 < dy < 1.15 and abs(dx) < .12 and -980 < x < nx+980 and -1680 < y < ny+800):
        return None
    return HaloFrame(x, y, dx/dy, dy)


@cache
def _profile():
    with files(__package__).joinpath("references", REFERENCE).open("rb") as stream:
        with np.load(stream) as data:
            return data["profile"].astype(np.float32)/20000.


def blend(v):
    """Replace the old high-Y taper with the halo, without double counting."""
    return ramp(v, -685., -515.)


def predict(u, v, flux):
    """Diffuse DN/s per pixel. The ordinary narrow spectrum is excluded."""
    sample = ndi.map_coordinates(_profile(), [(v-START)/STEP, abs(u)/STEP], order=1)
    return (flux*sample*blend(v)).astype(np.float32)


def adjust(image, model, u, v, noise):
    """Fit the broad halo using a smooth gain and a nuisance background.

    Each datum is a median over a 48-pixel square. Exclude the stellar
    axis, and shrink the fitted gain towards the catalogue value.
    """
    def cells(a):
        ny, nx = np.array(a.shape)//12
        return a[:12*ny, :12*nx].reshape(ny, 12, nx, 12).transpose(0, 2, 1, 3).reshape(ny*nx, -1)

    if min(image.shape) < 48 or model.max() < .7*noise:
        return None
    data = cells(np.where((abs(u) > 40.) & (v > -510.), image, np.nan))
    keep = np.isfinite(data).sum(axis=1) > 85
    if keep.sum() < 45:
        return None
    z = np.nanmedian(data[keep], axis=1)
    m, x, y = [np.mean(cells(a)[keep], axis=1) for a in (model, u, v)]
    if (m > .45*noise).sum() < 12 or (m < .2*noise).sum() < 12:
        return None
    x, y = x/500., y/750.
    design = np.array([m, m*abs(x), m*y, np.ones_like(x), x, y]).T
    prior = np.diag([1/.38**2, 1/.24**2, 1/.24**2, 0., 1/noise**2, 1/noise**2])
    params = np.zeros(6)
    params[3] = np.median(z-m)
    for _ in range(6):
        res = z-m-design@params
        weights = 1./((.55*noise+.12*m)**2+res**2)
        lhs = design.T*weights
        params = np.linalg.solve(lhs@design+prior, lhs@(z-m))
    return params[:3]
