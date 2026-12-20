"""Optional diffuse background after stellar cross-order subtraction.

This is a smooth estimate of the full additive sky in DN/s. It cannot
distinguish instrumental backgrounds from astrophysical diffuse emission.
Keep it separate from the cross orders and mask science targets generously.
"""
import numpy as np
from scipy import ndimage as ndi


_TILE = 64  # native pixels


def _surface(image):
    """Fit a coarse surface to 4 × 4 pixel medians with NaN gaps."""
    step = _TILE // 4
    ny, nx = image.shape
    padded = np.pad(image, ((0, -ny % step), (0, -nx % step)), constant_values=np.nan)
    shape = (padded.shape[0]//step, padded.shape[1]//step)
    cells = padded.reshape(shape[0], step, shape[1], step).transpose(0, 2, 1, 3)
    cells = cells.reshape(*shape, step*step)
    good = np.isfinite(cells).sum(axis=-1) >= step*step//4
    if not good.any():
        values = image[np.isfinite(image)]
        return np.full(shape, np.median(values) if values.size else 0.)

    lower, levels = np.nanpercentile(cells[good], [25., 50.], axis=-1)
    sky = np.median(levels)
    # Estimate scatter from the lower half of each tile. Large scatter
    # flags unresolved spectra, sharp fronts and residuals near saturation.
    width = levels-lower
    spread = max(float(np.median(width)), 1.e-6)
    weight = np.zeros(shape)
    weight[good] = 1./(1.+(width/(1.7*spread))**4)
    signal = np.zeros(shape)
    signal[good] = levels-sky

    # Start with a broad Gaussian, then downweight large residuals and
    # refine on a ~128 pixel scale. Poorly constrained tiles retain the
    # preceding, broader estimate. Never fill gaps with zero-valued data.
    scale = max(1.3*spread, .45*np.median(abs(levels-sky)))
    surface = np.zeros(shape)
    for radius, limit in ((4., 2.5*scale), (2., scale), (2., scale), (2., scale)):
        w = weight/(1.+((signal-surface)/limit)**2)
        norm = ndi.gaussian_filter(w, radius)
        numerator = ndi.gaussian_filter(w*signal, radius)
        surface += (numerator-norm*surface)/norm.clip(.05)
    return sky+surface


def estimate(cleaned, valid):
    """Return a separate float32 sky surface on the native detector grid.

    Pass a 2D G150 rate image after cross-order subtraction and a boolean
    mask that is True only for usable pixels. Masked pixels have no effect
    on the fit. They still receive predictions. With no valid measurements
    return zero. The result includes the mean sky. Subtract it at most once.
    """
    from .cross_orders import _blocks

    data = np.asarray(cleaned)
    if data.ndim != 2 or data.shape != np.shape(valid):
        raise ValueError("The cleaned image and valid mask must be matching 2D arrays.")
    ok = np.asarray(valid, dtype=bool) & np.isfinite(data)
    if not ok.any():
        return np.zeros(data.shape, dtype=np.float32)
    if min(data.shape) < _TILE:
        return np.full(data.shape, np.median(data[ok]), dtype=np.float32)

    blocks = _blocks(data, ok)
    if not np.isfinite(blocks).any():
        # A sparse mask may leave no cell with eight usable pixels.
        return np.full(data.shape, np.median(data[ok]), dtype=np.float32)
    surface = _surface(blocks)
    out = np.empty(data.shape, dtype=np.float32)
    y, x = ((np.arange(n, dtype=np.float32)+.5)/_TILE-.5 for n in data.shape)
    for start in range(0, data.shape[0], 256):
        rows = slice(start, start+256)
        coords = np.broadcast_arrays(y[rows, None], x)
        ndi.map_coordinates(surface, coords, output=out[rows], order=1, mode="nearest")
    return out
