"""Experimental P127 +1 translations for sources and traces on the same SCA."""

from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import yaml

from roman_wfi_grizli.roman_trace import _bundled_model, _detector_number


MODEL = _bundled_model("P127", "ctx0001")
PROPOSAL = Path(__file__).with_suffix(".yaml")
CONVENTION = dict(coordinates="undispersed_sca", origin=1, crpix=[2044.5, 2044.5],
                  naxis=[4088, 4088], basis=["1", "u", "v", "u^2", "u*v", "v^2"],
                  apply="add_once_per_source_to_all_trace_samples", units="pixel")


def basis(x, y):
    """Evaluate the polynomial basis on zero-based undispersed detector coordinates."""
    u, v = (np.asarray(x) - 2043.5) / 2044., (np.asarray(y) - 2043.5) / 2044.
    return np.stack((np.ones_like(u), u, v, u*u, u*v, v*v), axis=-1)


def load_coefficients(path):
    """Read the P127 overlay, checking geometry, basis order and model identity."""
    doc = yaml.safe_load(Path(path).read_bytes())["roman"]
    meta = doc["meta"]
    optical = doc["optical_model"]
    if (meta["optical_element"] != "prism" or meta["optmodel_sha256"] != MODEL.sha256
            or optical["trace_correction_convention"] != CONVENTION):
        raise ValueError("Incompatible P127 correction, normalization or base OPTMODEL.")
    orders = optical["trace_corrections"]
    if set(orders) != {"1"} or set(orders["1"]) != set(range(1, 19)):
        raise ValueError("Expected order +1 coefficients for all 18 SCAs.")
    coeff = np.array([[orders["1"][i][axis] for axis in ("dx_pix", "dy_pix")]
                      for i in range(1, 19)], dtype=float).transpose(0, 2, 1)
    if coeff.shape != (18, 6, 2) or not np.isfinite(coeff).all():
        raise ValueError("Expected six finite coefficients per SCA and axis.")
    return coeff


@cache
def _proposal():
    return load_coefficients(PROPOSAL)


def offsets(detector, x, y):
    """Return dx, dy in pixels, excluding the exposure pointing shift."""
    sca = _detector_number(detector)
    if not 1 <= sca <= 18:
        raise ValueError("Expected SCA 1 through 18.")
    xy = np.asarray([x, y], dtype=float)
    if not np.isfinite(xy).all() or np.any((xy < -.5) | (xy >= 4087.5)):
        raise ValueError("Supply on-detector, zero-based source positions.")
    return np.moveaxis(basis(*xy) @ _proposal()[sca-1], -1, 0)


def trace(detector, x, y, *, wavelength=None, pointing=(0., 0.)):
    """Translate the raw P127 +1 trace once. Pointing is an extra (X, Y) in pixels."""
    dx, dy = offsets(detector, x, y)
    shift = np.asarray(pointing, dtype=float)
    if shift.shape != (2,) or not np.isfinite(shift).all():
        raise ValueError("Expected one finite X, Y translation per exposure.")
    raw = MODEL.trace(detector, x, y, order=1, wavelength=wavelength)
    return replace(raw, x=raw.x + (dx + shift[0])[..., None], y=raw.y + (dy + shift[1])[..., None])
