"""Protect science spectra from the G150 cross-order fit."""
from math import ceil, floor
from numbers import Real

import numpy as np


def _stroke(mask, trace, radius):
    """Mark pixel centres within radius of each finite trace segment."""
    ny, nx = mask.shape
    valid = np.isfinite(trace.x) & np.isfinite(trace.y)
    hit = False
    for i in np.flatnonzero(valid):
        # Never connect points across a gap in the distortion domain.
        j = i+1 if i+1 < len(valid) and valid[i+1] else i
        x0, y0 = trace.x[i], trace.y[i]
        x1, y1 = trace.x[j], trace.y[j]
        left, right = max(0, ceil(min(x0, x1)-radius)), min(nx, floor(max(x0, x1)+radius)+1)
        bottom, top = max(0, ceil(min(y0, y1)-radius)), min(ny, floor(max(y0, y1)+radius)+1)
        if left >= right or bottom >= top:
            continue
        if radius >= np.hypot(max(x0, nx-1-x0), max(y0, ny-1-y0)):
            mask.fill(True)
            return True
        x = np.arange(left, right)-x0
        y = np.arange(bottom, top)[:, None]-y0
        dx, dy = x1-x0, y1-y0
        length2 = dx*dx + dy*dy
        # Clamping the nearest point to the segment gives circular endcaps.
        t = np.clip((x*dx+y*dy)/length2, 0., 1.) if length2 else 0.
        inside = np.hypot(x-t*dx, y-t*dy) <= radius
        if inside.any():
            mask[bottom:top, left:right] |= inside
            hit = True
    return hit


def target_mask(exp, targets, radius=8.):
    """Return a native boolean exclusion mask for G150 first-order traces.

    Supply (RA, Dec) pairs in ICRS degrees at the exposure epoch. True pixels
    are within `radius` detector pixels of a full in-flight GDPS +1 trace,
    including both ends. No proper motion or stellar registration is applied.
    Off-detector sources are supported within the GDPS distortion domains.
    An empty list masks nothing. A target with no covered pixels raises
    ValueError, even if other targets intersect this detector.
    """
    from .cross_orders import _reference

    if exp.element != "G150":
        raise ValueError("Target protection requires a G150 grism exposure.")
    if (not isinstance(radius, Real) or isinstance(radius, bool)
            or not np.isfinite(float(radius)) or radius <= 0.):
        raise ValueError("Protection radius must be a positive finite number of pixels.")
    radius = float(radius)
    try:
        sky = np.asarray(targets, dtype=float)
    except (ValueError, TypeError) as exc:
        raise ValueError("Supply targets as (RA, Dec) pairs in degrees.") from exc
    if sky.shape != (0,) and (sky.ndim != 2 or sky.shape[1] != 2):
        raise ValueError("Supply targets as (RA, Dec) pairs in degrees.")

    mask = np.zeros(exp.science.shape, dtype=bool)
    for ra, dec in sky:
        if not (0. <= ra < 360. and -90. <= dec <= 90.):
            raise ValueError(f"Invalid target ({ra}, {dec}). Require 0 <= RA < 360 and -90 <= Dec <= 90.")
        ref = _reference(exp, ra, dec)
        if ref is not None:
            model, detector, xy, _ = ref
            # About four pixels per segment over the smooth G150 trace.
            wave = np.linspace(model.wavelength_min, model.wavelength_max, 257)
            trace = model.trace(detector, *xy, order=1, wavelength=wave, output_detector=exp.detector)
            if _stroke(mask, trace, radius):
                continue
        raise ValueError(f"Target ({ra}, {dec}) has no G150 +1 footprint on {exp.detector} "
                         f"in {exp.path.name} at radius {radius:g} pixels.")
    return mask
