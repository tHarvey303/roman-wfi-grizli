"""Identify traces sharing native WFI detector rows with a first-order target."""

from pathlib import Path

import numpy as np
from astropy import units as u
from astropy.table import Table

from .extraction import _sample_trace
from .products import open_exposure
from .roman_trace import Trace, _model_xy, _select_model, _target_trace


def _read_catalogue(catalogue):
    """Normalise an input table without mutating its columns or losing row indices."""
    if isinstance(catalogue, (str, Path)):
        path = Path(catalogue)
        if path.suffix.lower() == ".csv":
            # Keep identifiers such as 0012 distinct from 12.
            catalogue = Table.read(path, format="ascii.csv", converters={"*": str})
        else:
            catalogue = Table.read(path)
    elif hasattr(catalogue, "to_records"):
        catalogue = catalogue.to_records(index=False)
    table = Table(catalogue, copy=False)
    names = {name.lower(): name for name in table.colnames}
    result = Table()
    for key in ("ra", "dec"):
        if key not in names:
            raise ValueError("Catalogue needs ra and dec columns in ICRS degrees.")
        column = table[names[key]]
        if np.any(np.ma.getmaskarray(column)):
            raise ValueError(f"Missing catalogue {key}.")
        result[key] = column.quantity.to_value(u.deg) if getattr(column, "unit", None) else np.asarray(column, float)
    if not np.all((result["ra"] >= 0) & (result["ra"] < 360) & (abs(result["dec"]) <= 90)):
        raise ValueError("Catalogue positions must have 0 <= RA < 360 and -90 <= Dec <= 90.")
    key = next((names[k] for k in ("id", "name", "source_id", "number") if k in names), None)
    result["id"] = np.asarray(table[key] if key else np.arange(len(table)), dtype=str)
    for key in ("sigma", "fwhm", "beta"):
        if key in names:
            result[key] = table[names[key]]
    return result


def _native_rows(trace, shape):
    """Match the native extraction bins, including the reversed P127 row order."""
    axis, rows, x, _, lo, hi, _ = _sample_trace(trace, shape, 1.)
    if axis != "y":
        raise ValueError("WFI overlap prediction requires dispersion along detector Y.")
    on_chip = (x >= -.5) & (x < shape[1] - .5)
    return rows[on_chip], x[on_chip], lo[on_chip], hi[on_chip]


def _intervals(target, source, padding):
    """Yield disjoint runs on shared detector rows, with each trace's own bin edges."""
    rows, a, b = np.intersect1d(target[0], source[0], assume_unique=True, return_indices=True)
    sep = np.abs(target[1][a] - source[1][b])
    hit = np.flatnonzero(sep <= padding)
    if not hit.size:
        return
    for run in np.split(hit, np.flatnonzero(np.diff(rows[hit]) != 1) + 1):
        yield (rows[run[0]], rows[run[-1]], sep[run].min(),
               target[2][a[run]].min(), target[3][a[run]].max(),
               source[2][b[run]].min(), source[3][b[run]].max())


def _candidates(exp, model, xy, orders, target, padding, offsets):
    """Reject distant traces in batches before computing full native bin edges."""
    rows, x = target[:2]
    grid = np.linspace(model.wavelength_min, model.wavelength_max, 65)
    for order in orders:
        probe = model.trace(exp.detector, *xy.T, order=order, wavelength=grid)
        px = probe.x + offsets[:, 0, None]
        py = probe.y + offsets[:, 1, None]
        # Include a pixel of slack for curvature between probe samples.
        # Distant GDPS samples can fall beyond the calibrated SCA margin.
        possible = ((np.nanmax(px, axis=1, initial=-np.inf) >= x.min() - padding - 1) &
                    (np.nanmin(px, axis=1, initial=np.inf) <= x.max() + padding + 1) &
                    (np.nanmax(py, axis=1, initial=-np.inf) >= rows.min() + .5) &
                    (np.nanmin(py, axis=1, initial=np.inf) <= rows.max() - .5))
        for i in np.flatnonzero(possible):
            yield i, order


def _search(exp, model, target, catalogue, *, orders=None, padding=10, fit=None,
            offset=(0., 0.), collect_traces=False):
    """Find overlaps and optionally keep first-order traces for the joint solver."""
    if not np.isfinite(padding) or padding < 0:
        raise ValueError("padding must be a nonnegative distance in pixels.")
    orders = model.orders if orders is None else tuple(dict.fromkeys(np.atleast_1d(orders).tolist()))
    if not orders or any(o not in model.orders for o in orders):
        raise ValueError(f"Choose from orders {model.orders} for {exp.element}.")
    native = _native_rows(target, exp.science.shape)
    if not len(native[0]):
        raise ValueError("The target has no usable detector rows.")
    results, traces = [], {}
    for start in range(0, len(catalogue), 512):
        chunk = catalogue[start:start+512]
        xy = np.column_stack(exp.wcs.invert(np.asarray(chunk["ra"]), np.asarray(chunk["dec"]),
                                           with_bounding_box=False))
        # Bound extrapolation for wide catalogues. Even the longest WFI order
        # spans less than a detector width beyond the science array.
        ny, nx = exp.science.shape
        idx = np.flatnonzero((xy[:, 0] >= -nx) & (xy[:, 0] < 2*nx) &
                             (xy[:, 1] >= -ny) & (xy[:, 1] < 2*ny))
        if not len(idx):
            continue
        sky = (chunk["ra"][idx], chunk["dec"][idx])
        positions = np.column_stack(_model_xy(exp, model, xy[idx].T, sky))
        valid = np.isfinite(positions).all(axis=1)
        if not valid.any():
            continue
        idx, positions = idx[valid], positions[valid]
        xy = xy[idx]
        shifts = fit.offsets(xy) if fit else np.broadcast_to(offset, xy.shape)
        for i, order in _candidates(exp, model, positions, orders, native, padding, shifts):
            index = start + idx[i]
            row = catalogue[index]
            if order == 1 and row["is_target"]:
                continue
            t = model.trace(exp.detector, *positions[i], order=order)
            shifted = Trace(t.wavelength, t.x + shifts[i, 0], t.y + shifts[i, 1])
            source = _native_rows(shifted, exp.science.shape)
            for interval in _intervals(native, source, padding):
                results.append((index, row["id"], row["ra"], row["dec"], order, *interval,
                                not exp.on_detector(*xy[i]), bool(fit and fit.extrapolated(*xy[i]))))
                if collect_traces and order == 1:
                    traces[index] = shifted

    names = ("index", "id", "ra", "dec", "order", "row_lo", "row_hi", "min_sep_px",
             "wave_lo", "wave_hi", "source_wave_lo", "source_wave_hi", "off_detector", "reg_extrapolated")
    table = Table(rows=results, names=names,
                  dtype=(int, str, float, float, int, int, int, float, float, float, float, float, bool, bool))
    for key in ("wave_lo", "wave_hi", "source_wave_lo", "source_wave_hi"):
        table[key].unit = u.AA
    table["ra"].unit = table["dec"].unit = u.deg
    table["min_sep_px"].unit = u.pixel
    table.sort(["min_sep_px", "index", "order", "row_lo"])
    return table, traces


def _target_catalogue(catalogue, ra, dec, target_id=None):
    table = _read_catalogue(catalogue)
    # A tiny tolerance handles coordinate roundoff without dropping close pairs.
    dra = (table["ra"] - ra + 180.) % 360. - 180.
    table["is_target"] = (abs(dra) < 1.e-8) & (abs(table["dec"] - dec) < 1.e-8)
    if target_id is not None:
        table["is_target"] |= table["id"] == str(target_id)
    return table


def find_contaminants(filename, ra, dec, catalogue, *, orders=None, padding=10, optmodel=None,
                      registration_stars=None, field_registration=None, target_id=None):
    """Return one Astropy table row per contiguous overlap with a first-order trace.

    The catalogue accepts a table or CSV with ra, dec in degrees and optional
    id/name. Padding is the maximum centre separation in pixels at the same
    detector row. By default search G150 orders 0, 1 and 2 or P127 order 1.
    G150 defaults to GDPS. Select optmodel="ctx0001" for ground offsets.
    The target's own first order is excluded by position or explicit target_id.
    Both wavelength intervals are in Å. This is a geometry test, independent of
    brightness, data quality and response. Registration transfers first-order
    offsets to the other orders as an approximation.
    """
    table = _target_catalogue(catalogue, ra, dec, target_id)
    with open_exposure(filename, lazy=True) as exp:
        model = _select_model(exp.element, optmodel)
        target, fit, _ = _target_trace(exp, model, ra, dec, registration_stars,
                                       field_registration=field_registration)
        matches, _ = _search(exp, model, target, table, orders=orders, padding=padding, fit=fit)
        return matches
