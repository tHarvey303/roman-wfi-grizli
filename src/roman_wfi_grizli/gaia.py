"""Measure WFI trace offsets from Gaia DR3 stars in an L2 rate image."""

import io
from itertools import combinations
from urllib.parse import urlencode
from urllib.request import urlopen

from astropy import units as u
from astropy.coordinates import SkyCoord
from astropy.table import Table
from astropy.time import Time
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import fftconvolve

from . import gdps
from .products import open_exposure
from .registration import _change, _design
from .roman_trace import AbsoluteFlux, Trace, _bundled_model, _model_xy, _select_model


_TAP = "https://gea.esac.esa.int/tap-server/tap/sync"
_COLUMNS = ("source_id", "ra", "dec", "pmra", "pmdec", "ref_epoch", "phot_g_mean_mag", "ruwe")
# Use the commissioning stellar mask for matching, independently of the
# (typically stricter) DQ mask applied to the science extraction.
_STELLAR_BAD_BITS = 515
_STATIC_MAG = 12.  # Retain bright two-parameter solutions for broad light only.


def _footprint(exposure):
    """Cone enclosing the detector with a margin for motion since Gaia DR3."""
    ny, nx = exposure.science.shape
    x, y = nx - 1., ny - 1.
    ra, dec = exposure.wcs(np.array([x/2, 0, x, x, 0]), np.array([y/2, 0, 0, y, y]),
                           with_bounding_box=False)
    sky = SkyCoord(ra, dec, unit="deg")
    radius = sky[0].separation(sky[1:]).deg.max() + 1/60
    if not np.isfinite(radius) or radius > .25:
        raise ValueError(f"Invalid WFI sky footprint in {exposure.path.name}.")
    return sky[0], radius


def _query_gaia(center, radius, *, max_mag=18, max_ruwe=1.4, photometry=False):
    quality = "" if max_ruwe is None else f"AND ruwe < {max_ruwe:g} "
    motion = "pmra IS NOT NULL AND pmdec IS NOT NULL"
    if photometry:
        motion = f"({motion}) OR phot_g_mean_mag < {_STATIC_MAG:g}"
    fields = _COLUMNS + (("bp_rp",) if photometry else ())
    query = (f"SELECT TOP 2000 {','.join(fields)} FROM gaiadr3.gaia_source "
             f"WHERE 1=CONTAINS(POINT('ICRS',ra,dec),CIRCLE('ICRS',{center.ra.deg:.8f},"
             f"{center.dec.deg:.8f},{radius:.8f})) AND phot_g_mean_mag < {max_mag:g} "
             f"{quality}AND ({motion}) ORDER BY phot_g_mean_mag")
    params = urlencode(dict(REQUEST="doQuery", LANG="ADQL", FORMAT="csv", QUERY=query))
    try:
        with urlopen(f"{_TAP}?{params}", timeout=60) as response:
            data = response.read()
        if not data or data.lstrip().startswith(b"<"):
            raise ValueError("expected a Gaia DR3 CSV response")
        return Table.read(io.BytesIO(data), format="ascii.csv")
    except (OSError, ValueError) as exc:
        raise OSError(f"Gaia DR3 query failed ({exc}). Supply a local Gaia catalogue or measured stars.") from exc


def _candidates(exposure, catalogue, *, max_mag=18, max_ruwe=1.4, margin=0, limit=48,
                photometry=False, twomass=None):
    if exposure.wcs is None or exposure.obstime is None:
        raise ValueError("Gaia registration requires the L2 GWCS and exposure time.")
    center, radius = _footprint(exposure)
    # Broad grism cross orders can reach a different detector from the star.
    # Enclose the extra corners with a conservative WFI pixel scale.
    radius += np.sqrt(2.) * margin * .12 / 3600.
    epoch = Time(exposure.obstime).jyear
    if catalogue is None:
        table = _query_gaia(center, radius, max_mag=max_mag, max_ruwe=max_ruwe, photometry=photometry)
    elif isinstance(catalogue, Table):
        table = catalogue
    else:
        table = Table.read(catalogue)
    columns = {key.lower(): key for key in table.colnames}
    required = _COLUMNS[:-1] if max_ruwe is None else _COLUMNS
    missing = set(required) - columns.keys()
    if missing:
        raise ValueError(f"Missing Gaia columns: {', '.join(sorted(missing))}")
    ids = np.asarray(table[columns["source_id"]], dtype=str)
    numeric = np.ma.column_stack([np.ma.asarray(table[columns[k]], dtype=float)
                                  for k in required[1:]]).filled(np.nan)
    ra, dec, pmra, pmdec, ref, mag = numeric.T[:6]
    if photometry:
        # A missing motion should not erase a bright star's entire cross
        # order. Keep the catalogue epoch and flag the position in STARS.
        static = (mag < _STATIC_MAG) & ~(np.isfinite(pmra) & np.isfinite(pmdec))
        pmra[static] = pmdec[static] = 0.
    valid = (np.isfinite(numeric).all(axis=1) & (abs(dec) <= 90) & (ra >= 0) & (ra < 360)
             & (mag < max_mag) & ~np.ma.getmaskarray(table[columns["source_id"]]))
    if max_ruwe is not None:
        valid &= numeric[:, -1] < max_ruwe
    idx = np.flatnonzero(valid)
    stars = SkyCoord(ra[idx], dec[idx], unit="deg")
    inside = center.separation(stars).deg <= radius
    idx = idx[inside]
    if not len(idx):
        return Table(names=["star", "x", "y", "ra", "dec", "g_mag", "epoch"],
                     dtype=[str, float, float, float, float, float, float])
    # pmra is already eastward motion (mu_alpha cos(delta)), in mas/yr.
    dt = epoch - ref[idx]
    moved = stars[inside].spherical_offsets_by(pmra[idx] * dt * u.mas, pmdec[idx] * dt * u.mas)
    x, y = exposure.wcs.invert(moved.ra.deg, moved.dec.deg, with_bounding_box=False)
    selected = exposure.on_detector(x, y)
    if margin:
        ny, nx = exposure.science.shape
        selected = ((x >= -.5-margin) & (x < nx-.5+margin) & (y >= -.5-margin) & (y < ny-.5+margin))
    result = Table(dict(star=ids[idx], x=x, y=y, ra=moved.ra.deg, dec=moved.dec.deg,
                        g_mag=mag[idx], epoch=np.full(len(idx), epoch)))
    if photometry:
        from .cross_order_sed import _column, match_twomass, query_twomass

        result["pm_missing"] = static[idx]
        result["epoch"] = np.where(static[idx], ref[idx], epoch)
        bp_rp = _column(table, "bp_rp")
        derived = _column(table, "phot_bp_mean_mag") - _column(table, "phot_rp_mean_mag")
        result["bp_rp"] = np.where(np.isfinite(bp_rp), bp_rp, derived)[idx]
        if twomass is not None:
            if twomass is True:
                twomass = query_twomass(center, radius)
            dt = 2000. - ref[idx]
            old = stars[inside].spherical_offsets_by(pmra[idx] * dt * u.mas, pmdec[idx] * dt * u.mas)
            jhk = match_twomass(old, twomass)
        for i, key in enumerate(("j_m", "h_m", "k_m")):
            result[key] = jhk[:, i] if twomass is not None else _column(table, key)[idx]
    result = result[selected]
    result.sort("g_mag")
    if len(set(result["star"])) != len(result):
        raise ValueError("Duplicate Gaia source_id in the detector footprint.")
    return result[:limit]


def _edge(exposure, ty, tx, dx, dy, expected, direction, radius):
    """Measure the rise into the passband from a local sky-subtracted profile."""
    ny, nx = exposure.science.shape
    rows = expected + dy + np.arange(-radius-9, radius+10)
    if rows[0] < 0 or rows[-1] >= ny:
        return None
    cols = np.rint(np.interp(rows-dy, ty, tx) + dx).astype(int)
    if cols.min() < 6 or cols.max() >= nx-6:
        return None
    pixels = rows[:, None], cols[:, None] + np.arange(-6, 7)
    values = exposure.science[pixels].astype(float)
    err = exposure.error[pixels]
    good = np.isfinite(values) & np.isfinite(err) & (err > 0) & ((exposure.dq[pixels] & _STELLAR_BAD_BITS) == 0)

    def smooth(mask):
        valid = good[:, mask]
        count = valid.sum(axis=1)
        level = np.where(valid, values[:, mask], 0.).sum(axis=1) / np.maximum(count, 1)
        weight = gaussian_filter1d((count > 0).astype(float), 2.)
        return gaussian_filter1d(level, 2.) / np.maximum(weight, .01), weight

    core, wc = smooth(abs(np.arange(-6, 7)) <= 1)
    sky, ws = smooth(abs(np.arange(-6, 7)) >= 4)
    profile = core - sky
    test = np.arange(9, len(rows)-9)
    jump = direction * (profile[test+6] - profile[test-6])
    valid = np.minimum(wc, ws) > .65
    use = valid[test-6] & valid[test+6]
    if use.sum() < len(test)/2:
        return None
    scatter = max(.005, 1.4826 * np.median(abs(jump[use] - np.median(jump[use]))))
    peak = np.argmax(np.where(use, jump, -np.inf))
    return rows[test[peak]] - expected, jump[peak] / scatter


def _measure(exposure, trace, response, *, search=None, gdps_edges=False):
    """Correlate a continuum template, then locate its throughput edges in Y."""
    prism = exposure.element == "P127"
    sign = -1 if prism else 1
    ty, tx = trace.y[::sign], trace.x[::sign]
    if not np.all(np.diff(ty) > 0):
        raise ValueError("Gaia registration requires monotone first-order detector Y.")
    rows = np.arange(int(np.ceil(ty[0])), int(np.floor(ty[-1]))+1)
    wl = np.interp(rows, ty, trace.wavelength[::sign])
    # Approximate stellar continuum in f_lambda, integrated over each row.
    sensitivity = response.response(exposure.detector, wl, abs(np.gradient(wl))) * (wl/14000.)**-3.1
    keep = sensitivity > (.125 if prism else .08) * sensitivity.max()
    if keep.sum() < (100 if prism else 280):
        return None
    # Keep any interior response dips on the physical detector-row grid.
    first, last = np.flatnonzero(keep)[[0, -1]]
    rows, sensitivity = rows[first:last+1], sensitivity[first:last+1]
    x = np.interp(rows, ty, tx)
    cols = np.arange(int(np.floor(x.min()))-5, int(np.ceil(x.max()))+6)
    ny, nx = exposure.science.shape
    # Ground-model displacement ranges seen in the commissioning fields.
    width, down, up = search or ((230, 135, 600) if prism else (105, 145, 145))
    left, right = max(0, cols[0]-width), min(nx, cols[-1]+width+1)
    lo, hi = max(0, rows[0]-down), min(ny, rows[-1]+up+1)
    if right-left <= len(cols)+1 or hi-lo <= len(rows)+1:
        return None
    box = np.s_[lo:hi, left:right]
    image = exposure.science[box].astype(float)
    err = exposure.error[box]
    valid = np.isfinite(image) & np.isfinite(err) & (err > 0) & ((exposure.dq[box] & _STELLAR_BAD_BITS) == 0)
    if not valid.any():
        return None
    image[~valid] = np.median(image[valid])
    image -= gaussian_filter1d(image, 4., axis=1)
    image = np.where(valid, np.clip(image/np.maximum(err, .09), -5, 65), 0.)
    template = np.exp(-.5*((cols[None, :] - x[:, None])/1.05)**2)
    template *= (sensitivity/sensitivity.max())[:, None]
    corr = fftconvolve(image, template[::-1, ::-1], mode="valid")
    j, i = np.unravel_index(np.argmax(corr), corr.shape)
    if i == 0 or i == corr.shape[1]-1 or j == 0 or j == corr.shape[0]-1:
        return None
    a, b, c = corr[j, i-1:i+2]
    dx = i + left - cols[0] + (.5*(c-a)/(2*b-a-c) if 2*b > a+c else 0.)
    dy = j + lo - rows[0]
    median = np.median(corr)
    score = (b-median)/max(1e-8, 1.4826*np.median(abs(corr-median)))
    blue_row, red_row = rows[0 if sign > 0 else -1], rows[-1]
    if gdps_edges:
        # GDPS edge corrections are relative to fixed trace wavelengths.
        # Changing the continuum template must not move this reference.
        blue_row, red_row = np.rint(np.interp([10000., 19200.], trace.wavelength, trace.y)).astype(int)
    blue = _edge(exposure, ty, tx, dx, dy, blue_row, sign, 23 if prism else 70)
    if blue is None:
        return None
    if prism:
        # The red cutoff is broad and unreliable for the prism.
        return dx, blue[0], score, *blue, np.nan, np.nan
    red = _edge(exposure, ty, tx, dx, dy, red_row, -1, 70)
    if red is None:
        return None
    return dx, .5*(blue[0]+red[0]), score, *blue, *red


def _consensus(exposure, model, xy, offsets):
    """Reject chance matches inconsistent with distortion plus a residual plane."""
    values = offsets - _change(model, exposure.detector, exposure.wcs, xy)
    limits = [2., 4.] if exposure.element == "G150" else [3., 6.]
    return _plane_inliers(xy, values, limits)


def _plane_inliers(xy, values, limits, max_slope=None):
    a = _design(xy)
    triples = np.array(list(combinations(range(len(a)), 3)))
    triples = triples[abs(np.linalg.det(a[triples])) > .04]
    if not len(triples):
        raise ValueError("Gaia stars do not span the detector.")
    coeff = np.linalg.solve(a[triples], values[triples])
    if max_slope is not None:
        coeff = coeff[np.max(abs(coeff[:, 1:, :]), axis=(1, 2)) < max_slope]
        if not len(coeff):
            return np.zeros(len(xy), dtype=bool)
    # Choose the largest consistent set, breaking ties by clipped residuals.
    distance = np.sum(((values - a @ coeff) / limits)**2, axis=2)
    counts = (distance < 1).sum(axis=1)
    best = np.lexsort((np.minimum(distance, 1).sum(axis=1), -counts))[0]
    return distance[best] < 1


def _measure_candidates(exposure, model, response, catalogue=None, *, predict=None):
    """Measure template offsets relative to raw OPTMODEL, before spatial rejection."""
    expected = "GRISM" if exposure.element == "G150" else "PRISM"
    if model.disperser != expected or response.disperser != expected:
        raise ValueError("The OPTMODEL and ABSFLUX must match the exposure's disperser.")
    stars = _candidates(exposure, catalogue)
    if predict is None and len(stars) < 5:
        raise ValueError(f"Too few Gaia stars in {exposure.path.name} ({len(stars)} candidates).")
    if not len(stars):
        return stars, np.zeros(0, dtype=bool)
    measurements = []
    gdps_edges = model.sha256 == gdps.OPTMODEL_SHA256
    xy = np.column_stack((stars["x"], stars["y"]))
    positions = _model_xy(exposure, model, xy.T, (stars["ra"], stars["dec"]))
    traces = model.trace(exposure.detector, *positions)
    # Shift the search window by whole pixels so edge rounding stays on the
    # original pixel grid. Restore that shift in all measured coordinates.
    initial = np.zeros_like(xy) if predict is None else np.rint(predict(xy))
    for x, y, (dx, dy) in zip(traces.x, traces.y, initial):
        if not np.isfinite(y).all():
            # A truncated first order cannot constrain both throughput edges.
            measurements.append((np.nan,)*7)
            continue
        trace = Trace(traces.wavelength, x + dx, y + dy)
        if predict is None:
            result = _measure(exposure, trace, response, gdps_edges=gdps_edges)
        else:
            result = _measure(exposure, trace, response, search=(60, 85, 85), gdps_edges=gdps_edges)
            if result is not None:
                result = np.asarray(result) + [dx, dy, 0, dy, 0, dy, 0]
        measurements.append(result if result is not None else (np.nan,)*7)
    stars["file"] = exposure.path.name
    stars["detector"] = exposure.detector
    stars["optmodel_sha256"] = model.sha256
    names = ("dx", "dy", "score", "dy_blue", "blue_sn", "dy_red", "red_sn")
    for key, column in zip(names, np.asarray(measurements).T):
        stars[key] = column
    if gdps_edges:
        x, y = gdps.field_angles(exposure, stars["ra"], stars["dec"])
        stars["field_x"], stars["field_y"] = x, y
        stars["raw_blue"], stars["raw_red"] = stars["dy_blue"].copy(), stars["dy_red"].copy()
        blue, red = gdps.EDGE_COEFFICIENTS @ gdps.edge_basis(x, y).T
        stars["dy_blue"] -= blue
        stars["dy_red"] -= red
        stars["dy"] = .5 * (stars["dy_blue"] + stars["dy_red"])
    good = (stars["score"] >= 7) & (stars["blue_sn"] >= 3.5)
    if exposure.element == "G150":
        good &= ((stars["red_sn"] >= 3.5) & (np.maximum(stars["red_sn"], stars["blue_sn"]) >= 6)
                 & (abs(stars["dy_blue"] - stars["dy_red"]) <= 5))
    else:
        good &= stars["blue_sn"] >= (6 if predict is None else 4)
    return stars, good


def _measure_stars(exposure, model, response, catalogue=None):
    stars, good = _measure_candidates(exposure, model, response, catalogue)
    accepted = np.zeros(len(stars), dtype=bool)
    if good.sum() >= 5:
        xy = np.column_stack((stars["x"], stars["y"]))
        shifts = np.column_stack((stars["dx"], stars["dy"]))
        accepted[good] = _consensus(exposure, model, xy[good], shifts[good])
    if accepted.sum() < 5:
        raise ValueError(f"Only {accepted.sum()} consistent Gaia matches from {len(stars)} candidates "
                         f"in {exposure.path.name}. Need at least five for automatic registration.")
    stars["accepted"] = accepted
    return stars


def measure_gaia_stars(filename, *, absflux=None, catalogue=None, optmodel=None):
    """Measure Gaia DR3 first-order trace matches for one Roman L2 exposure.

    By default query the public Gaia archive. Pass a local DR3 table or file
    for offline use. ABSFLUX sets the continuum template. GDPS uses fixed
    wavelength anchors for the edges regardless of the template.
    Return an Astropy table including rejected candidates and an accepted flag.
    Pass that table as registration_stars to get_trace_offset, get_trace,
    find_contaminants or extract_wfi.main with the same optmodel.
    G150 defaults to GDPS with its bundled 20261214
    ABSFLUX file. Supply ABSFLUX for the ctx0001 models, including P127.
    """
    with open_exposure(filename) as exposure:
        model = _select_model(exposure.element, optmodel)
        if absflux is None:
            if model.sha256 != gdps.OPTMODEL_SHA256:
                raise ValueError("Supply the matching ABSFLUX file for stellar measurements.")
            absflux = gdps.ABSFLUX_PATH
        return _measure_stars(exposure, model, AbsoluteFlux(absflux), catalogue)
