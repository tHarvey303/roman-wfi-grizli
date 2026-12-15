"""Commissioning trace maps and a shared pointing fit across simultaneous SCAs."""

from functools import cache
from hashlib import sha256
from importlib.resources import files
from pathlib import Path
import warnings

from astropy.table import Table, vstack
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull
import yaml

from . import gdps
from .gaia import _measure_candidates
from .products import open_exposure
from .registration import _design, read_stars
from .roman_trace import AbsoluteFlux, _select_model


@cache
def _maps():
    data = files(__package__).joinpath("references", "field_maps.yaml").read_bytes()
    return yaml.safe_load(data), sha256(data).hexdigest()


def _angles(uv):
    """Approximate WFI field angles from V2/V3, both in arcsec.

    The tangent point is an empirical origin for this calibration. Its
    uncertainty and residual scale and orientation are absorbed by the
    detector planes. The WFI focal plane is rotated by -60 degrees.
    """
    s = np.sqrt(.75)
    return (uv - [1692., -1022.]) @ np.array([[.5, -s], [s, .5]])


def _projection(model, detector, xy, uv):
    """Shift the first-order reference position into the angular field basis."""
    ideal = model.field_pixels(detector, _angles(uv))
    return model.reference_positions(detector, ideal) - model.reference_positions(detector, xy)


def _lever(uv):
    # First-order displacement per radian about the field centre, with
    # positive X pointing opposite to the first field-angle coordinate.
    x, y = (_angles(uv) * [-1., 1.] / .11).T
    return np.column_stack((-y, x))


def _solve(lever, offsets, rotation):
    """Robust selection followed by a weighted rigid fit to the inliers."""
    n = len(offsets)
    if n < 3 or not np.isfinite([lever, offsets]).all():
        raise ValueError("Field registration needs at least three finite stellar offsets.")
    # A stellar edge along Y is typically less precise than the X centroid.
    scale = np.array([1., 2.])
    a = np.broadcast_to(np.eye(2), (n, 2, 2))
    if rotation:
        a = np.concatenate((a, lever[:, :, None] / 1.e4), axis=2)
    a = a / scale[None, :, None]
    b = offsets / scale
    initial = np.zeros(a.shape[2])
    initial[:2] = np.median(offsets, axis=0)
    trial = least_squares(lambda p: (b - a @ p).ravel(), initial, loss="soft_l1", f_scale=.5)
    keep = np.linalg.norm(b - a @ trial.x, axis=1) < 2.
    if not trial.success or keep.sum() < (6 if rotation else 3) or keep.sum() <= n / 2:
        raise ValueError("Too few consistent stars for an exposure-wide pointing fit.")
    design = a[keep].reshape(-1, a.shape[2])
    values = b[keep].ravel()
    params, _, rank, _ = np.linalg.lstsq(design, values, rcond=None)
    if rank != design.shape[1]:
        raise ValueError("Insufficient spatial coverage for a field rotation.")
    # Delete each star's X and Y as a pair, conditional on the matched set.
    q = np.linalg.qr(design, mode="reduced")[0].reshape(-1, 2, rank)
    blocks = np.eye(2) - q @ q.transpose(0, 2, 1)
    if np.min(np.linalg.det(blocks)) < 1.e-8:
        raise ValueError("A single star determines the field rotation.")
    residual = b - a @ params
    loo = np.linalg.solve(blocks, residual[keep, :, None])[:, :, 0] * scale
    return params[:2], float(params[2]/1.e4) if rotation else 0., keep, residual * scale, loo


class FieldRegistration:
    """One exposure's pointing correction, reusable on all its detectors.

    Construct with register_field or read a saved ECSV. The star table retains
    the positions, uncorrected offsets, static map, inlier mask and residuals.
    """

    def __init__(self, stars):
        self.stars = stars.copy()
        meta = stars.meta
        columns = {"detector", "v2", "v3", "dx", "dy", "map_dx", "map_dy"}
        if (not columns.issubset(stars.colnames) or not meta.get("observation_id")
                or meta.get("element") not in ("G150", "P127") or not isinstance(meta.get("rotation"), bool)):
            raise ValueError("Invalid field registration table or exposure metadata.")
        self.digest = meta.get("map_sha256")
        if self.digest == gdps.OPTMODEL_SHA256:
            if meta["element"] != "G150" or np.any(stars["map_dx"]) or np.any(stars["map_dy"]):
                raise ValueError("GDPS field registration cannot include a commissioning map correction.")
        elif self.digest != _maps()[1]:
            raise ValueError("Field registration was made with a different detector map.")
        self.observation_id = meta["observation_id"]
        self.element = meta["element"]
        self.rotation = meta["rotation"]
        lever = _lever(np.column_stack((stars["v2"], stars["v3"])))
        offsets = np.column_stack((stars["dx"] - stars["map_dx"], stars["dy"] - stars["map_dy"]))
        self.shift, self.angle, keep, residual, loo = _solve(lever, offsets, self.rotation)
        self.detectors = tuple(map(str, np.unique(stars["detector"][keep])))
        if self.rotation and len(self.detectors) < 2:
            raise ValueError("A field rotation needs stars on at least two detectors.")
        self.loo_rms = np.sqrt(np.mean(loo**2, axis=0))
        self.nstars = int(keep.sum())
        self.stars["accepted"] = keep
        self.stars["residual_x"], self.stars["residual_y"] = residual.T

    def write(self, path, *, overwrite=False):
        """Save the fit inputs and diagnostics for offline replay."""
        self.stars.write(path, format="ascii.ecsv", overwrite=overwrite)

    @classmethod
    def read(cls, path):
        return cls(Table.read(path, format="ascii.ecsv"))


class _DetectorMap:
    """Bind the static map and optional global registration to an open L2."""

    def __init__(self, exposure, model, field=None):
        self.detector = exposure.detector
        if exposure.wcs is None or not hasattr(exposure.wcs, "get_transform"):
            raise ValueError("Detector map requires an L2 detector-to-V2/V3 transform.")
        self.model = model
        self.wcs = exposure.wcs
        self.field = field
        if model.sha256 == gdps.OPTMODEL_SHA256:
            # The in-flight model already contains the detector distortion.
            # Fit only the pointing residual across simultaneous SCAs.
            self.digest = model.sha256
            self.coefficients = self.hull = None
        else:
            maps, self.digest = _maps()
            mode = maps[exposure.element]
            if exposure.context != maps["context"] or model.sha256 != mode["optmodel_sha256"]:
                raise ValueError("Detector map requires the commissioning L2 context "
                                 f"{maps['context']} and its bundled {exposure.element} OPTMODEL.")
            if self.detector not in mode["detectors"]:
                raise ValueError(f"No {exposure.element} detector map for {self.detector}.")
            data = mode["detectors"][self.detector]
            self.coefficients = np.asarray(data["coefficients"])
            self.hull = ConvexHull(np.asarray(data["hull"])).equations
        if field is not None:
            if field.digest != self.digest:
                raise ValueError("Field registration belongs to a different optical model. "
                                 "Use optmodel='ctx0001' for commissioning maps or refit the field.")
            if (not exposure.observation_id or exposure.observation_id != field.observation_id
                    or exposure.element != field.element):
                raise ValueError("Field registration belongs to a different exposure or disperser.")

    def project(self, xy):
        return np.column_stack(self.wcs.get_transform("detector", "v2v3")(*xy.T))

    def offsets(self, xy):
        xy = np.asarray(xy, dtype=float)
        uv = self.project(xy)
        correction = np.zeros_like(xy)
        if self.coefficients is not None:
            correction = _projection(self.model, self.detector, xy, uv) + _design(xy) @ self.coefficients
        if self.field is not None:
            correction += self.field.shift + self.field.angle * _lever(uv)
        return correction

    def offset(self, x, y):
        return self.offsets([[x, y]])[0]

    def extrapolated(self, x, y):
        return self.hull is not None and bool(np.any(self.hull @ [x, y, 1.] > 1.e-7))

    def metadata(self):
        fit = self.field
        info = dict(REGMETH="STATIC" if fit is None else "FIELD", REGMAP=self.digest[:16])
        if fit is not None:
            info.update(REGNSTAR=fit.nstars, REGNSCA=len(fit.detectors),
                        REGSCA=",".join(d[-2:] for d in fit.detectors),
                        REGSHX=fit.shift[0], REGSHY=fit.shift[1],
                        REGROT=(fit.angle, "Fitted small rotation (radians)"),
                        REGRMSX=fit.loo_rms[0], REGRMSY=fit.loo_rms[1])
        return info


def _bind(exposure, model, registration):
    if str(registration) == "static":
        if model.sha256 == gdps.OPTMODEL_SHA256:
            raise ValueError("The static commissioning map requires optmodel='ctx0001'.")
        warnings.warn("Applying the static detector map only. The exposure pointing is uncorrected.",
                      stacklevel=3)
        return _DetectorMap(exposure, model)
    if not isinstance(registration, FieldRegistration):
        registration = FieldRegistration.read(registration)
    return _DetectorMap(exposure, model, registration)


def register_field(files, *, stars=None, absflux=None, catalogue=None, rotation=False, optmodel=None):
    """Fit a shared shift from one or more simultaneous L2 detector files.

    Supply previously measured stars (CSV or table, with a file column) or
    use Gaia measurements. A local Gaia catalogue avoids any query.
    The target detector can be omitted. Never combine different dithers.
    G150 defaults to GDPS and its bundled response, fitting pointing directly.
    For ctx0001 supply ABSFLUX for Gaia and use the static detector map.
    """
    if stars is not None and (absflux is not None or catalogue is not None):
        raise ValueError("Supply measured stars or ABSFLUX with an optional Gaia catalogue.")
    response = AbsoluteFlux(absflux) if absflux is not None else None
    if isinstance(files, (str, Path)):
        files = [files]
    if isinstance(catalogue, (str, Path)):
        catalogue = Table.read(catalogue)
    detectors, tables = set(), []
    identity = None
    for path in files:
        with open_exposure(path, lazy=stars is not None) as exp:
            key = exp.observation_id, exp.element
            if not exp.observation_id or (identity is not None and identity != key):
                raise ValueError("Supply detectors from a single exposure with an observation_id.")
            identity = key
            if exp.detector in detectors:
                raise ValueError(f"Duplicate detector in field registration: {exp.detector}.")
            detectors.add(exp.detector)
            model = _select_model(exp.element, optmodel)
            mapping = _DetectorMap(exp, model)
            if stars is None:
                if response is None:
                    if model.sha256 != gdps.OPTMODEL_SHA256:
                        raise ValueError("Supply the matching ABSFLUX file for stellar measurements.")
                    response = AbsoluteFlux(gdps.ABSFLUX_PATH)
                rows, good = _measure_candidates(exp, model, response, catalogue, predict=mapping.offsets)
                if not good.any():
                    continue
                rows = rows[good]
                xy = np.column_stack((rows["x"], rows["y"]))
                shifts = np.column_stack((rows["dx"], rows["dy"]))
            else:
                xy, shifts = read_stars(stars, exp, model=model, require_file=True, allow_empty=True)
                if not len(xy):
                    continue
                if not exp.on_detector(*xy.T).all():
                    raise ValueError("Field registration requires on-detector stellar positions.")
                if len(np.unique(xy, axis=0)) != len(xy):
                    raise ValueError(f"Repeated stellar positions on {exp.detector}.")
            data = Table(dict(file=[exp.path.name]*len(xy), detector=[exp.detector]*len(xy),
                              x=xy[:, 0], y=xy[:, 1], dx=shifts[:, 0], dy=shifts[:, 1]))
            data["optmodel_sha256"] = model.sha256
            if stars is None:
                data["star"] = rows["star"]
            data["v2"], data["v3"] = mapping.project(xy).T
            data["map_dx"], data["map_dy"] = mapping.offsets(xy).T
            tables.append(data)
    if not tables:
        raise ValueError("No field registration measurements available.")
    combined = vstack(tables)
    combined.meta.update(observation_id=identity[0], element=identity[1],
                         map_sha256=mapping.digest, rotation=rotation)
    return FieldRegistration(combined)
