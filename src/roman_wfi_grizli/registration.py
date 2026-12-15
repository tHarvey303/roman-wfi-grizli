"""Local trace registration from stellar residuals and the WFI L2 GWCS."""

import csv
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

from astropy.table import Table
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull

# Zero-based centre of the 4088 x 4088 science array.
_CENTER = 2043.5


def _design(xy):
    return np.column_stack((np.ones(len(xy)), (xy - _CENTER) / 2000.))


def distortion_basis(wcs, xy):
    """Express detector positions in the central pixel basis of V2/V3.

    Remove translation, rotation, parity and scale with the local Jacobian.
    Only the non-affine part of detector distortion contributes to the fit.
    """
    if wcs is None or not hasattr(wcs, "get_transform"):
        raise ValueError("Stellar registration requires an L2 GWCS with detector and v2v3 frames.")
    xy = np.asarray(xy, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or not np.isfinite(xy).all():
        raise ValueError("Expected finite detector positions of shape (n, 2).")
    z = _CENTER
    try:
        project = wcs.get_transform("detector", "v2v3")
        origin = np.asarray(project(z, z))
        forward = np.asarray([project(z+1, z), project(z, z+1)])
        backward = np.asarray([project(z-1, z), project(z, z-1)])
        jacobian = (forward - backward).T / 2
        uv = np.column_stack(project(*xy.T))
        local = z + np.linalg.solve(jacobian, (uv - origin).T).T
    except (KeyError, TypeError, ValueError, np.linalg.LinAlgError) as exc:
        raise ValueError(f"Unusable detector-to-v2v3 GWCS transform: {exc}") from exc
    if local.shape != xy.shape or not np.isfinite(local).all():
        raise ValueError("GWCS distortion is undefined at one or more positions.")
    return local


def _change(model, detector, wcs, xy):
    """Change in the *dispersed* reference position in detector pixels."""
    if getattr(model, "distortion", None) is not None:
        # GDPS already projects the sky and distorts every spectral sample.
        # Only the residual plane should be fitted to these measurements.
        return np.zeros_like(xy, dtype=float)

    def reference(points):
        if hasattr(model, "reference_positions"):
            return model.reference_positions(detector, points)
        result = []
        for x, y in points:
            trace = model.trace(detector, x, y, wavelength=[model.reference_wavelength])
            result.append((trace.x[0], trace.y[0]))
        return np.asarray(result)
    return reference(distortion_basis(wcs, xy)) - reference(xy)


@dataclass
class Registration:
    """A detector-specific solution. Use it while the input GWCS is open."""

    model: object
    detector: str
    wcs: object
    xy: np.ndarray
    coefficients: np.ndarray
    loo_residuals: np.ndarray
    plane_residuals: np.ndarray
    hull: np.ndarray

    @property
    def loo_rms(self):
        return np.sqrt(np.mean(self.loo_residuals**2, axis=0))

    @property
    def plane_rms(self):
        return np.sqrt(np.mean(self.plane_residuals**2, axis=0))

    def offset(self, x, y):
        """Return the full DX,DY to add once to the uncorrected OPTMODEL trace."""
        return self.offsets([[x, y]])[0]

    def offsets(self, xy):
        """Compute detector translations for a catalogue of (x, y) positions."""
        xy = np.asarray(xy, dtype=float)
        change = _change(self.model, self.detector, self.wcs, xy)
        return change + _design(xy) @ self.coefficients

    def extrapolated(self, x, y):
        """Whether the direct position falls outside the stellar convex hull."""
        return bool(np.any(self.hull @ [x, y, 1.] > 1e-7))

    def nearest(self, x, y):
        return float(np.min(np.linalg.norm(self.xy - [x, y], axis=1)))


def fit_registration(model, detector, wcs, xy, offsets, *, robust=False):
    """Fit the distortion correction plus an affine residual for one exposure.

    xy and offsets are (n,2) arrays of undispersed detector positions and
    observed minus nominal trace offsets in pixels, respectively. Supply
    independent, accepted stars measured against this same optical model.
    The two sets of leave-one-star-out diagnostics use ordinary least squares.
    The optional soft-L1 fit affects only the final prediction.
    """
    xy = np.asarray(xy, dtype=float)
    offsets = np.asarray(offsets, dtype=float)
    if xy.ndim != 2 or xy.shape[1] != 2 or xy.shape != offsets.shape:
        raise ValueError("Stellar positions and offsets must have matching (n, 2) shapes.")
    if not np.isfinite(xy).all() or not np.isfinite(offsets).all():
        raise ValueError("Stellar positions and offsets must be finite.")
    if len(xy) < 4 or len(np.unique(xy, axis=0)) < len(xy):
        raise ValueError("Supply at least four stars with distinct positions for leave-one-out fits.")
    a = _design(xy)
    if np.linalg.matrix_rank(a) < 3:
        raise ValueError("Stellar positions must span a plane.")
    # PRESS residuals equal refitting the plane while omitting each star.
    q, _ = np.linalg.qr(a, mode="reduced")
    keep = 1 - np.sum(q*q, axis=1)
    if np.any(keep < 1e-10):
        raise ValueError("Stellar positions must span a plane after omitting any one star.")

    def loo(values):
        return (values - q @ (q.T @ values)) / keep[:, None]

    residual = offsets - _change(model, detector, wcs, xy)
    coef = np.linalg.lstsq(a, residual, rcond=None)[0]
    if robust:
        for j in (0, 1):
            fit = least_squares(lambda p: a @ p - residual[:, j], coef[:, j],
                                loss="soft_l1", f_scale=1.5)
            if not fit.success:
                raise ValueError(f"Stellar registration did not converge: {fit.message}")
            coef[:, j] = fit.x
    return Registration(model, detector, wcs, xy, coef, loo(residual), loo(offsets),
                        ConvexHull(xy).equations)


def _matches_exposure(row, exposure, source, line):
    """Select the same rows for the fit and the per-exposure REGSTARS table."""
    filename = row.get("file") or row.get("path")
    if filename:
        return Path(filename).name == exposure.path.name
    if "file" in row.keys() or "path" in row.keys():
        raise ValueError(f"{source}:{line}: missing exposure filename.")
    return True


def read_stars(path, exposure, *, model=None, require_file=False, allow_empty=False):
    """Read accepted stars from a measured Astropy table or an EDF-N/PFAC style CSV."""
    positions, offsets, ids = [], [], set()
    table = isinstance(path, Table)
    with nullcontext(path) if table else Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = stream if table else csv.DictReader(stream)
        columns = set(rows.colnames if table else rows.fieldnames or ())
        if table:
            path = "stellar table"
        if require_file and not columns.intersection({"file", "path"}):
            raise ValueError("Multi-exposure star tables need a file or path column.")
        for line, record in enumerate(rows, 2):
            row = dict(record) if table else record
            if not _matches_exposure(row, exposure, path, line):
                continue
            accepted = str(row.get("accepted", "true")).lower().strip()
            if accepted in ("0", "false", "no"):
                continue
            if accepted not in ("1", "true", "yes"):
                raise ValueError(f"{path}:{line}: invalid accepted flag.")
            if model is not None and row.get("optmodel_sha256") and row["optmodel_sha256"] != model.sha256:
                raise ValueError(f"{path}:{line}: stellar offsets were measured with a different OPTMODEL.")
            if getattr(model, "distortion", None) is not None and not row.get("optmodel_sha256"):
                raise ValueError(f"{path}:{line}: GDPS needs offsets measured against this model. "
                                 "Remeasure to generate optmodel_sha256 or use optmodel='ctx0001' "
                                 "for ground-model offsets.")
            detector = row.get("detector") or row.get("det")
            if detector and detector.upper() != exposure.detector:
                raise ValueError(f"{path}:{line}: wrong detector for {exposure.path.name}.")
            star = row.get("star") or row.get("id")
            if star and star in ids:
                raise ValueError(f"{path}:{line}: repeated star {star} in {exposure.path.name}.")
            ids.add(star)
            try:
                # The EDF-N G150 catalogue also has a coarse correlation 'dy'.
                if "blue_dy" in columns:
                    dy = float(row["blue_dy"])
                elif "dy" in columns:
                    dy = float(row["dy"])
                else:
                    dy = .5 * (float(row["dy_blue"]) + float(row["dy_red"]))
                positions.append((float(row["x"]), float(row["y"])))
                offsets.append((float(row["dx"]), dy))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line}: expected numeric x,y,dx,dy for each star.") from exc
    if not positions and not allow_empty:
        raise ValueError(f"No accepted stars for {exposure.path.name} in {path}.")
    return np.array(positions).reshape(-1, 2), np.array(offsets).reshape(-1, 2)
