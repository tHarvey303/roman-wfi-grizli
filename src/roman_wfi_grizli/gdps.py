"""GDPS field projection and in-flight detector distortion.

Conventions from SSC/IPAC GDPS_optical_model 96ccd629 (V. Mehta and
N. Padmanabhan). The field is tangent to WFI_CEN, in apparent degrees.
"""

from pathlib import Path

import numpy as np
from numpy.polynomial.polynomial import polyval2d


OPTMODEL = "roman_wfi_grism_optmodel_20261214.yaml"
ABSFLUX = "roman_wfi_grism_absflux_20261214.asdf"
OPTMODEL_SHA256 = "915b992c4f225036703bdf9b939e65efa10f5562d5317f8a9690fde49d385260"
ABSFLUX_PATH = Path(__file__).with_name("references") / ABSFLUX

# Local calibration of the stellar edge estimator, in rows relative to the
# predicted 1.000 and 1.920 micron positions. See calibration/check_gdps_stars.py.
# This has no effect on the GDPS trace or its dispersion solution.
EDGE_COEFFICIENTS = np.array([
    [-1.5026, -0.9255, -5.2854, -32.8382, -1.3244, -36.6545],
    [-3.2336, -4.1813, -2.1587, -78.3645, -3.7652, -72.7220],
])


def edge_basis(x, y):
    """Quadratic field dependence of the two stellar throughput edges."""
    return np.column_stack((np.ones_like(x), x, y, x*x, x*y, y*y))


def _basis(lon, lat, pa):
    """Orthonormal sightline, field X and field Y in equatorial coordinates."""
    a, d, p = np.deg2rad([lon, lat, pa])
    sight = np.array([np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)])
    east = np.array([-np.sin(a), np.cos(a), 0.])
    north = np.cross(sight, east)
    return sight, np.cos(p)*east - np.sin(p)*north, np.sin(p)*east + np.cos(p)*north


def _boresight_basis(pointing, scale):
    """Recover the WFI_CEN frame for exposures aimed at another aperture."""
    attitude = np.array(_basis(pointing["ra_v1"], pointing["dec_v1"], pointing["pa_v3"])).T
    # In-flight SIAF 2026-10-13. V2 and V3 are spherical angles in arcsec.
    v2, v3, theta = 1686.548 / 3600, -1014.664 / 3600, -60.14113
    direction, east, north = _basis(v2, v3, 0)
    centre = attitude @ (direction * [1., scale, scale])
    centre /= np.linalg.norm(centre)
    # The V2 derivative includes the cosine of the V3 latitude.
    angle = np.deg2rad(theta)
    tangent = attitude @ (np.sin(angle)*np.cos(np.deg2rad(v3))*east + np.cos(angle)*north)
    xaxis = np.cross(tangent, centre)
    xaxis /= np.linalg.norm(xaxis)
    return centre, xaxis, np.cross(centre, xaxis)


def field_angles(exposure, ra, dec):
    """Project ICRS coordinates onto the GDPS tangent plane in degrees."""
    p = exposure.pointing
    # RomanCal 1.0.x already de-aberrated the V1 attitude.
    scale = 1. if str(exposure.cal_version).startswith("1.0.") else exposure.va_scale
    if scale is None or not np.isfinite(scale) or scale <= 0:
        raise ValueError("GDPS needs a positive L2 velocity_aberration.scale_factor.")
    try:
        if str(p["target_aperture"]).upper() == "WFI_CEN":
            basis = _basis(p["target_ra"], p["target_dec"], p["pa_aperture"])
        else:
            basis = _boresight_basis(p, scale)
    except (KeyError, TypeError) as exc:
        raise ValueError("GDPS needs L2 pointing metadata for WFI_CEN or the V1 attitude.") from exc
    if not np.all(np.isfinite(basis)):
        raise ValueError("Nonfinite GDPS pointing metadata.")
    a, d = np.deg2rad(np.broadcast_arrays(ra, dec))
    sky = np.array([np.cos(d)*np.cos(a), np.cos(d)*np.sin(a), np.sin(d)])
    z, x, y = np.einsum("ij,j...->i...", basis, sky)
    z = np.where(z > 0, z, np.nan)
    return np.rad2deg(x/z)/scale, np.rad2deg(y/z)/scale


class ChipDistortion:
    """Forward and inverse normalized SCA polynomials in the GDPS pixel frame."""

    def __init__(self, detector):
        self.size = np.array([detector["naxis1"], detector["naxis2"]])
        self.centre = np.array([detector["crpix1"], detector["crpix2"]])
        self.coefficients = {}
        for sca, entry in detector["chip_distortion"].items():
            for inverse, suffix in [(False, ""), (True, "_inv")]:
                try:
                    c = np.array([entry[f"{axis}dist{suffix}_ij_coeff"] for axis in "xy"], float)
                except KeyError as exc:
                    raise ValueError(f"Incomplete GDPS distortion for SCA {sca}.") from exc
                if c.ndim != 3 or not np.isfinite(c).all():
                    raise ValueError(f"Invalid GDPS distortion for SCA {sca}.")
                self.coefficients[int(sca), inverse] = c

    def valid(self, x, y):
        """The GDPS 1000-pixel margin applies separately in each direction."""
        nx, ny = self.size
        return (x > -1000) & (x < nx + 1000) & (y > -1000) & (y < ny + 1000)

    def transform(self, sca, x, y, *, inverse=False):
        """Return NaN outside the fitted domain."""
        if (sca, inverse) not in self.coefficients:
            raise ValueError(f"Missing GDPS distortion for SCA {sca}.")
        nx, ny = self.size
        cx, cy = self.centre
        valid = self.valid(x, y)
        u = np.where(valid, (x - cx)/nx, np.nan)
        v = np.where(valid, (y - cy)/ny, np.nan)
        a, b = self.coefficients[sca, inverse]
        return cx + nx * polyval2d(u, v, a), cy + ny * polyval2d(u, v, b)
