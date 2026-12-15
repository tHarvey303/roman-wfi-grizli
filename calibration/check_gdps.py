"""Numerically compare the installed package with a separate GDPS checkout."""

from hashlib import sha256
from importlib.resources import files
from types import SimpleNamespace

import numpy as np
from roman_gdps_optical_model import RomanOpticalModel, sky_to_field, wfi_cen_pointing

from roman_wfi_grizli import gdps
from roman_wfi_grizli.roman_trace import _bundled_model


def check_pointing():
    """Include RA wrap, non-unit velocity aberration and an off-centre aperture."""
    sky = (np.array([359.99, .03, .12]), np.array([73.015, 72.87, 73.1]))
    for aperture in ("WFI_CEN", "WFI11_FULL"):
        p = dict(target_aperture=aperture, target_ra=.01, target_dec=73., pa_aperture=175.,
                 ra_v1=.12, dec_v1=72.45, pa_v3=231.)
        exp = SimpleNamespace(pointing=p, va_scale=1.000083, cal_version="1.2.0")
        centre = p if aperture == "WFI_CEN" else wfi_cen_pointing(
            p["ra_v1"], p["dec_v1"], p["pa_v3"], exp.va_scale)
        expected = sky_to_field(*sky, centre["target_ra"], centre["target_dec"],
                                centre["pa_aperture"], exp.va_scale)
        np.testing.assert_allclose(gdps.field_angles(exp, *sky), expected, atol=1e-12, rtol=0)


def check_traces():
    config = files("roman_gdps_optical_model") / "config"
    model = _bundled_model("G150")
    for name, local in [(gdps.OPTMODEL, model.path), (gdps.ABSFLUX, gdps.ABSFLUX_PATH)]:
        if sha256((config / name).read_bytes()).digest() != sha256(local.read_bytes()).digest():
            raise ValueError(f"{name} differs from the upstream calibration")
    ref = RomanOpticalModel(config / gdps.OPTMODEL)
    ref.wl_grid = np.unique(np.r_[np.linspace(.9, 2., 101), 1.504, 1.5207])
    x, y = np.meshgrid([0., 1023.25, 2043.5, 3064.75, 4087.],
                       [0., 1023.25, 2043.5, 3064.75, 4087.])
    for order in model.orders:
        maximum = np.zeros(2)
        count = masked = 0
        for sca in range(1, 19):
            fpa = ref.coords.convert_sca_to_fpa(x.ravel(), y.ravel(), sca)
            direct = model.field_to_sca(sca, *fpa)
            actual = model.trace(sca, *direct, wavelength=ref.wl_grid*1e4, order=order)
            answers = ref.get_beam_trace(*fpa, sca=sca, order=str(order))
            for i, (axis, values) in enumerate(zip("xy", (actual.x, actual.y))):
                expected = np.vstack([beam[f"trace_sca_{axis}"] for beam in answers])
                np.testing.assert_allclose(values, expected, rtol=0, atol=1.e-8, equal_nan=True)
                maximum[i] = max(maximum[i], np.nanmax(abs(values - expected)))
            count += actual.x.size
            masked += np.isnan(actual.x).sum()
        print(f"Order {order}: {count} samples, {masked} masked, max |dx|, |dy| {maximum} px")


if __name__ == "__main__":
    check_pointing()
    check_traces()
