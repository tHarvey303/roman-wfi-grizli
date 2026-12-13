"""Synthetic tests for the stellar field solution, independent of Roman files."""
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from roman_wfi_grizli import fit_registration
from roman_wfi_grizli.registration import distortion_basis, read_stars


class WCS:
    def get_transform(self, source, target):
        assert (source, target) == ("detector", "v2v3")

        def forward(x, y):
            a, b = x-2043.5, y-2043.5
            # Deliberately change scale, parity and orientation.
            p, q = a + 1.e-5*b*b, b - 2.e-5*a*b
            return 500 + .04*p + .12*q, -300 + .14*p - .03*q
        return forward


class Model:
    reference_wavelength = 14500.

    def trace(self, detector, x, y, wavelength):
        assert detector == "WFI04" and wavelength == [14500.]
        return SimpleNamespace(x=[2*x + .3*y], y=[.1*x - y])


def offset(xy):
    x, y = (xy - 2043.5).T
    p, q = 1.e-5*y*y, -2.e-5*x*y
    return np.column_stack((2*p + .3*q + 3 + x/300, .1*p - q - 8 + y/200))


class RegistrationTests(unittest.TestCase):
    xy = np.array([[180, 680], [470, 3200], [1722, 1456], [3100, 675],
                   [3750, 3500], [1720, 3421], [3910, 2200]], float)

    def test_reference_change_and_residual_plane(self):
        for robust in (False, True):
            reg = fit_registration(Model(), "WFI04", WCS(), self.xy, offset(self.xy), robust=robust)
            point = [2430, 850]
            np.testing.assert_allclose(reg.offset(*point), offset(np.array([point]))[0], atol=1e-8)
            np.testing.assert_allclose(reg.loo_residuals, 0, atol=1e-8)
            self.assertTrue(np.all(reg.plane_rms > 1))
            self.assertFalse(reg.extrapolated(*point))
            self.assertTrue(reg.extrapolated(10, 10))
            self.assertEqual(reg.nearest(*self.xy[0]), 0.)

    def test_diagnostics_equal_independent_refits(self):
        measured = offset(self.xy) + np.random.default_rng(42).normal(size=self.xy.shape)
        full = fit_registration(Model(), "WFI04", WCS(), self.xy, measured)
        for i in range(len(self.xy)):
            other = np.arange(len(self.xy)) != i
            trial = fit_registration(Model(), "WFI04", WCS(), self.xy[other], measured[other])
            expected = measured[i] - trial.offset(*self.xy[i])
            np.testing.assert_allclose(full.loo_residuals[i], expected, atol=1e-10)

    def test_reject_bad_transforms_and_star_geometry(self):
        with self.assertRaisesRegex(ValueError, "GWCS"):
            distortion_basis(None, self.xy)
        for xy in (self.xy[:3], np.vstack([self.xy, self.xy[0]]),
                   np.array([[0, 0], [1, 0], [2, 0], [3, 0]]),
                   np.array([[0, 0], [1, 0], [2, 0], [3, 1]])):
            with self.assertRaises(ValueError):
                fit_registration(Model(), "WFI04", WCS(), xy, offset(xy))

    def test_read_matching_accepted_stars(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder)/"stars.csv"
            e = SimpleNamespace(path=Path("data/b.asdf"), detector="WFI04")
            f.write_text("path,det,star,x,y,dx,dy,blue_dy,accepted\n"
                         "a.asdf,wfi04,A,1,2,3,44,5,True\n"
                         "b.asdf,wfi04,C,1,2,3,44,5,False\n"
                         "/archive/b.asdf,wfi04,B,5,6,7,88,9,True\n")
            xy, shifts = read_stars(f, e, require_file=True)
            np.testing.assert_equal(xy, [[5., 6.]])
            np.testing.assert_equal(shifts, [[7., 9.]])
            f.write_text("x,y,dx,dy_blue,dy_red\n1,2,3,4,8\n")
            np.testing.assert_equal(read_stars(f, e)[1], [[3., 6.]])
            with self.assertRaisesRegex(ValueError, "file or path"):
                read_stars(f, e, require_file=True)
            f.write_text("file,detector,x,y,dx,dy\nb.asdf,WFI10,1,2,3,4\n")
            with self.assertRaisesRegex(ValueError, "wrong detector"):
                read_stars(f, e)
