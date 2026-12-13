"""Known-flux scenes for the joint detector fit."""
import unittest

import numpy as np
from scipy.special import ndtr

from roman_wfi_grizli import Component, extract_components
from roman_wfi_grizli.components import moffat_profile
from roman_wfi_grizli.extraction import extract
from roman_wfi_grizli.roman_trace import Trace


def gaussian(delta, sigma=1.):
    return ndtr((delta+.5)/sigma) - ndtr((delta-.5)/sigma)


def component(x, start=0, stop=24, base=12500., reverse=False, horizontal=False, **kwargs):
    along = np.arange(start, stop, dtype=float)
    wave = base + 10*along
    if reverse:
        along = along[::-1]
    cross = np.full_like(along, x)
    xy = (along, cross) if horizontal else (cross, along)
    return Component(Trace(wave, *xy), **kwargs)


class JointTests(unittest.TestCase):
    def test_sky_contaminants_and_marginal_covariance(self):
        y, x = np.indices((24, 40))
        target = gaussian(x-17.5)
        bright = gaussian(x-19.8, 1.15)
        wing = moffat_profile(x-25.3, 3.2, 1.8)
        wing[(y <= 5) | (y >= 19)] = 0.
        fixed = .01*x
        other = bright*(2 + 12*(y == 10)) + 6*wing + fixed
        data = (3 + .1*y)*target + other + .4
        err = .1 + .003*x + .002*y
        dq = np.zeros_like(y, dtype=np.uint32)
        dq[:, 18] = 4
        data[:, 18] = 9999.
        sources = {"main": component(17.5), "bright": component(19.8, sigma=1.15, base=12600.),
                   "wing": component(25.3, 5, 20, fwhm=3.2, beta=1.8)}
        joint = extract_components(data, err, sources, dq=dq, contamination=fixed)
        a, b, c = joint.spectra.values()
        np.testing.assert_allclose(a.rate, 3 + .1*a.y)
        np.testing.assert_allclose(b.rate, 2 + 12*(b.y == 10))
        np.testing.assert_allclose(c.rate, 6.)
        np.testing.assert_allclose(a.background, .4)
        np.testing.assert_allclose(b.wavelength - a.wavelength, 100.)
        self.assertTrue(np.all(np.isnan(a.contamination[~a.valid])))
        np.testing.assert_allclose(a.contamination[a.valid],
                                   other[a.detector_y[a.valid], a.detector_x[a.valid]], atol=1e-12)

        # Check against an independent inverse of the normal matrix.
        keep = (dq[10] == 0) & (x[10] >= 5) & (x[10] <= 38)
        design = np.array([target[10], bright[10], wing[10], np.ones(40)]).T[keep]
        weighted = design / err[10, keep, None]
        expected = np.linalg.inv(weighted.T @ weighted)
        k = np.flatnonzero(joint.bins == 10)[0]
        np.testing.assert_allclose(joint.covariance[k], expected[:3, :3])
        self.assertLess(joint.covariance[k, 0, 1], 0.)
        np.testing.assert_allclose(a.rate_error[a.y == 10]**2, expected[0, 0])
        np.testing.assert_allclose(a.background_error[a.y == 10]**2, expected[3, 3])
        self.assertTrue(np.isnan(joint.covariance[0, 2]).all())
        self.assertTrue(np.isfinite(joint.covariance[0, :2, :2]).all())

    def test_reversed_prism_and_transpose(self):
        y, x = np.indices((24, 32))
        signal = (1+y)*gaussian(x-11.) + 5*gaussian(x-13.5)
        for horizontal in (False, True):
            objects = {k: component(pos, reverse=True, horizontal=horizontal)
                       for k, pos in (("x", 11.), ("y", 13.5))}
            data = signal.T if horizontal else signal
            err = .1 + .003*(y.T if horizontal else y)
            joint = extract_components(data, err, objects, fit_background=False)
            t = joint.spectra["x"]
            self.assertEqual(t.dispersion_axis, "x" if horizontal else "y")
            along = t.x if horizontal else t.y
            self.assertTrue((np.diff(along) < 0).all())
            self.assertTrue((np.diff(t.wavelength) > 0).all())
            np.testing.assert_allclose(t.rate, 1+along)
            np.testing.assert_allclose(t.rate_error**2, joint.covariance[along-joint.bins[0], 0, 0])
            np.testing.assert_allclose(t.background, 0.)

    def test_unidentifiable_blend_and_masked_row(self):
        y, x = np.indices((24, 32))
        data = 8*gaussian(x-10.) + 2*gaussian(x-17.) + .3
        data[8] = np.nan
        for offset in (0., .05):
            sources = {"a": component(10.), "b": component(10.+offset), "c": component(17.)}
            j = extract_components(data, np.ones_like(data), sources)
            self.assertTrue(np.isnan(j.spectra["a"].rate).all())
            self.assertTrue(np.isnan(j.covariance[:, 1, :]).all())
            c = j.spectra["c"]
            np.testing.assert_allclose(c.rate[c.y != 8], 2.)
            self.assertTrue(np.isnan(c.rate[c.y == 8]).all())

    def test_masked_only_neighbor_keeps_single_target(self):
        y, x = np.indices((24, 32))
        data = 2*gaussian(x-12.) + .3
        dq = (x == 18).astype(np.uint32)
        neighbor = ((y == 8) & (x == 18)).astype(float)
        t = extract(data, np.ones_like(data), component(12.).trace, dq=dq, neighbor_profile=neighbor)
        np.testing.assert_allclose(t.rate, 2.)
        self.assertTrue(np.isnan(t.neighbor_rate).all())

    def test_profiles_and_axes(self):
        with self.assertRaises(ValueError):
            component(1., sigma=1., fwhm=3., beta=2.)
        with self.assertRaises(ValueError):
            component(1., fwhm=3., beta=.5)
        im = np.ones((24, 32))
        with self.assertRaisesRegex(ValueError, "same detector axis"):
            extract_components(im, im, {"a": component(10.), "b": component(10., horizontal=True)})
