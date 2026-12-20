"""Regression tests for the G150 halo and narrow front correction."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import cross_order_fronts as fronts, cross_order_halo as halo, cross_orders as co
from roman_wfi_grizli.products import Exposure


class HaloTests(unittest.TestCase):
    def test_wfi01_halo_without_either_bow_anchor(self):
        # Propagated position of Gaia 1441128309978104832 in program 1033.
        image = np.broadcast_to(0., (4088, 4088))
        pointing = dict(target_aperture="WFI_CEN", target_ra=269.6190016828714,
                        target_dec=65.97103846253633, pa_aperture=179.75471880756123)
        exp = Exposure(Path("wfi01.asdf"), "G150", "WFI01", image, image, image,
                       None, None, None, pointing=pointing, va_scale=.9999993579949701)
        ra, dec = 269.8457636583655, 66.04909864599372
        self.assertIsNone(co._project(exp, ra, dec))
        outer = co._halo_frame(exp, ra, dec)
        np.testing.assert_allclose([outer.x2, outer.y2], [2792.15, -428.89], atol=.05)
        self.assertAlmostEqual(outer.x2-outer.y2*outer.slope, 2788., delta=1.)
        stars = Table(dict(star=["s"], x=[2851.27], y=[-1764.66], g_mag=[10.],
                           bp_rp=[1.], j_m=[8.699], h_m=[8.215], k_m=[8.114]))
        model, table, _ = co._photometric_model(stars, {}, (1022, 1022), halos={"s": outer})
        self.assertGreater(model[5, 697], .05)
        self.assertFalse(model[320:].any())
        self.assertFalse(model[:, :400].any())
        self.assertFalse(table["used0"][0] or table["used1"][0])
        self.assertTrue(table["used2"][0])
        small = model[:16, 690:710]
        result = co.CrossOrderResult(small, 1.-small, table, exp.path, exp.detector,
                                     True, 14., np.ones_like(small, bool), "hybrid", small)
        self.assertTrue(result.used[0])
        self.assertFalse(table["used0"][0])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"model.fits"
            result.write(path)
            with fits.open(path, checksum=True) as hdus:
                self.assertEqual(hdus[0].header["HALOREF"], halo.REFERENCE)
                self.assertEqual(hdus[0].header["FRONTPIX"], 2)
                self.assertTrue(hdus["STARS"].data["used2"][0])

    def test_partial_order_and_invalid_projection(self):
        w = np.arange(10000., 20001., 500.)
        z = (w-15000.)*.18
        trace = SimpleNamespace(wavelength=w, x=200.+.01*z, y=-1300.+z)
        trace.x[:-4] = np.nan
        outer = halo.frame(trace, (4088, 4088))
        np.testing.assert_allclose([outer.x2, outer.y2, outer.slope, outer.scale],
                                   [200., -1300., .01, 1.])
        trace.x[:-2] = np.nan
        self.assertIsNone(halo.frame(trace, (4088, 4088)))
        trace.x[:] = 200.
        trace.y *= -1.
        self.assertIsNone(halo.frame(trace, (4088, 4088)))

    def test_halo_gain_against_sloping_sky(self):
        u, v = np.meshgrid(np.arange(-900., 900., 4.), np.arange(-720., 1440., 4.))
        patch = halo.predict(u, v, .52)
        self.assertFalse(patch[v < -685.].any())
        np.testing.assert_allclose(halo.predict(-u, v, 1.04), 2.*patch)
        data = .38+.055*u/500.-.023*v/750.+1.2*patch
        data[abs(u) < 30.] += 100.
        self.assertAlmostEqual(halo.adjust(data, patch, u, v, .01)[0], .2, delta=.025)
        self.assertIsNone(halo.adjust(np.full_like(data, np.nan), patch, u, v, .01))


class FrontTests(unittest.TestCase):
    def test_masked_pixels_and_small_displacement(self):
        y, x = np.indices((320, 320), dtype=np.float32)
        distance = y-.4*x-55.
        prior = .25*np.exp(-.5*(distance/6.)**2)
        truth = .25*np.exp(-.5*((distance-3.)/6.)**2)
        data = truth + .6 + np.random.default_rng(42).normal(0., .01, x.shape).astype(np.float32)
        hidden = (x % 64 >= 16) & (x % 64 < 24)
        fitted = fronts.refine(data, ~hidden, prior, .01)
        data[hidden] = 1000.
        np.testing.assert_array_equal(fronts.refine(data, ~hidden, prior, .01), fitted)
        self.assertTrue(np.all((fitted >= 0.) & (fitted <= 2.*prior)))
        test = hidden & (prior > .03)
        before = np.mean(abs(prior[test]-truth[test]))
        self.assertLess(np.mean(abs(fitted[test]-truth[test])), .5*before)

    def test_fallback_with_no_evidence(self):
        grid = np.ones((89, 113), dtype=np.float32)
        valid = np.zeros_like(grid, bool)
        np.testing.assert_equal(fronts.refine(grid*10., valid, grid, .01), grid)
        np.testing.assert_equal(fronts.refine(grid*10., ~valid, grid, 2.), grid)
