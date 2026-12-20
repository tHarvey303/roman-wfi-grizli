"""Offline stellar photometry, detector-independent prediction and residual fits."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.coordinates import SkyCoord
from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import cross_orders as co, gaia
from roman_wfi_grizli import cross_order_response as response
from roman_wfi_grizli.cross_order_sed import continuum, match_twomass
from roman_wfi_grizli.products import Exposure


class PhotometryTests(unittest.TestCase):
    def test_jhk_normalization_and_missing_bands(self):
        f, source = continuum(11., .8, 10., 9.5, 9.4)
        self.assertEqual(source, "JHK")
        np.testing.assert_allclose(f[[2, 4]], [1594.e-4, 1024.*10**(-.4*9.5)])
        self.assertTrue(np.all(f > 0.))
        for colour, j, h, k, tag in [
                (.8, 10., np.nan, 9., "2band"), (.8, np.nan, 9., np.nan, "1band"),
                (np.nan, 10., 9., np.nan, "2band"), (.8, np.nan, np.nan, np.nan, "Gaia")]:
            f, source = continuum(11., colour, j, h, k)
            self.assertEqual(source, tag)
            self.assertTrue(np.all(np.isfinite(f) & (f > 0)))
        self.assertEqual(continuum(10., np.nan)[1], "none")
        np.testing.assert_allclose(continuum(10., 1.)[0]/continuum(12.5, 1.)[0], 10.)

    def test_matching_quality_and_blends(self):
        near = Table(dict(ra=[5., 6., 7., 8.], dec=np.zeros(4), j_m=np.ones(4),
                          h_m=np.ones(4), k_m=np.ones(4), cc_flg=[0, 0, 1, 0],
                          ph_qual=["AAA", "ABC", "AAA", "AAA"]))
        coords = SkyCoord([5., 6., 7., 8., 8.0002], np.zeros(5), unit="deg")
        f = match_twomass(coords, near)
        np.testing.assert_equal(f[0], 1.)
        self.assertTrue(np.isnan(f[1:]).all())
        with self.assertRaisesRegex(ValueError, "2MASS"):
            match_twomass(coords, near["ra", "dec"])

    def test_projection_to_twomass_epoch(self):
        class WCS:
            def __call__(self, x, y, **kwargs):
                return 100.+(x-500)/32000, (y-500)/32000

            def invert(self, ra, dec, **kwargs):
                return (ra-100.)*32000+500, dec*32000+500

        table = Table(dict(source_id=[1], ra=[100.], dec=[0.], pmra=[200.], pmdec=[0.],
                           ref_epoch=[2016.], phot_g_mean_mag=[12.],
                           phot_bp_mean_mag=[13.], phot_rp_mean_mag=[11.5]))
        near = Table(dict(ra=[100.-3.2/3600.], dec=[0.], j_m=[10.], h_m=[9.4], k_m=[9.2]))
        a = np.broadcast_to(0., (1000, 1000))
        exp = Exposure(Path("test.asdf"), "G150", "WFI01", a, a, a,
                       WCS(), None, None, "2026-10-22")
        stars = gaia._candidates(exp, table, max_ruwe=None, photometry=True, twomass=near)
        self.assertAlmostEqual(stars[0]["h_m"], 9.4)
        self.assertAlmostEqual(stars[0]["bp_rp"], 1.5)
        self.assertGreater(stars[0]["ra"], 100.)


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.stars = Table(dict(star=["a"], x=[720.], y=[1520.], ra=[269.92750905], dec=[65.85789587],
                                epoch=[2026.8], g_mag=[10.56], bp_rp=[.71], j_m=[9.627],
                                h_m=[9.444], k_m=[9.367], fx=[-.1257], fy=[.1134]))
        self.frame = co._Frame(719., 220., 708., 1530.)
        self.frames = {"a": self.frame}
        self.shape = (400, 360)

    def test_colour_and_flux_scale(self):
        u, v = co._grid(np.s_[0:400, 0:360], self.frame)
        blue = continuum(10., .35)[0]
        red = continuum(10., 1.7)[0]
        a = response.predict(u, v, -.12, .09, blue)
        b = response.predict(u, v, -.12, .09, red*blue[4]/red[4])
        self.assertTrue(np.all(np.isfinite(a) & (a >= 0.)))
        self.assertGreater(a.max(), .05)
        np.testing.assert_allclose(response.predict(u, v, -.12, .09, 2.*blue), 2.*a)
        self.assertGreater(np.std((a/b.clip(.001))[b > .05]), .02)
        self.assertFalse(a[abs(u) < 18.].any())

    def test_no_pixel_leakage_and_corrected_fits(self):
        prior, _, _ = co._photometric_model(self.stars, self.frames, self.shape)
        raw = .63 + 1.17*prior + np.random.default_rng(42).normal(0., .008, self.shape)
        raw[:, 110] += 18.
        raw[:, 240:252] = np.nan
        fitted, table, prediction = co._photometric_model(self.stars, self.frames, self.shape, raw, True)
        np.testing.assert_equal(prediction, prior)
        self.assertTrue(np.isfinite(table["adjust0"][0]).all())
        good = prior > .06
        self.assertLess(np.median(abs(fitted[good]-1.17*prior[good])), .1*np.median(prior[good]))
        empty = np.full(self.shape, np.nan)
        fitted, table, _ = co._photometric_model(self.stars, self.frames, self.shape, empty, True)
        np.testing.assert_equal(fitted, prior)
        self.assertTrue(np.isnan(table["adjust0"][0]).all())

    def test_public_methods_and_product(self):
        image = np.zeros((640, 960), np.float32)
        pointing = dict(target_aperture="WFI_CEN", target_ra=269.6190016828714,
                        target_dec=65.97103846253633, pa_aperture=179.75471880756123)
        exp = Exposure(Path("test.asdf"), "G150", "WFI01", image, np.ones_like(image),
                       np.zeros_like(image, dtype=np.uint32), None, None, None, pointing=pointing,
                       va_scale=.9999993579949701)
        with patch.object(co, "open_exposure", return_value=nullcontext(exp)), \
                patch.object(co, "_candidates", return_value=self.stars), \
                patch.object(co, "_project", return_value=self.frame):
            with patch.object(co, "_blocks", side_effect=AssertionError("accessed science pixels")):
                direct = co.model_cross_orders(exp.path, method="predict")
            self.assertFalse(direct.adaptive)
            self.assertGreater(direct.model.max(), 0.)
            exp.science = 1.+direct.model
            hybrid = co.model_cross_orders(exp.path)
            self.assertEqual(hybrid.method, "hybrid")
            np.testing.assert_equal(hybrid.prediction, direct.model)
            with TemporaryDirectory() as folder:
                filename = Path(folder)/"model.fits"
                hybrid.write(filename)
                with fits.open(filename, checksum=True) as hdus:
                    self.assertEqual(hdus[0].header["XOMETHOD"], "hybrid")
                    np.testing.assert_equal(hdus["PREDICT"].data, direct.model)
                    np.testing.assert_equal(hdus["CLEAN"].data, exp.science-hybrid.model)
                    self.assertEqual(hdus["STARS"].data["sed_source"][0], "JHK")
            for key in ("bp_rp", "j_m", "h_m", "k_m"):
                self.stars[key][:] = np.nan
            with self.assertRaisesRegex(ValueError, "BP-RP"):
                co.model_cross_orders(exp.path, method="predict")
            self.assertEqual(co.model_cross_orders(exp.path).method, "empirical")
