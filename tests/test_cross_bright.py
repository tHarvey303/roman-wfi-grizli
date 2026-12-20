"""Regression tests for the extended G150 light around bright stars."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import cross_order_bright as bright, cross_orders as co, gaia
from roman_wfi_grizli.products import Exposure


class BrightTests(unittest.TestCase):
    def test_motion_fallback_only_for_bright_photometric_candidates(self):
        class WCS:
            def __call__(self, x, y, **kwargs):
                return 100.+(x-200.)/32000., (y-200.)/32000.

            def invert(self, ra, dec, **kwargs):
                return (ra-100.)*32000.+200., dec*32000.+200.

        a = np.broadcast_to(0., (400, 400))
        exp = Exposure(Path("motion.asdf"), "G150", "WFI01", a, a, a, WCS(), None, None, "2026-10-22")
        stars = Table(dict(source_id=[1, 2, 3], ra=[100., 100., 100.], dec=[0., 0., 0.],
                           pmra=[np.nan, 0., 0.], pmdec=[9., np.nan, 0.], ref_epoch=[2016.]*3,
                           phot_g_mean_mag=[10., 13., 11.], bp_rp=[.7, .8, .9]))
        strict = gaia._candidates(exp, stars, max_ruwe=None)
        self.assertEqual(list(strict["star"]), ["3"])
        photo = gaia._candidates(exp, stars, max_ruwe=None, photometry=True)
        self.assertEqual(list(photo["star"]), ["1", "3"])
        self.assertEqual(list(photo["pm_missing"]), [True, False])
        self.assertEqual(photo["epoch"][0], 2016.)
        self.assertAlmostEqual(photo["y"][0], 200.)
        self.assertTrue(np.isnan(stars["pmra"][0]))

    def test_extent_and_limits(self):
        frames = {"s": co._Frame(480., 2400., 480., 3750.)}
        table = Table(dict(star=["s"], sed_jy=np.full((1, 6), 2.)))
        shape = (1510, 240)
        field = bright.project(table, frames, shape, 4)
        self.assertTrue(table["used_wide"][0])
        base = np.zeros(shape, np.float32)
        rates = field.extend(base)
        self.assertGreater(rates[160, 148], .01)    # 1760 below the anchor
        self.assertGreater(rates[1350, 148], .01)   # 3000 above
        self.assertTrue(np.all(np.isfinite(rates) & (rates >= 0.)))
        np.testing.assert_array_equal(field.extend(field.rate), field.rate)
        table["sed_jy"][:] = .20
        self.assertIsNone(bright.project(table, frames, shape, 4))
        self.assertFalse(table["used_wide"].any())

    def test_robust_wing_correction(self):
        shape = (180, 240)
        field = bright.WideField(*(np.full(shape, f, np.float32) for f in (.3, 2., 80.)))
        image = np.full(shape, .93, np.float32)
        image[:, 110] = 100.
        image[:, 114:116] = np.nan
        correction = field.correction(image, field.rate, .01, .6)
        np.testing.assert_allclose(correction[64:112, 80:140], .03, atol=.0002)
        image[:] = np.nan
        self.assertFalse(field.correction(image, field.rate, .01, .6).any())

    def test_mask_and_prior_independence_on_partial_cells(self):
        rng = np.random.default_rng(42)
        image = rng.normal(.6, .02, (459, 521)).astype(np.float32)
        exp = Exposure(Path("bright.asdf"), "G150", "WFI01", image, np.ones_like(image),
                       np.zeros_like(image, dtype=np.uint32), None, None, None)
        stars = Table(dict(star=["s"], x=[260.], y=[1520.], ra=[269.9], dec=[65.8],
                           epoch=[2026.8], g_mag=[8.], bp_rp=[.71], j_m=[7.], h_m=[6.5], k_m=[6.4]))
        mask = np.zeros(image.shape, bool)
        mask[:, 278:288] = True
        with patch.object(co, "_candidates", return_value=stars), \
                patch.object(co, "_project", return_value=co._Frame(260., 136., 264., 1486.)), \
                patch.object(co, "_halo_frame", return_value=None), \
                patch.object(co.gdps, "field_angles", return_value=([-.1], [.11])):
            direct = co._model_exposure(exp, stars, 14., True, None, "predict")
            science = replace(exp, science=image+direct.model)
            original = co._model_exposure(science, stars, 14., True, mask, "auto")
            changed = replace(exp, science=np.where(mask, 1.e5, science.science))
            new = co._model_exposure(changed, stars, 14., True, mask, "hybrid")
            blank = co._model_exposure(exp, stars, 14., True, np.ones_like(mask), "hybrid")
        self.assertEqual(original.method, "hybrid")
        self.assertTrue(new.used[0])
        self.assertTrue(np.all(np.isfinite(new.model) & (new.model >= 0.)))
        np.testing.assert_array_equal(new.model, original.model)
        np.testing.assert_array_equal(new.prediction, direct.model)
        np.testing.assert_array_equal(blank.model, direct.model)
        with TemporaryDirectory() as folder:
            path = Path(folder)/"product.fits"
            new.write(path)
            with fits.open(path, checksum=True) as hdus:
                self.assertEqual(hdus[0].header["BRIGHTRF"], bright.REFERENCE)
                self.assertTrue(hdus["STARS"].data["used_wide"][0])
                np.testing.assert_array_equal(hdus["CLEAN"].data, changed.science-new.model)
