"""Offline empirical wing, rejection, masks and FITS interchange tests."""

from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import cross_orders as co, extract_wfi, gaia, model_cross_orders
from roman_wfi_grizli.products import Exposure


class CrossOrderTests(unittest.TestCase):
    def setUp(self):
        self.frame = co._Frame(860., 230., 890., 1590.)
        region = np.s_[0:580, 0:440]
        self.u, self.v = co._grid(region, self.frame)
        self.wing = co._sample(co._templates()[0], self.u, self.v)
        self.noise = np.random.default_rng(133).normal(0., .018, self.u.shape)

    def test_alignment_and_recovery(self):
        params = np.array([4., -6., 3., 1., -2., 2.])
        for part in (0, 1):
            wing = co._sample(co._templates()[0], *co._warp(self.u, self.v, part, params))
            image = .52 + .04*self.u/600. + .13*wing + self.noise
            image[:, 64:66] += 12.  # bright, narrow unrelated source
            image[:, 100:120] = np.nan
            fit = co._fit(image, self.u, self.v, part, .018)
            self.assertTrue(fit.accepted)
            self.assertAlmostEqual(fit.amplitude, .13, delta=.02)
            self.assertLess(fit.fraction, .3)
            self.assertGreater(fit.contrast, 8.)
            self.assertLess(np.linalg.norm(params[:2]-fit.parameters[:2]), 5.)

    def test_conservative_empty_and_spectral_controls(self):
        for image in (.55+self.noise, .55+.0001*self.u + self.noise):
            image[:, ::19] += 4.
            model, diagnostics = co._solve(image, {"blank": self.frame}, True)
            np.testing.assert_array_equal(model, 0.)
            self.assertTrue(all(f is None or not f.accepted for f in diagnostics.values()))
        image = np.full_like(self.noise, np.nan)
        for stars in ({}, {"a": self.frame}):
            model, _ = co._solve(image, stars, True)
            np.testing.assert_array_equal(model, 0.)

    def test_local_fit_and_throughput(self):
        truth = .14*self.wing*co._ramp(abs(self.u), 18., 68.)
        image = .6+truth+self.noise
        model, _ = co._solve(image, {"a": self.frame}, True)
        self.assertTrue(np.all(np.isfinite(model) & (model >= 0.)))
        self.assertEqual(model[abs(self.u)<18].max(), 0.)
        test = (truth > .08) & (abs(self.u) > 85)
        self.assertLess(np.median(abs(model[test]-truth[test])), .015)
        source = image.copy()
        source[:, 135] += .8
        after, _ = co._solve(source, {"a": self.frame}, True)
        self.assertLess(np.percentile(abs(after[:, 135]-model[:, 135]), 95), .01)

    def test_blocks_and_mask(self):
        data = np.arange(64.).reshape(8, 8)
        valid = np.ones_like(data, bool)
        valid[0:4, 0:3] = False
        valid[7, 7] = False
        data[7, 7] = 9000.
        binned = co._blocks(data, valid)
        self.assertTrue(np.isnan(binned[0, 0]))
        self.assertEqual(binned[1, 1], np.median(data[4:, 4:].ravel()[:-1]))
        np.testing.assert_allclose(co._render(np.full((2, 2), 5.), data.shape), 5.)

    def test_gaia_margin_and_bright_binaries(self):
        class WCS:
            def __call__(self, x, y, **kwargs):
                return 100.+(x-500)/32000, (y-500)/32000

            def invert(self, ra, dec, **kwargs):
                return (ra-100.)*32000+500, dec*32000+500

        table = Table(dict(source_id=[1, 2, 3], ra=[100.]*3, dec=[0., .04, 0.],
                           pmra=[0.]*3, pmdec=[0.]*3, ref_epoch=[2016.]*3,
                           phot_g_mean_mag=[12., 10., 15.], ruwe=[1., np.nan, 2.]))
        image = np.zeros((1000, 1000))
        exp = Exposure(Path("test.asdf"), "G150", "WFI01", image, image, image,
                       WCS(), None, None, "2026-10-22")
        self.assertEqual(list(gaia._candidates(exp, table)["star"]), ["1"])
        stars = gaia._candidates(exp, table, margin=2200, max_mag=14., max_ruwe=None)
        self.assertEqual(list(stars["star"]), ["2", "1"])
        self.assertGreater(stars["y"][0], 1000.)

    def test_wfi01_bow_from_off_detector_star(self):
        # Program 1033 WFI01 pointing and propagated position of the bright
        # Gaia star above the top edge of the detector, without the L2 file.
        data = np.broadcast_to(0., (4088, 4088))
        pointing = dict(target_aperture="WFI_CEN", target_ra=269.6190016828714,
                        target_dec=65.97103846253633, pa_aperture=179.75471880756123)
        exp = Exposure(Path("wfi01.asdf"), "G150", "WFI01", data, data, data,
                       None, None, None, pointing=pointing, va_scale=.9999993579949701)
        frame = co._project(exp, 269.92750905325204, 65.85789586653897)
        self.assertIsNotNone(frame)
        np.testing.assert_allclose([frame.x0, frame.y0], [3876.42, 3190.59], atol=.02)
        self.assertTrue(exp.on_detector(frame.x0, frame.y0))
        self.assertFalse(exp.on_detector(frame.x1, frame.y1))

    def test_fits_roundtrip_and_exposure_guard(self):
        with TemporaryDirectory() as folder:
            stem = Path(folder)
            shape = (96, 120)
            data = self.noise[:96, :120].astype(np.float32)
            dq = np.zeros(shape, np.uint32)
            dq[1, 2] = 1
            exp = Exposure(stem/"input.asdf", "G150", "WFI01", data, np.ones_like(data),
                           dq, None, None, None)
            empty = Table(names=("star", "ra", "dec", "x", "y", "g_mag", "epoch"),
                          dtype=("U20", float, float, float, float, float, float))
            mask = np.zeros(shape, bool)
            mask[:, 4] = True
            with patch.object(co, "open_exposure", return_value=nullcontext(exp)), \
                    patch.object(co, "_candidates", return_value=empty):
                result = model_cross_orders(exp.path, mask=mask)
                with self.assertRaisesRegex(ValueError, "mask"):
                    model_cross_orders(exp.path, mask=np.zeros(5))
                exp.element = "P127"
                with self.assertRaisesRegex(ValueError, "G150"):
                    model_cross_orders(exp.path)
                exp.element = "G150"
            self.assertFalse(result.valid[1, 2])
            self.assertFalse(result.valid[:, 4].any())
            self.assertEqual(len(result.stars), 0)
            np.testing.assert_equal(result.cleaned, data)
            output = stem/"cross.fits"
            result.write(output)
            with self.assertRaisesRegex(ValueError, "input exposure"):
                result.write(exp.path, overwrite=True)
            np.testing.assert_equal(extract_wfi._contamination(output, exp), 0.)
            with fits.open(output, checksum=True) as hdus:
                self.assertEqual(hdus[0].header["BUNIT"], "DN/s")
                self.assertEqual(len(hdus["STARS"].data), 0)
                np.testing.assert_equal(hdus["CLEAN"].data, data)
                np.testing.assert_equal(hdus["VALID"].data, result.valid)
            exp.path = stem/"another.asdf"
            with self.assertRaisesRegex(ValueError, "different exposure"):
                extract_wfi._contamination(output, exp)
