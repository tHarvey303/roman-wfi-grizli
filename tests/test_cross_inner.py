"""Tests for the asymmetric calibration, displacements and separate background."""
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import cross_order_inner as inner, cross_orders as co, cross_orders_cli
from roman_wfi_grizli.products import Exposure


class InnerTests(unittest.TestCase):
    def test_signed_colour_and_field_dependent_prior(self):
        u, v = np.meshgrid(np.arange(-240., 241., 4.), np.arange(-140., 2700., 4.))
        original = np.full(u.shape, .3, np.float32)

        def project(x=.12, colour=1.1, flux=1.):
            a = original.copy()
            sed = np.ones(6)*flux
            sed[2] *= colour
            used = inner.blend(a, u, v, x, -.07, sed)
            self.assertEqual(used, flux > .36)
            return a

        a = project()
        self.assertTrue(np.all(np.isfinite(a) & (a >= 0.)))
        self.assertGreater(np.max(abs(a-a[:, ::-1])), .01)
        self.assertGreater(np.max(abs(a-project(x=-.12))), .01)
        self.assertGreater(np.max(abs(a-project(colour=.85))), .01)
        np.testing.assert_array_equal(project(flux=.3), original)
        outer = (abs(u) > 200.) | (v < -100.) | (v > 2600.)
        np.testing.assert_array_equal(a[outer], original[outer])
        center = (abs(u) < 60.) & (v > 100.) & (v < 2000.)
        np.testing.assert_allclose(project(flux=2.)[center], 2.*a[center], atol=2.e-6)

    def test_shift_and_residual_filter(self):
        y, x = np.indices((192, 240), dtype=np.float32)
        d = y-.48*x-30.
        a = np.exp(-.5*(d/4.)**2)
        b = np.exp(-.5*((d-3.5)/4.)**2)
        valid = np.ones_like(x, bool)
        valid[:, 32::8] = False
        options = (valid, a, .015, np.ones_like(a), np.full_like(a, 200.))
        delta = inner.register(b, *options)
        self.assertLess(np.linalg.norm(b-a-delta), .35*np.linalg.norm(b-a))
        np.testing.assert_array_equal(delta, inner.register(np.where(valid, b, 300.), *options))
        rate = np.full_like(a, 2.)
        args = (valid, rate, *options[2:])
        vertical = np.broadcast_to(np.sin(x/4.), x.shape)
        np.testing.assert_allclose(inner.oblique(vertical, *args), 0., atol=1.e-6)
        wave = np.sin((x+.4*y)*.68)
        change = inner.oblique(wave, *args)
        self.assertLess(np.linalg.norm(change-wave), .35*np.linalg.norm(wave))
        np.testing.assert_array_equal(change, inner.oblique(np.where(valid, wave, 1.e5), *args))
        self.assertFalse(inner.oblique(wave, ~np.ones_like(valid), *args[1:]).any())

    def test_background_and_sky_protection(self):
        rng = np.random.default_rng(128)
        data = rng.normal(.6, .015, (337, 395)).astype(np.float32)
        exp = Exposure(Path("sample.asdf"), "G150", "WFI01", data, np.ones_like(data),
                       np.zeros_like(data, np.uint32), None, None, None)
        stars = Table(dict(star=["a"], x=[175.], y=[1420.], ra=[265.], dec=[65.],
                           epoch=[2026.8], g_mag=[8.], bp_rp=[.65], j_m=[7.], h_m=[6.7], k_m=[6.4]))
        target = np.zeros_like(data, bool)
        target[:, 223:236] = True
        mask = np.zeros_like(data, bool)
        mask[:16] = True
        opts = dict(mask=mask, protect=[(265., 65.)], catalogue=stars, method="hybrid")
        with patch.object(co, "_candidates", return_value=stars), \
                patch.object(co, "_project", return_value=co._Frame(175., 6., 172., 1356.)), \
                patch.object(co, "_halo_frame", return_value=None), \
                patch.object(co.gdps, "field_angles", return_value=([-.1], [.11])), \
                patch("roman_wfi_grizli.cross_order_masks.target_mask", return_value=target.copy()), \
                patch.object(co, "open_exposure", side_effect=lambda e: nullcontext(e)):
            clean = co.model_cross_orders(exp, **opts)
            sky = co.model_cross_orders(exp, **opts, background=True)
            test = replace(exp, science=np.where(target | mask, 500., data))
            changed = co.model_cross_orders(test, **opts, background=True)
            direct = co.model_cross_orders(test, method="predict", catalogue=stars, background=True)
            ridge = co.model_cross_orders(exp, **opts, residual_star="a", background=True)
            altered = co.model_cross_orders(test, **opts, residual_star="a", background=True)
            with self.assertRaisesRegex(ValueError, "Residual star"):
                co.model_cross_orders(exp, **opts, residual_star="missing")
            with self.assertRaisesRegex(ValueError, "adaptive hybrid"):
                co.model_cross_orders(test, method="predict", catalogue=stars, residual_star="a")
        self.assertIsNone(clean.sky)
        self.assertTrue(clean.stars["used_inner"][0])
        np.testing.assert_array_equal(direct.model, clean.prediction)
        np.testing.assert_array_equal(clean.model, sky.model)
        np.testing.assert_array_equal(clean.cleaned, sky.cleaned)
        np.testing.assert_array_equal(sky.valid, ~(target | mask))
        np.testing.assert_array_equal(changed.model, sky.model)
        np.testing.assert_array_equal(changed.sky, sky.sky)
        np.testing.assert_array_equal(ridge.model, altered.model)
        np.testing.assert_array_equal(ridge.sky, altered.sky)
        np.testing.assert_array_equal(ridge.prediction, clean.prediction)
        self.assertTrue(np.all(abs(ridge.model-clean.model) <= .501*clean.model+1.e-6))
        self.assertTrue(np.all(ridge.model >= 0.))
        self.assertTrue(ridge.stars["used_stack"][0])
        with TemporaryDirectory() as folder:
            filename = Path(folder)/"output.fits"
            sky.write(filename)
            cross_orders_cli.preview(sky, filename.with_suffix(".png"), dpi=30)
            with fits.open(filename, checksum=True) as hdus:
                self.assertEqual(hdus[0].header["INNERRF"], inner.REFERENCE)
                self.assertFalse(hdus["SKY"].header["SKYSUB"])
                np.testing.assert_array_equal(hdus["SKY"].data, sky.sky)
                np.testing.assert_array_equal(hdus["CLEAN"].data, exp.science-hdus[0].data)
            ridge.write(filename, overwrite=True)
            with fits.open(filename, checksum=True) as hdus:
                self.assertEqual(hdus[0].header["STACKID"], "a")
                np.testing.assert_array_equal(hdus["CLEAN"].data, exp.science-hdus[0].data)

    def test_regularization_is_local_and_preserves_a_sharp_front(self):
        y, x = np.indices((192, 180), dtype=np.float32)
        weight = np.zeros_like(y)
        weight[:, :112] = 1.
        rate = 1.+.18*np.cos(y*.55)
        delta = inner.regularize(rate, weight)
        self.assertLess(np.std((rate+delta)[:, :112]), .03)
        np.testing.assert_array_equal(delta[:, 112:], 0.)
        edge = np.where(y < 96, .55, 6.)
        change = inner.regularize(edge, weight)
        np.testing.assert_array_equal(change[94:98], 0.)
        np.testing.assert_array_equal(inner.regularize(rate, weight*0.), 0.)
