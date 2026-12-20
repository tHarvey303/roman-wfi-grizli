"""Tests for optional post-subtraction background estimation."""
import unittest

import numpy as np

from roman_wfi_grizli.cross_order_background import estimate


class BackgroundTests(unittest.TestCase):
    def test_gradient_and_omitted_regions(self):
        y, x = np.indices((1041, 1159), dtype=np.float32)
        sky = .61 + .036*(x-530.)/530. - .024*(y-500.)/500.
        image = sky + np.random.default_rng(42).normal(0., .035, sky.shape).astype(np.float32)
        image[(x % 197 < 4) & (y > 200)] += 8.
        hidden = (y//128 + 2*(x//128)) % 5 == 1
        before = image.copy()
        surface = estimate(image, ~hidden)
        self.assertEqual(surface.shape, sky.shape)
        self.assertTrue(np.all(np.isfinite(surface)))
        self.assertEqual(surface.dtype, np.float32)
        np.testing.assert_array_equal(image, before)
        error = abs(surface[hidden]-sky[hidden])
        self.assertLess(np.median(error), .004)
        self.assertLess(np.percentile(error, 95), .012)
        image[hidden] = np.nan
        np.testing.assert_array_equal(surface, estimate(image, ~hidden))

    def test_masked_extended_target_and_dq(self):
        raw = np.full((511, 513), .7, np.float32)
        valid = np.ones_like(raw, dtype=bool)
        valid[80:300, 184:380] = False
        raw[~valid] += 1.e4
        raw[220:240] = np.nan
        raw[:, 27:31] = 100.
        np.testing.assert_allclose(estimate(raw, valid), .7, atol=1.e-6)
        np.testing.assert_array_equal(estimate(raw, valid & False), np.zeros_like(raw))
        sparse = np.zeros_like(valid)
        sparse[::32, ::32] = valid[::32, ::32]
        np.testing.assert_allclose(estimate(raw, sparse), .7, atol=1.e-6)

    def test_constant_cutout_and_bad_shapes(self):
        data = np.full((29, 71), -1.5)
        np.testing.assert_array_equal(estimate(data, np.ones_like(data, bool)), data)
        with self.assertRaisesRegex(ValueError, "matching"):
            estimate(data, data.T)
        with self.assertRaisesRegex(ValueError, "matching"):
            estimate(data.ravel(), data.ravel())
