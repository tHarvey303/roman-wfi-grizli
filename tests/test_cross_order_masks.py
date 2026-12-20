"""G150 target protection in native detector coordinates."""
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from roman_wfi_grizli import cross_orders
from roman_wfi_grizli.cross_order_masks import target_mask
from roman_wfi_grizli.products import Exposure
from roman_wfi_grizli.roman_trace import Trace


SKY = (264.403222, 72.9627402)


def exposure(shape=(4088, 4088)):
    # Same pointing as the upstream GDPS beam vectors in test_gdps.
    pointing = dict(target_aperture="WFI_CEN", target_ra=263.87988640963897,
                    target_dec=73.05910336951966, pa_aperture=175.50000511744668)
    data = np.broadcast_to(0., shape)
    return Exposure(Path("sample.asdf"), "G150", "WFI04", data, data, data,
                    None, None, None, pointing=pointing, va_scale=1.000011719486238)


class TargetMaskTests(unittest.TestCase):
    def test_inflight_trace_and_endcaps(self):
        mask = target_mask(exposure(), [SKY])
        self.assertEqual(mask.dtype, np.dtype(bool))
        self.assertEqual(mask.shape, (4088, 4088))
        # First order runs from (72.20, 2897.73) to (59.25, 3897.43).
        self.assertTrue(mask[2890, 72] and mask[3905, 59])
        self.assertFalse(mask[2889, 72] or mask[3906, 59])
        self.assertTrue(mask[3445, 65])
        self.assertFalse(mask[3445, 74])
        self.assertTrue(mask[2890:3906].any(axis=1).all())
        self.assertFalse(mask[2136, 82])  # zero order

    def test_direct_position_below_detector(self):
        # Program 1014 WFI02. Direct y ≈ -435, red end at (888.11, 94.22).
        exp = exposure()
        exp.detector = "WFI02"
        exp.pointing = dict(target_aperture="WFI03_FULL", ra_v1=15.200665485477199,
                            dec_v1=-71.04577756752127, pa_v3=207.88542648410188)
        exp.va_scale = .9999550869669998
        mask = target_mask(exp, [(14.1513192957426, -70.40196712994907)])
        self.assertTrue(mask[:103].any(axis=1).all())
        self.assertTrue(mask[102, 888])
        self.assertFalse(mask[103:].any())

    def test_multiple_stars_subpixel_centres_and_domain_gaps(self):
        exp = exposure((28, 32))
        model = Mock(wavelength_min=9000., wavelength_max=20000.)
        first = Trace(np.arange(5.), np.full(5, 5.5), np.array([4.5, 10.5, np.nan, 19.5, 23.5]))
        other = Trace(np.arange(2.), np.full(2, 20.25), np.array([6., 20.]))
        model.trace.side_effect = [first, other, other]
        with patch.object(cross_orders, "_reference", return_value=(model, "WFI05", (8., 4.), 0.)):
            mask = target_mask(exp, [(1., 2.), (3., 4.), (3., 4.)], radius=2.5)
        self.assertEqual(model.trace.call_args.args, ("WFI05", 8., 4.))
        self.assertEqual(model.trace.call_args.kwargs["output_detector"], "WFI04")
        self.assertEqual(model.trace.call_args.kwargs["order"], 1)
        y, x = np.indices(mask.shape)
        expected = np.zeros_like(mask)
        for centre, lo, hi in [(5.5, 4.5, 10.5), (5.5, 19.5, 23.5), (20.25, 6., 20.)]:
            expected |= np.hypot(x-centre, y-np.clip(y, lo, hi)) <= 2.5
        np.testing.assert_array_equal(mask, expected)

    def test_invalid_or_missing_target_raises_even_in_list(self):
        exp = exposure((12, 12))
        self.assertFalse(target_mask(exp, []).any())
        with self.assertRaisesRegex(ValueError, "WFI04"):
            target_mask(exp, [SKY])  # Valid GDPS trace, outside the small array.
        for targets in [[(360., 0.)], [(0., -91.)], [(np.nan, 1.)], [(1.,)], [1., 2.], None]:
            with self.subTest(targets=targets), self.assertRaisesRegex(ValueError, "RA"):
                target_mask(exp, targets)
        for radius in [0., -1., np.nan, np.inf, None, True, [2.]]:
            with self.subTest(radius=radius), self.assertRaisesRegex(ValueError, "radius"):
                target_mask(exp, [SKY], radius)
        with self.assertRaisesRegex(ValueError, "12.0, -70.0"):
            target_mask(exposure(), [SKY, (12., -70.)])
        exp.element = "P127"
        with self.assertRaisesRegex(ValueError, "G150"):
            target_mask(exp, [SKY])
