"""Regression tests for the differential bright-star science validation."""
from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from calibration.validate_cross_science import ROWS, Probe, estimator, inject
from roman_wfi_grizli.cross_orders import _Frame
from roman_wfi_grizli.products import Exposure


class ScienceChecks(unittest.TestCase):
    def setUp(self):
        image = np.full((630, 1140), .7, np.float32)
        error = np.full_like(image, .08)
        dq = np.zeros_like(image, dtype=np.uint32)
        self.exp = Exposure(Path("sample.asdf"), "G150", "WFI01", image, error, dq, None, None, None)

    def test_line_and_continuum_with_dq_and_local_background(self):
        for sigma in (1.1, 3.):
            p = Probe("front", 230.3, 240.8, .025, sigma)
            idx, spatial, line = p.profile()
            self.exp.dq[239:243, 230] = 4
            continuum = .065+.02*ROWS/120.
            science = self.exp.science.copy()
            science[idx] += (continuum+4.3*line)[:, None]*spatial
            science[self.exp.dq > 0] = 300.
            spec = p.spectrum(self.exp, science)
            weight, error = estimator(spec.rate_error, line)
            self.assertTrue(np.all(error > 0))
            np.testing.assert_allclose(weight@np.nan_to_num(spec.rate), [.065, 4.3], atol=1.e-6)
            self.assertIsNone(estimator(np.full(len(line), np.inf), line))

    def test_nominal_significance_mask_and_placement(self):
        frame = _Frame(568.4, 288., 541., 1640.)
        image = self.exp.science.copy()
        changed, mask, sites = inject(self.exp, frame)
        self.assertGreater(len(sites), 2)
        np.testing.assert_array_equal(changed.science[~mask], image[~mask])
        np.testing.assert_array_equal(self.exp.science, image)
        for p, row, weights in sites:
            spectrum = p.spectrum(self.exp, changed.science)
            np.testing.assert_allclose(weights@np.nan_to_num(spectrum.rate), 5., atol=2.e-5)
        altered = replace(self.exp, science=2.*image)
        _, mask2, sites2 = inject(altered, frame)
        self.assertEqual([p for p, _, _ in sites], [p for p, _, _ in sites2])
        np.testing.assert_array_equal(mask, mask2)

    def test_compare_rejects_misaligned_probes(self):
        from astropy.table import Table
        from calibration.validate_cross_science import summarize

        frame = _Frame(568.4, 288., 541., 1640.)
        _, _, placed = inject(self.exp, frame)
        data = Table(rows=[r for _, r, _ in placed])
        for kind in ("line", "cont"):
            data[f"open_{kind}_snr"] = data[f"raw_{kind}_snr"]
            data[f"open_{kind}_ratio"] = 1.02
        result = summarize(data, data.copy(), modes=("open",))
        self.assertAlmostEqual(result[2]["line_error50_pct"], 2.)
        with self.assertRaisesRegex(AssertionError, "Probe mismatch"):
            summarize(data, data[::-1], modes=("open",))
        ablation = data.copy()
        ablation["open_line_snr"][0] = -12.5
        result = summarize(data, data.copy(), modes=("open",), unregularized=ablation)
        self.assertEqual(result[2]["model"], "unregularized")
        self.assertEqual(result[2]["line_abs_snr_max"], 12.5)
        self.assertEqual(result[2]["line_below_minus5"], 1)
        with self.assertRaisesRegex(AssertionError, "Probe mismatch"):
            summarize(data, data.copy(), modes=("open",), unregularized=ablation[::-1])
