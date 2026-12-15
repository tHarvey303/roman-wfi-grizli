"""Offline checks for the experimental P127 reference in the checkout."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import yaml

from calibration import prism_quadratic as prism


class PrismQuadraticTest(unittest.TestCase):
    def test_one_based_source_coordinates_and_constant_translation(self):
        overlay = yaml.safe_load(prism.PROPOSAL.read_bytes())["roman"]
        blocks = overlay["optical_model"]["trace_corrections"]["1"]
        x = np.array([0., 2043.5, 808.25, 4087.])
        y = np.array([3057., 2043.5, 409.125, 0.])
        u, v = (x + 1 - 2044.5)/2044., (y + 1 - 2044.5)/2044.
        wave = [7500., 12000., 18500.]
        for sca in range(1, 19):
            with self.subTest(sca=sca):
                ground = prism.MODEL.trace(sca, x, y, wavelength=wave)
                result = prism.trace(f"WFI{sca:02d}", x, y, wavelength=wave, pointing=(.7, -1.3))
                np.testing.assert_array_equal(result.wavelength, wave)
                for axis, shift in (("x", .7), ("y", -1.3)):
                    a, b, c, d, e, f = blocks[sca][f"d{axis}_pix"]
                    delta = a + b*u + c*v + d*u**2 + e*u*v + f*v**2 + shift
                    expected = getattr(ground, axis) + delta[:, None]
                    np.testing.assert_allclose(getattr(result, axis), expected, atol=1e-10, rtol=0)

    def test_single_source_and_invalid_inputs(self):
        x, y = 2043.5, 2043.5
        np.testing.assert_allclose(prism.offsets("WFI01", x, y), [-27.23522327, .80017353])
        self.assertEqual(prism.trace(18, x, y, wavelength=[12000]).x.shape, (1,))
        for detector, sx, sy in [(0, x, y), (19, x, y), (1, np.nan, y), (1, x, 4087.5)]:
            with self.assertRaises(ValueError):
                prism.offsets(detector, sx, sy)
        with self.assertRaises(ValueError):
            prism.trace(1, x, y, pointing=[2.5])

    def test_mismatched_overlay(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "incompatible.yaml"
            original = prism.PROPOSAL.read_text()
            for key, bad in [(prism.MODEL.sha256, "other"), ("undispersed_sca", "trace_sample"),
                             ("u*v", "v*u"), ("18:", "21:")]:
                path.write_text(original.replace(key, bad))
                with self.assertRaises(ValueError):
                    prism.load_coefficients(path)
