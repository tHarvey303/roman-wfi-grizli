"""Exercise the bundled optical models with a small stand-in for an L2 file."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from roman_wfi_grizli import get_trace


class WCS:
    def invert(self, ra, dec, **kwargs):
        return ra * 10, dec * 100

    def get_transform(self, source, target):
        return lambda x, y: (x, y)


def exposure(element, detector):
    instrument = dict(name="WFI", optical_element=element, detector=detector)
    # Only the shape is available. Querying the WCS needs no pixel data.
    data = SimpleNamespace(shape=(4088, 4088))
    image = dict(data=data, err=data, dq=data, meta=dict(instrument=instrument, wcs=WCS()))
    file = SimpleNamespace(tree={"roman": image})
    return patch("roman_wfi_grizli.products.asdf.open", return_value=nullcontext(file))


class TraceTests(unittest.TestCase):
    def test_bundled_models(self):
        for element, detector, limits, direction in [
            ("GRISM", "WFI04", (9000, 20000), 1),
            ("PRISM", "WFI08", (7500, 18500), -1),
        ]:
            with self.subTest(element=element), exposure(element, detector):
                x, y, wave = get_trace("a_cal.asdf", 100, 20)
                self.assertEqual(x.shape, wave.shape)
                self.assertEqual(y.shape, wave.shape)
                np.testing.assert_array_equal(wave[[0, -1]], limits)
                self.assertTrue(np.all(direction * np.diff(y) > 0))
                with self.assertRaisesRegex(ValueError, "outside"):
                    get_trace("a_cal.asdf", 100, 50)

    def test_registered_line(self):
        with exposure("GRISM", "WFI04"), TemporaryDirectory() as folder:
            stars = Path(folder) / "stars.csv"
            stars.write_text("x,y,dx,dy\n" + "".join(
                f"{x},{y},2,-5\n" for x in (900, 1100) for y in (1900, 2100)))
            x, y, wave = get_trace("a_cal.asdf", 100, 20, wavelength=[15000],
                                   registration_stars=stars)
            np.testing.assert_allclose([x, y, wave], [[926.53248642], [1893.62150521], [15000]])
