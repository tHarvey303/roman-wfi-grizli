"""Exercise the bundled optical models with a small stand-in for an L2 file."""
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from astropy.table import Table

from roman_wfi_grizli import find_contaminants, get_trace, get_trace_offset
from roman_wfi_grizli.contaminants import _intervals
from roman_wfi_grizli.roman_trace import _bundled_model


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
                model = "ctx0001" if element == "GRISM" else None
                x, y, wave = get_trace("a_cal.asdf", 100, 20, optmodel=model)
                self.assertEqual(x.shape, wave.shape)
                self.assertEqual(y.shape, wave.shape)
                np.testing.assert_array_equal(wave[[0, -1]], limits)
                self.assertTrue(np.all(direction * np.diff(y) > 0))
                with self.assertRaisesRegex(ValueError, "outside"):
                    get_trace("a_cal.asdf", 100, 50, optmodel=model)

    def test_registered_line(self):
        with exposure("GRISM", "WFI04"), TemporaryDirectory() as folder:
            stars = Path(folder) / "stars.csv"
            stars.write_text("x,y,dx,dy\n" + "".join(
                f"{x},{y},2,-5\n" for x in (900, 1100) for y in (1900, 2100)))
            x, y, wave = get_trace("a_cal.asdf", 100, 20, wavelength=[15000],
                                   optmodel="ctx0001", registration_stars=stars)
            np.testing.assert_allclose([x, y, wave], [[926.53248642], [1893.62150521], [15000]])
            np.testing.assert_allclose(get_trace_offset("a_cal.asdf", 100, 20, optmodel="ctx0001",
                                                        registration_stars=stars), [2., -5.])

    def test_target_offset_is_the_applied_plane_at_the_direct_position(self):
        x = np.array([750, 750, 1150, 1150, 975])
        y = np.array([1800, 2200, 1800, 2200, 1950])
        stars = Table(dict(x=x, y=y, dx=(x-900)/80., dy=(y-2100)/40.,
                           accepted=[True, True, True, True, False]))
        stars["dy"][-1] = 100.
        with exposure("PRISM", "WFI01"):
            target = ("a_cal.asdf", 100., 20.)  # direct position (1000, 2000)
            raw_x, raw_y, raw_wave, zero = get_trace(*target, return_offset=True)
            self.assertEqual(zero, (0., 0.))
            dx, dy = get_trace_offset(*target, registration_stars=stars)
            np.testing.assert_allclose([dx, dy], [1.25, -2.5])
            tx, ty, wave, shift = get_trace(*target, registration_stars=stars, return_offset=True)
            self.assertEqual(shift, (dx, dy))
            np.testing.assert_array_equal(wave, raw_wave)
            np.testing.assert_allclose(tx - raw_x, dx)
            np.testing.assert_allclose(ty - raw_y, dy)
            with self.assertWarnsRegex(UserWarning, "stellar hull"):
                offset = get_trace_offset("a_cal.asdf", 120., 21.5, registration_stars=stars)
            np.testing.assert_allclose(offset, [3.75, 1.25])
            with self.assertRaisesRegex(ValueError, "registration_stars"):
                get_trace_offset(*target)

    def test_offset_available_when_clipping_removes_all_samples(self):
        stars = Table(dict(x=[900, 1100]*2, y=[1900, 1900, 2100, 2100],
                           dx=[-2000.]*4, dy=[.123456789]*4))
        with exposure("PRISM", "WFI01"):
            _, _, wave, offset = get_trace("a_cal.asdf", 100., 20., registration_stars=stars,
                                            return_offset=True, clip=True)
            self.assertEqual(len(wave), 0)
            np.testing.assert_allclose(offset, [-2000., .123456789], rtol=0., atol=1e-10)

    def test_orders_and_batched_coordinates(self):
        for mode, orders in [("G150", (0, 1, 2)), ("P127", (1,))]:
            model = _bundled_model(mode)
            self.assertEqual(model.orders, orders)
            for order in orders:
                xy = np.array([[0., 0.], [1333.1, 2999.9], [4087., 4087.]])
                batch = model.trace(4, *xy.T, order=order)
                for i, point in enumerate(xy):
                    one = model.trace(4, *point, order=order)
                    np.testing.assert_allclose(batch.x[i], one.x, atol=1e-10, rtol=0)
                    np.testing.assert_allclose(batch.y[i], one.y, atol=1e-10, rtol=0)
        with exposure("GRISM", "WFI04"):
            for order in (0, 2):
                x, y, w = get_trace("a.asdf", 100, 20, optmodel="ctx0001", order=order, wavelength=[13500])
                t = _bundled_model("G150", "ctx0001").trace(4, 1000, 2000, order=order, wavelength=w)
                np.testing.assert_equal([x, y], [t.x, t.y])
            with self.assertRaisesRegex(ValueError, "coefficients"):
                get_trace("a.asdf", 100, 20, optmodel="ctx0001", order=-1)

    def test_partial_coverage(self):
        with exposure("GRISM", "WFI04"):
            with self.assertWarnsRegex(UserWarning, "outside"):
                x, y, w = get_trace("a.asdf", 100, 44, optmodel="ctx0001", clip=True)
            self.assertGreater(len(w), 1)
            self.assertLess(w[-1], 13000)
            self.assertTrue(np.all((y >= -.5) & (y < 4087.5)))
            with self.assertRaisesRegex(ValueError, "outside"):
                get_trace("a.asdf", 100, 44, optmodel="ctx0001", allow_off_detector=False)
            with self.assertRaisesRegex(ValueError, "Nonfinite"):
                get_trace("a.asdf", np.nan, 44, optmodel="ctx0001")

    def test_preview_checks_full_trace_for_off_detector_target(self):
        stars = Table(dict(x=[900, 1100]*2, y=[3500, 3500, 3900, 3900],
                           dx=[2.]*4, dy=[-5.]*4))
        kwargs = dict(optmodel="ctx0001", registration_stars=stars)
        with exposure("GRISM", "WFI04"), self.assertWarnsRegex(UserWarning, "extrapolating the WCS"):
            # Only the blue end lands on the detector.
            shift = get_trace_offset("a.asdf", 100, 44, **kwargs)
            np.testing.assert_allclose(shift, [2., -5.])
            with self.assertRaisesRegex(ValueError, "outside"):
                get_trace_offset("a.asdf", 100, 44, allow_off_detector=False, **kwargs)
            with self.assertRaisesRegex(ValueError, "Target and trace"):
                get_trace_offset("a.asdf", 100, 50, **kwargs)

    def test_catalogue_orders_and_target_exclusion(self):
        # The 13500 Å positions of these three orders intersect the
        # target at 15207 Å. One direct position is above the detector.
        cat = dict(ID=["target", "zero", "one", "two", "far"],
                   RA=[100, 98.63533814, 99.86858426, 101.19076476, 80],
                   DEC=[39, 52.35715636, 40.5568879, 28.7421525, 39])
        with exposure("GRISM", "WFI04"):
            hits = find_contaminants("a.asdf", 100, 39, cat, optmodel="ctx0001", padding=2)
            self.assertEqual(set(hits["id"]), {"zero", "one", "two", "target"})
            # A different order of the target itself is a genuine overlap.
            self.assertEqual(list(hits[hits["id"] == "target"]["order"]), [2])
            for order, name in enumerate(("zero", "one", "two")):
                hit = hits[hits["id"] == name][0]
                self.assertEqual(hit["order"], order)
                self.assertEqual(hit["off_detector"], order == 0)
                self.assertLess(hit["min_sep_px"], .1)
                self.assertTrue(hit["wave_lo"] < 15207 < hit["wave_hi"])
                self.assertTrue(hit["source_wave_lo"] < 13500 < hit["source_wave_hi"])
            only = find_contaminants("a.asdf", 100, 39, cat, optmodel="ctx0001", orders=[1], padding=2)
            self.assertEqual(list(only["id"]), ["one"])
            self.assertFalse(len(find_contaminants("a.asdf", 100, 39, cat, optmodel="ctx0001",
                                                   orders=[1], padding=2, target_id="one")))
            with self.assertRaisesRegex(ValueError, "padding"):
                find_contaminants("a.asdf", 100, 39, cat, optmodel="ctx0001", padding=-1)

    def test_prism_rows(self):
        cat = [{"name": "B", "ra": 100.02615347, "dec": 19.80070176}]
        with exposure("PRISM", "WFI08"):
            hit = find_contaminants("a.asdf", 100, 20, cat)[0]
            self.assertEqual(hit["order"], 1)
            self.assertLess(hit["row_lo"], hit["row_hi"])
            self.assertTrue(hit["wave_lo"] < 15207 < hit["wave_hi"])
            self.assertTrue(hit["source_wave_lo"] < 13500 < hit["source_wave_hi"])
            with self.assertRaisesRegex(ValueError, "P127"):
                find_contaminants("a.asdf", 100, 20, cat, orders=[2])

    def test_separate_intervals(self):
        rows = np.arange(6)
        target = (rows, np.ones(6), 10+rows, 11+rows)
        source = (rows, np.array([3, 1, 2, 5, 5, 1]), 20+rows, 21+rows)
        self.assertEqual(list(_intervals(target, source, 1)),
                         [(1, 2, 0, 11, 13, 21, 23), (5, 5, 0, 15, 16, 25, 26)])
