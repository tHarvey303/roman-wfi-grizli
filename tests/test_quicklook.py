"""Verify subpixel rectification directly on detector cutouts."""

from types import SimpleNamespace
import unittest

import numpy as np
from scipy.special import ndtr

from roman_wfi_grizli.quicklook import stack_cutouts


def exposure(hdus, index, science, trace, edges, *, axis="y", error=1., origin=0):
    values = np.asarray(science, float)
    cross = "x" if axis == "y" else "y"
    data = {cross: np.asarray(trace), "background": np.zeros(values.shape[1])}
    hdus["SPECTRUM", index] = SimpleNamespace(header={"DISPAXIS": axis}, data=data)
    pixels = np.arange(len(values))[:, None] + origin
    for key, array in {f"DETECTOR_{cross.upper()}": pixels, "SCIENCE": values,
                       "VALID": True, "ERROR": error, "CONTAMINATION": 0.}.items():
        hdus[key, index] = SimpleNamespace(data=np.broadcast_to(array, values.shape).copy())
    edges = np.asarray(edges, float)
    return SimpleNamespace(wave=(edges[:-1] + edges[1:])/2, lo=edges[:-1], hi=edges[1:])


class QuicklookTests(unittest.TestCase):
    def test_fractional_offsets_both_axes(self):
        cutout = np.zeros((5, 2))
        cutout[2] = 1.
        for axis in ("x", "y"):
            hdus = {}
            t = exposure(hdus, 1, cutout, [2.25, 1.75], [.5, 1.5, 2.5], axis=axis, error=1 + 9*cutout)
            image = stack_cutouts(hdus, [t], [.5, 1.5, 2.5], [-1.5, -.5, .5, 1.5])
            # The different noise in the bright pixel must not move its light.
            np.testing.assert_allclose(image, [[.25, 0], [.75, .75], [0, .25]])

    def test_trace_crossing_detector_rows(self):
        trace = np.linspace(20., 25., 501)
        origin = np.floor(trace + .5) - 8
        x = origin + np.arange(17)[:, None] - trace
        profile = ndtr(x + .5) - ndtr(x - .5)
        original = profile.copy()
        edges = np.arange(len(trace) + 1.)
        hdus = {}
        t = exposure(hdus, 1, profile, trace, edges, origin=origin)
        cross = np.linspace(-7.5, 7.5, 76)
        image = stack_cutouts(hdus, [t], edges, cross)
        centers = (cross[1:] + cross[:-1])/2
        np.testing.assert_allclose(image.sum(axis=0)/5, 1., atol=1e-10)
        np.testing.assert_allclose(centers @ image / image.sum(axis=0), 0., atol=1e-8)
        np.testing.assert_equal(hdus["SCIENCE", 1].data, original)

    def test_nonuniform_wavelength_bins_and_gaps(self):
        hdus = {}
        t = exposure(hdus, 1, [[3, 11, 5]], [0, 0, 0], [1, 2, 5, 9], error=[[1., 5., 1.]])
        hdus["SPECTRUM", 1].data["background"][:] = 1.
        hdus["CONTAMINATION", 1].data[:] = 2.
        # 25% of the first display bin comes from the first input column.
        grid = [1, 5, 7, 9, 10]
        data, model = stack_cutouts(hdus, [t], grid, [-.5, .5], return_components=True)
        np.testing.assert_allclose(data, [[8., 4., 4., np.nan]])
        np.testing.assert_allclose(model, [[2., 2., 2., np.nan]])
        hdus["VALID", 1].data[0, 1] = False
        image = stack_cutouts(hdus, [t], grid, [-.5, .5])
        np.testing.assert_allclose(image, [[np.nan, 2., 2., np.nan]])

    def test_variance_after_rectification(self):
        hdus = {}
        a = exposure(hdus, 1, [[1., 3.], [1., 3.]], [.5, .5], [0, 1, 2])
        b = exposure(hdus, 2, [[7.]], [0.], [0, 2])
        # A averages four independent pixels, so has variance 1/4 versus B's 1.
        image = stack_cutouts(hdus, [a, b], [0, 2], [-.5, .5])
        np.testing.assert_allclose(image, [[3.]])
        hdus["ERROR", 2].data[0, 0] = 0.
        np.testing.assert_allclose(stack_cutouts(hdus, [a, b], [0, 2], [-.5, .5]), [[2.]])
        hdus["SCIENCE", 1].data[:] = np.nan
        self.assertTrue(np.isnan(stack_cutouts(hdus, [a, b], [0, 2], [-.5, .5])).all())
