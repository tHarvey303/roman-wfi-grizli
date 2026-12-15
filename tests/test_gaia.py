"""Offline checks for Gaia catalogue projection and WFI trace measurements."""

import io
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from astropy.table import Table
from astropy.time import Time
import numpy as np

from roman_wfi_grizli import gaia
from roman_wfi_grizli.products import Exposure
from roman_wfi_grizli.roman_trace import Trace


class WCS:
    """Grid centred just west of RA zero, at declination 60 degrees."""

    def __call__(self, x, y, **kwargs):
        return (359.9999 + (x-500)/18000) % 360, 60 + (y-500)/36000

    def invert(self, ra, dec, **kwargs):
        return ((ra-359.9999+180) % 360 - 180) * 18000 + 500, (dec-60)*36000 + 500

    def get_transform(self, *args):
        return lambda x, y: (x, y)


def frame(element="G150"):
    data = np.zeros((1001, 1001))
    return Exposure(Path("test.asdf"), element, "WFI04", data, np.ones_like(data),
                    np.zeros_like(data, dtype=np.uint32), WCS(), None, None,
                    Time(2026., format="jyear"))


class GaiaTests(TestCase):
    def test_query_and_ra_wrap(self):
        csv = (b"SOURCE_ID,ra,dec,pmra,pmdec,ref_epoch,phot_g_mean_mag,ruwe\n"
               b"1652300002109381504,359.9999,60,100,-50,2016,14,1.05\n"
               b"2,0,60,,,2016,12,1\n3,0,60,0,0,2016,17,2\n4,2,60,0,0,2016,14,1\n")
        with patch.object(gaia, "urlopen", return_value=io.BytesIO(csv)) as request:
            stars = gaia._candidates(frame(), None)
        query = parse_qs(urlsplit(request.call_args.args[0]).query)["QUERY"][0]
        self.assertIn("gaiadr3.gaia_source", query)
        self.assertIn("CIRCLE('ICRS',359.99990000,60.00000000", query)
        self.assertEqual(list(stars["star"]), ["1652300002109381504"])
        np.testing.assert_allclose([stars["x"][0], stars["y"][0]], [510, 495], atol=.001)

    def test_missing_data_and_failed_service(self):
        exp = frame()
        with patch.object(gaia, "urlopen", return_value=io.BytesIO(b"<html>maintenance</html>")):
            with self.assertRaisesRegex(OSError, "Gaia DR3 query failed"):
                gaia._candidates(exp, None)
        with patch.object(gaia, "urlopen") as request:
            with self.assertRaisesRegex(ValueError, "Missing Gaia columns"):
                gaia._candidates(exp, Table({"ra": [0.]}))
            exp.obstime = None
            with self.assertRaisesRegex(ValueError, "exposure time"):
                gaia._candidates(exp, None)
            request.assert_not_called()

    def test_measure_both_dispersion_directions(self):
        class Response:
            def response(self, detector, wave, width):
                return ((wave >= 10100) & (wave <= 13900)) * (wave/14000.)**3.1

        for mode, direction in (("G150", 1), ("P127", -1)):
            with self.subTest(mode=mode):
                exp = frame(mode)
                rows = np.arange(275, 726)
                trace = Trace(12000. + direction*(rows-500)*10., np.full_like(rows, 500.), rows)
                # The template support is rows 310..690. Inject a translated star.
                dx, dy = -12.3, 29
                x = np.arange(exp.science.shape[1])
                exp.science[310+dy:691+dy] = 20*np.exp(-.5*((x-500-dx)/1.05)**2)
                exp.science[:, 525] = 1000
                exp.dq[:, 525] = 1
                if direction < 0:
                    trace = Trace(trace.wavelength[::-1], trace.x[::-1], trace.y[::-1])
                found = gaia._measure(exp, trace, Response())
                self.assertAlmostEqual(found[0], dx, delta=.06)
                self.assertAlmostEqual(found[1], dy, delta=1)
                self.assertGreater(found[2], 7)
                exp.dq[:] = 1
                self.assertIsNone(gaia._measure(exp, trace, Response()))

    def test_plane_consensus_and_minimum(self):
        exp = frame()
        model = gaia._bundled_model(exp.element, "ctx0001")
        xy = np.array([[100, 100], [950, 100], [550, 500], [200, 820], [870, 900], [760, 550.]])
        offsets = xy/70 + [10., -15.]
        offsets[-1] += 60
        np.testing.assert_array_equal(gaia._consensus(exp, model, xy, offsets),
                                      [True, True, True, True, True, False])
        ra, dec = exp.wcs(*xy.T)
        catalog = Table(dict(source_id=np.arange(6), ra=ra, dec=dec, pmra=np.zeros(6),
                             pmdec=np.zeros(6), ref_epoch=[2016.]*6, phot_g_mean_mag=np.arange(10., 16.),
                             ruwe=np.ones(6)))
        with patch.object(gaia, "urlopen") as request, patch.object(gaia, "_measure", return_value=None):
            with self.assertRaisesRegex(ValueError, "consistent Gaia matches"):
                gaia._measure_stars(exp, model, model, catalog)
            request.assert_not_called()
