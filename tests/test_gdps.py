"""Offline regression checks against GDPS_optical_model 96ccd629."""

from contextlib import nullcontext, redirect_stdout
from hashlib import sha256
import io
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import asdf
from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import find_contaminants, gdps, get_trace, get_trace_offset, register_field
from roman_wfi_grizli.download import download_references
from roman_wfi_grizli.extract_wfi import main
from roman_wfi_grizli.extraction import _sample_trace
from roman_wfi_grizli.gaia import _measure_candidates
from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.roman_trace import AbsoluteFlux, Trace, _bundled_model


SKY = (264.403222, 72.9627402)
WAVE = [9000., 13000., 15040., 15207., 20000.]


class WCS:
    """Deliberately distinct from the GDPS projection, even at the reference point."""

    def invert(self, ra, dec, **kwargs):
        return 500 + (ra-SKY[0])*10000, 3000 + (dec-SKY[1])*30000

    def __call__(self, x, y, **kwargs):
        return SKY[0] + (x-500)/10000, SKY[1] + (y-3000)/30000

    def get_transform(self, *args):
        return lambda x, y: (x, y)


class GDPSTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.model = _bundled_model("G150")
        # Pointing and velocity aberration from the PFAC lens exposure, WFI04.
        self.meta = dict(
            instrument=dict(name="WFI", optical_element="GRISM", detector="WFI04"),
            wcs=WCS(), observation=dict(observation_id="one"),
            pointing=dict(target_aperture="WFI_CEN", target_ra=263.87988640963897,
                          target_dec=73.05910336951966, pa_aperture=175.50000511744668,
                          ra_v1=263.9854960058879, dec_v1=72.51325792907733, pa_v3=235.74083983348305),
            velocity_aberration=dict(scale_factor=1.000011719486238),
            calibration_software_version="1.2.0", ref_file=dict(crds=dict(context="roman_0104.pmap")))
        shape = (4088, 4088)
        data = dict(meta=self.meta, data=np.broadcast_to(0., shape), err=np.broadcast_to(1., shape),
                    dq=np.broadcast_to(np.uint32(0), shape))
        original = asdf.open

        def fake(path, **kwargs):
            if Path(path).name == "test.asdf":
                return nullcontext(SimpleNamespace(tree={"roman": data}))
            return original(path, **kwargs)

        self.enterContext(patch("roman_wfi_grizli.products.asdf.open", side_effect=fake))

    def test_defaults_and_reference_staging(self):
        self.assertEqual(self.model.sha256, _bundled_model("G150", "gdps").sha256)
        self.assertIsNone(_bundled_model("P127").distortion)
        with self.assertRaisesRegex(ValueError, "only available for G150"):
            _bundled_model("P127", "gdps")
        with patch("roman_wfi_grizli.download.download", side_effect=lambda url, path: path) as fetch:
            model, flux = download_references("G150", self.root, calibrate_flux=True)
            self.assertEqual(model.read_bytes(), self.model.path.read_bytes())
            self.assertEqual(flux.name, "roman_wfi_grism_absflux_0001.asdf")
            self.assertEqual(sha256(flux.read_bytes()).hexdigest(),
                             "07ac75c0d74208247402d0ccf6d996c1ace1e4825195b81fe0948e2e935d2fea")
            self.assertEqual(download_references("G150", self.root, optmodel="gdps"), (model,))
            model.write_text("different file")
            with self.assertRaises(FileExistsError):
                download_references("G150", self.root)
            self.assertEqual(model.read_text(), "different file")
            fetch.assert_not_called()
            for mode, element, selection in [("G150", "grism", "ctx0001"), ("P127", "prism", None)]:
                model, flux = download_references(mode, self.root, optmodel=selection, calibrate_flux=True)
                self.assertEqual(model.name, f"roman_wfi_{element}_optmodel_ctx0001.yaml")
                self.assertEqual(flux.name, f"roman_wfi_{element}_absflux_0001.asdf")
            self.assertEqual(fetch.call_count, 4)

    def test_cli_ground_override(self):
        path = self.root / "old.fits"
        with redirect_stdout(io.StringIO()):
            main(["test.asdf", "--sky", *map(str, SKY), "--optmodel", "ctx0001", "-o", str(path)])
        self.assertEqual(fits.getheader(path)["OPTSHA"], _bundled_model("G150", "ctx0001").sha256)

    def test_upstream_sky_vectors_and_masks(self):
        self.assertEqual(self.model.sha256, gdps.OPTMODEL_SHA256)
        self.assertEqual(self.model.orders, (0, 1, 2))
        # Direct outputs of RomanOpticalModel.get_beam_trace(..., sca=4, width=1).
        for order, expected in {
            0: [[81.42896191, 81.95686003, 82.24945441, 82.27423763, 83.00333542],
                [2112.85542075, 2128.14838341, 2135.64323039, 2136.27453611, 2156.18012933]],
            1: [[72.19746622, 67.31280336, 64.90495728, 64.71035620, 59.25427626],
                [2897.72738473, 3260.46293382, 3445.31261969, 3460.42187802, 3897.42864319]],
            2: [[68.78948820, 53.87385497, 49.10043663, 48.70876117, np.nan],
                [3679.05467227, 4386.83273153, 4746.45759903, 4775.88664902, np.nan]],
        }.items():
            x, y, w = get_trace("test.asdf", *SKY, order=order, wavelength=WAVE)
            np.testing.assert_array_equal(w, WAVE)
            np.testing.assert_allclose([x, y], expected, atol=1e-8, rtol=0)
        _, _, clipped = get_trace("test.asdf", *SKY, optmodel=self.model.path,
                                  order=2, wavelength=WAVE, clip=True)
        np.testing.assert_array_equal(clipped, [9000.])
        with self.assertRaisesRegex(ValueError, "coefficients"):
            get_trace("test.asdf", *SKY, optmodel="gdps", order=-1)
        self.meta["instrument"]["optical_element"] = "PRISM"
        with self.assertRaisesRegex(ValueError, "G150"):
            get_trace("test.asdf", *SKY, optmodel="gdps")

    def test_custom_aperture_and_missing_metadata(self):
        self.meta["pointing"].update(target_aperture="WFI04_FULL", target_ra=12., target_dec=-5.)
        x, y, _ = get_trace("test.asdf", *SKY, optmodel="gdps", wavelength=[15207.])
        np.testing.assert_allclose([x[0], y[0]], [64.73106835, 3460.40454438], atol=1e-8, rtol=0)
        del self.meta["velocity_aberration"]
        with self.assertRaisesRegex(ValueError, "scale_factor"):
            get_trace("test.asdf", *SKY, optmodel="gdps")
        self.meta["calibration_software_version"] = "1.0.2"
        self.assertTrue(np.all(np.isfinite(get_trace("test.asdf", *SKY, optmodel="gdps"))))
        del self.meta["pointing"]["pa_v3"]
        with self.assertRaisesRegex(ValueError, "pointing"):
            get_trace("test.asdf", *SKY, optmodel="gdps")

    def test_inflight_response(self):
        self.assertEqual(sha256(gdps.ABSFLUX_PATH.read_bytes()).hexdigest(),
                         "cc5c853f288d8615af85e869879b48151f1dcfb851111f747696b36322fed320")
        response = AbsoluteFlux(gdps.ABSFLUX_PATH)
        with asdf.open(gdps.ABSFLUX_PATH, ignore_unrecognized_tag=True, ignore_missing_extensions=True) as f:
            for sca, curve in f["roman"]["products"].items():
                wl = curve["wavelength"][300] * 10
                result = response.response(sca, [9000., wl, wl, 20000.], [10., 10., 20., 10.])
                np.testing.assert_allclose(result, curve["sensitivity"][300]*np.array([0., .01, .02, 0.]))

    def test_stellar_projection_and_edge_measurements(self):
        stars = Table(dict(ra=[SKY[0]]*5, dec=[SKY[1]]*5, x=[500.]*5, y=[3000.]*5))
        with open_exposure("test.asdf") as exp, \
                patch("roman_wfi_grizli.gaia._candidates", return_value=stars), \
                patch("roman_wfi_grizli.gaia._measure", return_value=(1., -4., 10., -2., 8., -6., 9.)) as fn:
            rows, good = _measure_candidates(exp, self.model, AbsoluteFlux(gdps.ABSFLUX_PATH))
            other = AbsoluteFlux(self.model.path.with_name("roman_wfi_grism_absflux_0001.asdf"))
            check, _ = _measure_candidates(exp, self.model, other)
        self.assertTrue(fn.call_args.kwargs["gdps_edges"])
        np.testing.assert_equal(rows["dy"].data, check["dy"].data)
        self.assertTrue(good.all())
        np.testing.assert_allclose(fn.call_args.args[1].x[[0, -1]], [72.19746622, 59.25427626])
        np.testing.assert_allclose(rows["raw_red"], -6)
        self.assertLess(abs(rows["dy"][0]), 1.)
        self.assertTrue(np.all(rows["optmodel_sha256"] == self.model.sha256))

    def test_registration_replay_and_reference_safety(self):
        stars = Table(dict(file=["test.asdf"]*4, x=[100, 100, 800, 800], y=[2500, 3500]*2,
                           dx=[2.]*4, dy=[-3.]*4, optmodel_sha256=[self.model.sha256]*4))
        field = register_field("test.asdf", stars=stars)
        solution = self.root / "solution.ecsv"
        field.write(solution)
        for reg in [dict(registration_stars=stars), dict(field_registration=solution)]:
            x, y, _ = get_trace("test.asdf", *SKY, wavelength=[15040.], **reg)
            np.testing.assert_allclose(get_trace_offset("test.asdf", *SKY, **reg), [2., -3.])
            np.testing.assert_allclose([x[0], y[0]], [66.90495728, 3442.31261969], atol=1.e-8, rtol=0)
            with self.assertRaisesRegex(ValueError, "different"):
                get_trace("test.asdf", *SKY, optmodel="ctx0001", **reg)
        with self.assertRaisesRegex(ValueError, "static"):
            get_trace("test.asdf", *SKY, optmodel="gdps", field_registration="static")
        with self.assertRaisesRegex(ValueError, "optmodel_sha256"):
            get_trace("test.asdf", *SKY, optmodel="gdps", registration_stars=stars["x", "y", "dx", "dy"])

    def test_default_field_uses_inflight_response(self):
        stars = Table(dict(star=list("abcd"), x=[100, 100, 800, 800], y=[2500, 3500]*2,
                           dx=[2.]*4, dy=[-3.]*4))
        with patch("roman_wfi_grizli.field._measure_candidates",
                   return_value=(stars, np.ones(4, bool))) as measure:
            field = register_field("test.asdf", catalogue=Table())
        self.assertTrue(measure.call_args.args[2].inflight)
        self.assertEqual(field.digest, gdps.OPTMODEL_SHA256)
        np.testing.assert_allclose(field.shift, [2, -3])

    def test_catalogue_and_cli(self):
        cat = dict(id=["lens", "B", "far"], ra=[SKY[0], 264.403385, 264.6],
                   dec=[SKY[1], 72.9631271, 72.7])
        hits = find_contaminants("test.asdf", *SKY, cat, padding=14)
        self.assertEqual(set(zip(hits["id"], hits["order"])), {("lens", 2), ("B", 1), ("B", 2)})
        results = []
        for name, pos in [("sky", SKY), ("xy", [500, 3000])]:
            path = self.root / f"{name}.fits"
            with redirect_stdout(io.StringIO()):
                main(["test.asdf", "--"+name, *map(str, pos),
                      "--calibrate-flux", "-o", str(path)])
            with fits.open(path, checksum=True) as f:
                self.assertEqual(f[0].header["OPTMODEL"], gdps.OPTMODEL)
                self.assertEqual(f[0].header["ABSFLUX"], "roman_wfi_grism_absflux_0001.asdf")
                t = f["SPECTRUM"].data
                self.assertGreater(np.isfinite(t["flux"]).sum(), 800)
                results.append(np.array([t["wavelength"], t["x"], t["y"]]))
        np.testing.assert_allclose(*results, atol=1e-9, rtol=0)
        self.assertAlmostEqual(np.interp(15040, *results[0][:2]), 64.90495728, places=5)

    def test_stellar_and_science_responses_are_independent(self):
        stars = Table(dict(star=list("abcd"), x=[100, 100, 800, 800], y=[2500, 3500]*2,
                           dx=[2.]*4, dy=[-3.]*4, optmodel_sha256=[self.model.sha256]*4))
        path, experimental = self.root / "science.fits", self.root / "experimental.fits"
        args = ["test.asdf", "--sky", *map(str, SKY), "--gaia"]
        with patch("roman_wfi_grizli.extract_wfi._measure_stars", return_value=stars), \
                redirect_stdout(io.StringIO()):
            main([*args, "--calibrate-flux", "-o", str(path)])
            with self.assertWarnsRegex(UserWarning, "unverified"):
                main([*args, "--absflux", "gdps", "-o", str(experimental)])
        with fits.open(path) as a, fits.open(experimental) as b:
            self.assertEqual(a[0].header["REGRESP"], gdps.ABSFLUX)
            self.assertEqual(a[0].header["ABSFLUX"], "roman_wfi_grism_absflux_0001.asdf")
            self.assertEqual(b[0].header["ABSFLUX"], gdps.ABSFLUX)
            self.assertIn("FLUXWARN", b[0].header)
            for key in ("wavelength", "x", "y", "rate", "rate_error"):
                np.testing.assert_equal(a["SPECTRUM"].data[key], b["SPECTRUM"].data[key])

    def test_masked_trace_ends_and_internal_gap(self):
        t = Trace(np.arange(6.), np.array([np.nan, 2, 2, 2, 2, np.nan]),
                  np.array([np.nan, 1, 2, 3, 4, np.nan]))
        np.testing.assert_array_equal(_sample_trace(t, (6, 6), 1.)[1], [2, 3])
        t.x[2] = t.y[2] = np.nan
        with self.assertRaisesRegex(ValueError, "finite"):
            _sample_trace(t, (6, 6), 1.)
