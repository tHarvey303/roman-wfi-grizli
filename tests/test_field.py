"""Cross-detector trace prediction with a known synthetic attitude change."""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
import numpy as np

from roman_wfi_grizli import FieldRegistration, find_contaminants, get_trace, get_trace_offset, register_field
from roman_wfi_grizli import extract_wfi
from roman_wfi_grizli.field import _DetectorMap, _lever, _maps, _projection, _solve
from roman_wfi_grizli.products import open_exposure
from roman_wfi_grizli.roman_trace import _bundled_model


class WCS:
    def __init__(self, detector):
        self.centre = _bundled_model("G150", "ctx0001")._sca_centers[int(detector[-2:])] * 11.

    def get_transform(self, src, dest):
        assert (src, dest) == ("detector", "v2v3")

        def forward(x, y):
            a = self.centre[0] - (x - 2043.5)*.11
            b = self.centre[1] + (y - 2043.5)*.11
            return 1692 + .5*a - np.sqrt(.75)*b, -1022 + np.sqrt(.75)*a + .5*b
        return forward

    def invert(self, ra, dec, **kwargs):
        return ra*10, dec*100

    def __call__(self, x, y, **kwargs):
        return x/10, y/100


class FieldTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.context = "roman_0104.pmap"
        self.mode = "G150"
        self.observation = "one"
        self.enterContext(patch("roman_wfi_grizli.products.asdf.open", side_effect=self.frame))
        self.anchors = ["WFI01.asdf", "WFI04.asdf"]
        self.target = "WFI08.asdf"

    def frame(self, path, **kwargs):
        det = Path(path).stem
        meta = dict(instrument=dict(name="WFI", optical_element=self.mode, detector=det),
                    wcs=WCS(det), observation=dict(observation_id=self.observation),
                    ref_file=dict(crds=dict(context=self.context)))
        z = np.broadcast_to(0., (4088, 4088))
        data = dict(meta=meta, data=z, err=np.broadcast_to(1., z.shape),
                    dq=np.broadcast_to(np.uint32(0), z.shape))
        return nullcontext(type("File", (), {"tree": {"roman": data}})())

    def measurements(self, angle=0.):
        rows = []
        for path in self.anchors:
            with open_exposure(path) as exp:
                mapping = _DetectorMap(exp, _bundled_model(exp.element, "ctx0001"))
                xy = np.array([[650, 540], [3550, 900], [2000, 3300], [300, 2400]], float)
                offsets = mapping.offsets(xy) + [2., -4.] + angle * _lever(mapping.project(xy))
                for pos, delta in zip(xy, offsets):
                    rows.append((path, exp.detector, *pos, *delta))
        return Table(rows=rows, names=("file", "detector", "x", "y", "dx", "dy"))

    def test_all_maps_and_angle_convention(self):
        for mode in ("G150", "P127"):
            self.mode = mode
            for i in range(1, 19):
                with open_exposure(f"WFI{i:02d}.asdf") as exp:
                    model = _bundled_model(mode, "ctx0001")
                    mapping = _DetectorMap(exp, model)
                    xy = np.array([[0., 0.], [2043.5, 2043.5], [3950., 2300.]])
                    np.testing.assert_allclose(_projection(model, exp.detector, xy, mapping.project(xy)),
                                               0., atol=1e-8)
                    self.assertTrue(np.all(np.isfinite(mapping.offsets(xy))))
                    self.assertTrue(mapping.extrapolated(-5, 1500))

    def test_sparse_anchors_outlier_and_roundtrip(self):
        table = self.measurements()[[0, 1, 4, 5, 6]]
        table["dx"][-1] += 100
        sol = register_field(self.anchors, optmodel="ctx0001", stars=table)
        self.assertEqual(sol.nstars, 4)
        self.assertEqual(len(sol.detectors), 2)
        np.testing.assert_allclose(sol.shift, [2, -4], atol=1.e-9)
        file = self.root / "pointing.ecsv"
        sol.write(file)
        with self.assertRaises(OSError):
            sol.write(file)
        other = FieldRegistration.read(file)
        np.testing.assert_allclose(sol.shift, other.shift)
        with self.assertWarnsRegex(UserWarning, "pointing"):
            x, y, _ = get_trace(self.target, 200., 20., optmodel="ctx0001", field_registration="static")
        xx, yy, _ = get_trace(self.target, 200., 20., optmodel="ctx0001", field_registration=file)
        np.testing.assert_allclose(xx-x, 2., atol=1.e-8)
        np.testing.assert_allclose(yy-y, -4., atol=1.e-8)
        hits = find_contaminants(self.target, 200., 20., dict(ra=[200.2], dec=[20.]),
                                 optmodel="ctx0001", field_registration=sol, orders=[1])
        self.assertEqual(len(hits), 1)
        self.assertLess(hits["min_sep_px"][0], 3.)

    def test_rotation_and_deleted_star_errors(self):
        angle = 3.2e-5
        fit = register_field(self.anchors, optmodel="ctx0001", stars=self.measurements(angle), rotation=True)
        self.assertAlmostEqual(fit.angle, angle, places=10)
        np.testing.assert_allclose(fit.shift, [2., -4.], atol=1.e-8)
        rng = np.random.default_rng(42)
        lever = rng.uniform(-15000, 15000, (12, 2))
        shifts = angle*lever + [2., -4.] + rng.normal(0., .15, (12, 2))
        _, _, keep, _, loo = _solve(lever, shifts, True)
        self.assertTrue(keep.all())
        for i in range(len(lever)):
            use = np.arange(len(lever)) != i
            xy, theta, *_ = _solve(lever[use], shifts[use], True)
            np.testing.assert_allclose(loo[i], shifts[i] - xy - theta * lever[i], atol=1.e-9)
        with self.assertRaisesRegex(ValueError, "at least two"):
            one = fit.stars.copy()
            one["detector"] = "WFI01"
            FieldRegistration(one)

    def test_gaia_stars_can_be_pooled_across_sparse_detectors(self):
        table = self.measurements()

        def measure(exp, model, response, catalogue, *, predict):
            part = table[table["file"] == exp.path.name][:2]
            part["star"] = [exp.detector + str(i) for i in range(len(part))]
            expected = predict(np.column_stack((part["x"], part["y"]))) + [2., -4.]
            np.testing.assert_allclose(np.column_stack((part["dx"], part["dy"])), expected)
            return part, np.ones(len(part), dtype=bool)

        with patch("roman_wfi_grizli.field.AbsoluteFlux"), \
                patch("roman_wfi_grizli.field._measure_candidates", side_effect=measure):
            fit = register_field(self.anchors, optmodel="ctx0001", absflux="unused.asdf", catalogue=Table())
        self.assertEqual(fit.nstars, 4)
        np.testing.assert_allclose(fit.shift, [2., -4.], atol=1e-8)

    def test_reject_incompatible_data(self):
        rows = self.measurements()
        solution = register_field(self.anchors, optmodel="ctx0001", stars=rows)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            register_field(self.anchors*2, optmodel="ctx0001", stars=rows)
        with self.assertRaisesRegex(ValueError, "three"):
            register_field(self.anchors, optmodel="ctx0001", stars=rows[:2])
        with self.assertRaisesRegex(ValueError, "either"):
            get_trace(self.target, 200., 20., optmodel="ctx0001", registration_stars=rows, field_registration=solution)
        stale = solution.stars.copy()
        stale.meta["map_sha256"] = "stale"
        with self.assertRaisesRegex(ValueError, "different detector map"):
            FieldRegistration(stale)
        self.observation = "two"
        with self.assertRaisesRegex(ValueError, "different exposure"):
            get_trace(self.target, 200., 20., optmodel="ctx0001", field_registration=solution)
        self.context = "other.pmap"
        with self.assertRaisesRegex(ValueError, "context"):
            get_trace(self.target, 200., 20., optmodel="ctx0001", field_registration=solution)

    def test_cli_field_metadata_and_exclusions(self):
        self.enterContext(redirect_stderr(io.StringIO()))
        log = self.enterContext(redirect_stdout(io.StringIO()))
        self.mode = "P127"
        field = self.root / "field.ecsv"
        out = self.root / "p127.fits"
        register_field(self.anchors, optmodel="ctx0001", stars=self.measurements()).write(field)
        args = [self.target, "--sky", "200", "20", "--field-registration", str(field), "-o", str(out)]
        for extra in [["--gaia"], ["--trace-offset", "1", "2"], ["--field-registration", str(field)]]:
            with self.assertRaises(SystemExit):
                extract_wfi.main(args + extra)
        extract_wfi.main(args)
        dx, dy = get_trace_offset(self.target, 200., 20., field_registration=field)
        self.assertIn(f"target trace offset DX={dx:+.3f}, DY={dy:+.3f} pixels", log.getvalue())
        with fits.open(out, checksum=True) as hdus:
            hdr = hdus["SPECTRUM", 1].header
            self.assertEqual(hdr["REGMETH"], "FIELD")
            self.assertEqual(hdr["REGMAP"], _maps()[1][:16])
            self.assertEqual(hdr["REGSCA"], "01,04")
            self.assertEqual(hdr["REGNSTAR"], 8)
            self.assertAlmostEqual(hdr["REGSHY"], -4.)
            self.assertFalse(np.allclose([dx, dy], [hdr["REGSHX"], hdr["REGSHY"]]))
            np.testing.assert_allclose([dx, dy], [hdr["TRACE_DX"], hdr["TRACE_DY"]])
            self.assertGreater(len(hdus["SPECTRUM", 1].data), 100)
