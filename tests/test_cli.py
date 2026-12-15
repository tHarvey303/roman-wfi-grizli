"""Small end-to-end CLI checks with synthetic input planes and real FITS I/O."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.io import fits
from astropy.table import Table
import numpy as np
from scipy.special import ndtr

from roman_wfi_grizli import extract_wfi as cli
from roman_wfi_grizli.products import Exposure
from roman_wfi_grizli.roman_trace import Trace


class WCS:
    def invert(self, ra, dec, **kwargs):
        return ra, dec

    def get_transform(self, source, target):
        return lambda x, y: (x, y)

    def __call__(self, x, y, **kwargs):
        return x, y


class Model:
    disperser = "PRISM"
    reference_wavelength = 14000.
    wavelength_min, wavelength_max = 13900., 14100.
    orders = (1,)

    def trace(self, detector, x, y, wavelength=None, order=1):
        w = np.asarray(wavelength) if wavelength is not None else np.linspace(13900., 14100., 21)
        return Trace(w, np.asarray(x)[..., None] + np.zeros_like(w),
                     np.asarray(y)[..., None] - (w-14000.)/10.)


class CLITests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.catalog = self.root/"sources.csv"
        self.catalog.write_text("name,ra,dec,sigma\na,11,12.25,1\nb,14,13.25,1\n")
        self.stars = self.root/"stars.csv"
        self.stars.write_text("file,x,y,dx,dy\n" + "".join(
            f"{name},{x},{y},{dx},0\n" for name, dx in [("a.asdf", 1), ("b.asdf", -1)]
            for x in [5, 20] for y in [4, 20]))
        self.output = self.root/"products"
        self.args = ["a.asdf", "b.asdf", "--optmodel", "unused.yaml",
                     "--registration-stars", str(self.stars),
                     "--components", str(self.catalog), "-o", str(self.output)]
        self.enterContext(patch.object(cli, "OpticalModel", return_value=Model()))
        self.enterContext(patch.object(cli, "open_exposure", side_effect=self.frame))
        self.stdout = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def frame(self, path, **kwargs):
        _, x = np.indices((28, 32))
        x = x - (1 if path.name == "a.asdf" else -1)
        data = .3 + 3*(ndtr(x-10.5)-ndtr(x-11.5)) + 7*(ndtr(x-13.5)-ndtr(x-14.5))
        return nullcontext(Exposure(path, "P127", "WFI01", data, np.ones_like(data),
                                    np.zeros_like(data, dtype=np.uint32), WCS(), 148., "example.pmap"))

    def test_multi_exposure_products(self):
        cli.main(self.args)
        with fits.open(self.output/"p127_a.fits", checksum=True) as a, \
             fits.open(self.output/"p127_b.fits") as b, \
             fits.open(self.output/"p127_component_covariance.fits") as cov:
            self.assertEqual(a[0].header["REGFILE"], "stars.csv")
            self.assertIn("COMBINED", a)
            for i, dx in enumerate([1., -1.], 1):
                h = a["SPECTRUM", i]
                self.assertAlmostEqual(h.header["TRACE_DX"], dx)
                self.assertEqual(h.header["REGNSTAR"], 4)
                self.assertFalse(h.header["REGEXTR"])
                self.assertEqual(cov[i].header["COMP"], "a,b")
                self.assertEqual(cov[i].header["DISPAXIS"], "y")
                k = h.data["y"] - cov[i].header["ROW0"]
                np.testing.assert_allclose(h.data["rate_error"]**2, cov[i].data[k, 0, 0])
                # The two components have different detector row ranges.
                keep = np.isin(h.data["y"], b["SPECTRUM", i].data["y"])
                np.testing.assert_allclose(h.data["rate"][keep], 3.)
                self.assertGreater(np.nanmax(a["CONTAMINATION", i].data), 1.)

    def test_output_conflict_does_not_leave_partial_group(self):
        self.output.mkdir()
        (self.output/"p127_b.fits").write_text("reserved")
        with self.assertRaises(SystemExit):
            cli.main(self.args)
        self.assertFalse((self.output/"p127_a.fits").exists())

    def test_in_memory_stars_and_offsets_for_each_exposure_and_component(self):
        table = Table.read(self.stars, format="ascii.csv")
        table["dx"] = table["dx"] + (table["x"] - 11)/8.
        table["dy"] = (table["y"] - 13)/4.
        table["accepted"] = True
        table.add_row(("a.asdf", 10., 10., 90., 90., False))
        flags = self.args[:4] + self.args[6:] + ["--max-registration-rms", "1", "1"]
        cli.main(flags, registration_stars=table)
        log = self.stdout.getvalue()
        self.assertEqual(log.count("trace offset"), 4)
        for name, x, y in (("a", 11., 12.25), ("b", 14., 13.25)):
            with fits.open(self.output/f"p127_{name}.fits", checksum=True) as hdus:
                self.assertNotIn("REGFILE", hdus[0].header)
                for i, (file, base, n) in enumerate([("a.asdf", 1., 5), ("b.asdf", -1., 4)], 1):
                    rows = hdus["REGSTARS", i].data
                    self.assertEqual(len(rows), n)
                    self.assertTrue(np.all(rows["file"] == file))
                    self.assertEqual(rows["accepted"].sum(), 4)
                    hdr = hdus["SPECTRUM", i].header
                    self.assertEqual(hdr["REGNSTAR"], 4)
                    dx, dy = hdr["TRACE_DX"], hdr["TRACE_DY"]
                    np.testing.assert_allclose([dx, dy], [base + (x-11)/8., (y-13)/4.])
                    self.assertIn(f"{file}: {name} trace offset DX={dx:+.3f}, DY={dy:+.3f} pixels", log)

    def test_in_memory_stars_require_unambiguous_registration(self):
        table = Table.read(self.stars, format="ascii.csv")
        flags = self.args[:4] + self.args[6:]
        for extra in (["--registration-stars", str(self.stars)], ["--gaia"], ["--gaia-catalogue", "stars.csv"],
                      ["--field-registration", "static"]*2, ["--trace-offset", "1", "2"]*2):
            with self.subTest(extra=extra), self.assertRaises(SystemExit):
                cli.main(flags + extra, registration_stars=table)
        with self.assertRaises(SystemExit):
            cli.main(flags, registration_stars=table["x", "y", "dx", "dy"])
        self.assertFalse(self.output.exists())

    def test_python_csv_reuse_and_output_protection(self):
        args = ["a.asdf", "--xy", "11", "12.25", "--optmodel", "unused.yaml"]
        path = self.root / "python.fits"
        cli.main(args + ["-o", str(path)], registration_stars=self.stars)
        with fits.open(path) as hdus:
            self.assertEqual(hdus[0].header["REGFILE"], "stars.csv")
            self.assertAlmostEqual(hdus["SPECTRUM", 1].header["TRACE_DX"], 1.)
        with self.assertRaises(SystemExit):
            cli.main(args + ["--overwrite", "-o", str(self.stars)], registration_stars=self.stars)

    def test_automatic_catalogue_fit(self):
        args = self.args[:6] + ["--sky", "11", "12.25", "--catalogue", str(self.catalog)]
        auto = self.root / "auto.fits"
        cli.main(args + ["-o", str(auto)])
        cli.main(self.args)
        with fits.open(auto, checksum=True) as a, fits.open(self.output/"p127_a.fits") as b:
            for i in [1, 2]:
                h = a["SPECTRUM", i]
                self.assertEqual(h.header["NNEIGH"], 1)
                self.assertFalse(h.header["OFFDET"])
                self.assertEqual(list(a["OVERLAPS", i].data["id"]), ["b"])
                shared = np.isin(h.data["y"], fits.getdata(
                    self.output/"p127_b.fits", "SPECTRUM", i)["y"])
                self.assertFalse(shared[-1])
                np.testing.assert_array_equal(h.data["order_mask"], 2 * shared)
                np.testing.assert_allclose(h.data["rate"], b["SPECTRUM", i].data["rate"])
                np.testing.assert_allclose(a["CONTAMINATION", i].data, b["CONTAMINATION", i].data)
        cli.main(args + ["--catalogue-padding", "1", "--overwrite", "-o", str(auto)])
        with fits.open(auto) as empty:
            self.assertEqual(len(empty["OVERLAPS", 1].data), 0)
            np.testing.assert_array_equal(empty["SPECTRUM", 1].data["order_mask"], 0)

    def test_catalogue_exclusions(self):
        with self.assertRaises(SystemExit):
            cli.main(self.args + ["--catalogue", str(self.catalog)])
        with self.assertRaises(SystemExit):
            cli.main(self.args + ["--target-id", "a"])

    def test_gaia_per_exposure_and_csv_replay(self):
        response = self.root / "roman_wfi_prism_absflux_0001.asdf"
        response.touch()
        matches = self.root / "gaia-stars.csv"
        inputs = self.args[:4] + ["--xy", "11", "12.25"] * 2
        out = self.root / "auto.fits"
        replay = self.root / "replay.fits"

        def measure(exp, model, absflux, catalogue):
            self.assertIsNone(catalogue)
            dx = 1 if exp.path.name == "a.asdf" else -1
            stars = Table(dict(star=np.arange(6), x=[5, 5, 20, 20, 13, 14], y=[4, 20, 4, 20, 8, 8],
                               dx=[dx]*5 + [80], dy=[0]*6, accepted=[True]*5 + [False]))
            stars["file"] = exp.path.name
            return stars

        with patch.object(cli, "AbsoluteFlux", return_value=Model()), \
                patch.object(cli, "_measure_stars", side_effect=measure) as measured:
            cli.main(inputs + ["--gaia", "--save-registration-stars", str(matches),
                               "--reference-dir", str(self.root), "--max-registration-rms", "1", "2",
                               "-o", str(out)])
            self.assertEqual(measured.call_count, 2)
            cli.main(inputs + ["--registration-stars", str(matches), "-o", str(replay)])
            self.assertEqual(measured.call_count, 2)
        with fits.open(out, checksum=True) as a, fits.open(replay) as b:
            self.assertEqual(a[0].header["REGCAT"], "Gaia DR3")
            self.assertEqual(a[0].header["REGRESP"], response.name)
            self.assertNotIn("ABSFLUX", a[0].header)
            for i in [1, 2]:
                self.assertEqual(a["REGSTARS", i].data["accepted"].sum(), 5)
                self.assertEqual(a["SPECTRUM", i].header["REGNSTAR"], 5)
                self.assertNotIn("flux", a["SPECTRUM", i].columns.names)
                for key in ["rate", "rate_error", "x", "y"]:
                    np.testing.assert_array_equal(a["SPECTRUM", i].data[key], b["SPECTRUM", i].data[key])

    def test_gaia_exclusions_and_output_protection(self):
        for extra in [["--gaia"], ["--gaia-catalogue", "local.csv"], ["--save-registration-stars", "x.csv"]]:
            with self.assertRaises(SystemExit):
                cli.main(self.args + extra)
        (self.root / "roman_wfi_prism_absflux_0001.asdf").touch()
        with patch.object(cli, "AbsoluteFlux", return_value=Model()), patch.object(cli, "_measure_stars") as m:
            with self.assertRaises(SystemExit):
                cli.main(self.args[:4] + self.args[6:] + ["--gaia-catalogue", str(self.stars),
                         "--reference-dir", str(self.root), "--overwrite", "--save-registration-stars", str(self.stars)])
            m.assert_not_called()

    def test_quality_limit_and_ambiguous_offsets(self):
        with self.assertRaises(SystemExit):
            cli.main(self.args + ["--trace-offset", "1", "2"])
        self.stars.write_text(self.stars.read_text().replace("a.asdf,5,4,1", "a.asdf,5,4,11"))
        with self.assertRaises(SystemExit):
            cli.main(self.args + ["--max-registration-rms", "1", "1"])
        self.assertFalse(self.output.exists())

    def test_single_star_registration_and_manual_agree(self):
        common = ["a.asdf", "--xy", "11", "12.25", "--optmodel", "unused.yaml"]
        p, q = self.root/"x.fits", self.root/"y.fits"
        cli.main(common+["--registration-stars", str(self.stars), "-o", str(p)])
        cli.main(common+["--trace-offset", "1", "0", "-o", str(q)])
        with fits.open(p) as registered, fits.open(q) as manual:
            for field in ("x", "y", "wavelength", "rate", "rate_error"):
                np.testing.assert_allclose(registered["SPECTRUM", 1].data[field],
                                           manual["SPECTRUM", 1].data[field])
