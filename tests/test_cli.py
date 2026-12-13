"""Small end-to-end CLI checks with synthetic input planes and real FITS I/O."""
from contextlib import nullcontext, redirect_stderr, redirect_stdout
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from astropy.io import fits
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

    def trace(self, detector, x, y, wavelength=None):
        w = np.asarray(wavelength) if wavelength is not None else np.linspace(13900., 14100., 21)
        return Trace(w, np.full_like(w, x), y - (w-14000.)/10.)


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
        self.enterContext(redirect_stdout(io.StringIO()))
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
