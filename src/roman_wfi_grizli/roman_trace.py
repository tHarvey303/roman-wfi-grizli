"""Evaluate Roman WFI optical reference models at one undispersed position."""

from dataclasses import dataclass
from functools import cache
from importlib.resources import as_file, files
from pathlib import Path
import warnings

import numpy as np
from numpy.polynomial.polynomial import polyval, polyval2d
import yaml

from .registration import fit_registration, read_stars


REFERENCE_NAMES = {
    "G150": "roman_wfi_grism_optmodel_ctx0001.yaml",
    "P127": "roman_wfi_prism_optmodel_ctx0001.yaml",
}
ABSFLUX_NAMES = {
    "G150": "roman_wfi_grism_absflux_0001.asdf",
    "P127": "roman_wfi_prism_absflux_0001.asdf",
}


@dataclass(frozen=True)
class Trace:
    """Sampled trace with wavelength in Angstrom and zero-based detector x/y."""

    wavelength: np.ndarray
    x: np.ndarray
    y: np.ndarray
    sensitivity: np.ndarray | None = None
    fwhm: np.ndarray | None = None


def _detector_number(detector):
    return int(str(detector).upper().removeprefix("WFI").removeprefix("SCA"))


def _order_name(order):
    name = str(order).lower().removeprefix("+")
    return "m" + name[1:] if name.startswith("-") else name


class OpticalModel:
    """Load a Roman CRDS OPTMODEL YAML or the tutorial v0.5 YAML.

    The modern model uses the IPAC/SSC mapping and trace convention described
    by roman-grs-pit/roman_disperser. FITS-style reference pixels in the YAML
    are converted to array coordinates at this boundary.
    """

    def __init__(self, path):
        self.path = Path(path)
        with self.path.open(encoding="utf-8") as handle:
            document = yaml.safe_load(handle)

        self._legacy = "roman" not in document
        reference = document if self._legacy else document["roman"]
        detector = reference["detector_model"]
        optical = reference["optical_model"]
        self._center = np.array([detector["crpix1"], detector["crpix2"]]) - 1
        self._pixel_scale = float(detector["pixel_scale"])
        self._plate_scale = float(
            detector["pixel_per_mm"] if self._legacy else detector["plate_scale"]
        )
        self._sca_centers = {
            _detector_number(key): np.asarray(value, dtype=float)
            for key, value in detector["xy_centers"].items()
        }

        if self._legacy:
            # This simulator used the +X,+Y convention in its WFI01 catalog.
            self.disperser = optical["disperser"].upper()
            self.wavelength_min = float(optical["lambda_min"]) * 1e4
            self.wavelength_max = float(optical["lambda_max"]) * 1e4
            self.reference_wavelength = float(optical["ref_lambda"]) * 1e4
            self._transform = "linear"
            self._x_sign = 1
            self._orders = {
                _order_name(name.removeprefix("order_")): entry
                for name, entry in optical.items()
                if name.startswith("order_")
            }
            self._coefficient_keys = ("X_ij", "Y_ij", "C_ijk", "D_ijk")
        else:
            self.disperser = reference["meta"]["optical_element"].upper()
            self.wavelength_min = float(optical["wl_min"]) * 1e4
            self.wavelength_max = float(optical["wl_max"]) * 1e4
            self.reference_wavelength = float(optical["wl_reference"]) * 1e4
            self._transform = optical["wl_transform"].lower()
            self._x_sign = -1
            self._orders = {
                _order_name(name): entry for name, entry in optical["orders"].items()
            }
            self._coefficient_keys = (
                "xmap_ij_coeff", "ymap_ij_coeff", "crv_ijk_coeff", "ids_ijk_coeff"
            )

        if self.disperser not in {"GRISM", "PRISM"}:
            raise ValueError(f"{self.path} has unsupported disperser {self.disperser!r}")
        if self._transform not in {"linear", "log"}:
            raise ValueError(f"{self.path} has unsupported wavelength transform {self._transform!r}")

    def trace(
        self, detector, x, y, *, order=1, wavelength=None, output_detector=None
    ) -> Trace:
        """Evaluate in a specified exposure's detector coordinates.

        The detector, x and y identify the undispersed position in the same
        pointing as the exposure. Integer pixels are pixel centers.
        The output detector defaults to the input detector and can be set for
        a trace reaching a neighboring detector. Samples off the output SCA
        are retained for the caller to clip against detector bounds.
        """
        source_sca = _detector_number(detector)
        target_sca = source_sca if output_detector is None else _detector_number(output_detector)
        if source_sca not in self._sca_centers or target_sca not in self._sca_centers:
            raise ValueError(f"Unknown WFI detector in {detector!r}, {output_detector!r}")

        order_name = _order_name(order)
        coeff = self._orders.get(order_name)
        if not coeff or any(coeff.get(key) is None for key in self._coefficient_keys):
            raise ValueError(f"Order {order!r} has no coefficients in {self.path}")
        xmap, ymap, curvature, dispersion = [
            np.asarray(coeff[key], dtype=float) for key in self._coefficient_keys
        ]

        if wavelength is None:
            wavelength = np.linspace(self.wavelength_min, self.wavelength_max, 8193)
        wavelength = np.atleast_1d(np.asarray(wavelength, dtype=float))
        if (
            wavelength.ndim != 1
            or not wavelength.size
            or not np.all(np.isfinite(wavelength))
            or np.any(wavelength < self.wavelength_min)
            or np.any(wavelength > self.wavelength_max)
        ):
            raise ValueError(
                f"Expected wavelengths within [{self.wavelength_min}, "
                f"{self.wavelength_max}] Angstrom"
            )
        if not np.all(np.isfinite([x, y])):
            raise ValueError("The undispersed detector position must be finite")

        pixel_sign = np.array([self._x_sign, 1])
        offsets = (np.array([x, y]) - self._center) * pixel_sign
        source_mm = self._sca_centers[source_sca] + offsets / self._plate_scale
        focal_x, focal_y = source_mm * (self._plate_scale * self._pixel_scale / 3600)
        ref_x = polyval2d(focal_x, focal_y, xmap)
        ref_y = polyval2d(focal_x, focal_y, ymap)

        if self._transform == "log":
            spectral_coord = np.log10(wavelength / self.reference_wavelength)
        else:
            spectral_coord = (wavelength - self.reference_wavelength) / 1e4

        if self._legacy:
            # In v0.5 the field and the trace polynomial offsets are in
            # mosaic-plane pixels. The reference mapping result is in mm.
            field_x, field_y = np.array([ref_x, ref_y]) * self._plate_scale
            trace_scale = 1 / self._plate_scale
        else:
            field_x, field_y = focal_x, focal_y
            trace_scale = 1
        ids = [polyval2d(field_x, field_y, term) for term in dispersion]
        crv = [polyval2d(field_x, field_y, term) for term in curvature]
        delta_y = polyval(spectral_coord, ids)
        delta_x = polyval(delta_y, crv)
        trace_mm = np.stack([ref_x + delta_x * trace_scale, ref_y + delta_y * trace_scale])

        relative_mm = trace_mm - self._sca_centers[target_sca][:, None]
        trace_x, trace_y = self._center[:, None] + (
            pixel_sign[:, None] * self._plate_scale * relative_mm
        )
        if not np.all(np.isfinite([trace_x, trace_y])):
            raise ValueError(f"Nonfinite trace from {self.path} for detector {detector}")
        return Trace(wavelength, trace_x, trace_y)


@cache
def _bundled_model(element):
    with as_file(files(__package__) / "references" / REFERENCE_NAMES[element]) as path:
        return OpticalModel(path)


def get_trace(filename, ra, dec, *, wavelength=None, registration_stars=None):
    """Return (xpix, ypix, wavelength) arrays for a first-order G150 or P127 trace.

    Give ICRS degrees and optionally wavelengths in Å. Pixels are zero-based
    on the input detector. The direct position must lie on it, but the trace
    can extend off its edges. Supply a stellar match CSV to register the trace.
    """
    from .products import open_exposure

    with open_exposure(filename, lazy=True) as exp:
        x, y = exp.detector_position((ra, dec))
        model = _bundled_model(exp.element)
        trace = model.trace(exp.detector, x, y, wavelength=wavelength)
        if registration_stars is None:
            return trace.x, trace.y, trace.wavelength

        xy, offsets = read_stars(registration_stars, exp)
        fit = fit_registration(model, exp.detector, exp.wcs, xy, offsets)
        if fit.extrapolated(x, y):
            warnings.warn("Extrapolating registration outside the stellar hull.", stacklevel=2)
        dx, dy = fit.offset(x, y)
        return trace.x + dx, trace.y + dy, trace.wavelength


class AbsoluteFlux:
    """Load first-order Roman ABSFLUX curves for native detector-rate bins."""

    def __init__(self, path):
        import asdf

        self.path = Path(path)
        # IPAC's custom ASDF tags wrap regular mappings and ndarray blocks.
        with asdf.open(
            self.path, ignore_unrecognized_tag=True, ignore_missing_extensions=True
        ) as reference:
            roman = reference["roman"]
            meta = roman["meta"]
            if (
                meta["reftype"].lower() != "absflux"
                or meta["unit_wl"] != "nm"
                or meta["unit_flux"] != "m2 DN nm / (W s)"
            ):
                raise ValueError(f"Unrecognized ABSFLUX type or units in {self.path}")
            self.disperser = meta["optical_element"].upper()
            self._curves = {}
            for detector, product in roman["products"].items():
                wavelength_nm = np.array(product["wavelength"], dtype=float)
                reference_response = np.array(product["sensitivity"], dtype=float)
                if (
                    wavelength_nm.ndim != 1
                    or wavelength_nm.size < 3
                    or wavelength_nm.shape != reference_response.shape
                    or not np.all(np.isfinite(wavelength_nm))
                    or not np.all(np.diff(wavelength_nm) > 0)
                    or not np.all(np.isfinite(reference_response))
                    or np.any(reference_response < 0)
                ):
                    raise ValueError(f"Invalid sensitivity curve for {detector} in {self.path}")
                # The zero-day tables give sensitivity integrated over their
                # reference pixel's bandpass. Recover sensitivity per nm so
                # the extracted local wavelength width sets the response.
                per_nm = reference_response / np.gradient(wavelength_nm, edge_order=2)
                self._curves[_detector_number(detector)] = (wavelength_nm, per_nm)

    def response(self, detector, wavelength, bin_width):
        """Return response in (DN/s)/(erg/s/cm²/Å) for widths in Angstrom.

        Wavelength centers beyond the ABSFLUX grid get zero response. The
        supplied width must be the positive wavelength width of each native
        extraction bin.
        """
        number = _detector_number(detector)
        if number not in self._curves:
            raise ValueError(f"No ABSFLUX response for {detector} in {self.path}")
        ref_wavelength, per_nm = self._curves[number]
        wavelength = np.asarray(wavelength, dtype=float)
        bin_width = np.asarray(bin_width, dtype=float)
        if not np.all(np.isfinite(bin_width)) or np.any(bin_width <= 0):
            raise ValueError("ABSFLUX requires finite positive bin widths")
        sensitivity = np.interp(wavelength / 10, ref_wavelength, per_nm, left=0, right=0)
        # A CGS per-Angstrom flux density of 1 is 0.01 W/m²/nm.
        return sensitivity * (bin_width / 10) * 0.01
