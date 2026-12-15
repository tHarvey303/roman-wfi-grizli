"""Evaluate Roman WFI optical reference models at one undispersed position."""

from dataclasses import dataclass
from functools import cache
from hashlib import sha256
from importlib.resources import as_file, files
from pathlib import Path
import warnings

import numpy as np
from numpy.polynomial.polynomial import polyval, polyval2d
import yaml

from . import gdps
from .registration import fit_registration, read_stars


DEFAULT_MODELS = {"G150": "gdps", "P127": "ctx0001"}

# Commissioning filenames in CRDS. Keep these available for ground-model
# calibration scripts. Use _reference_names to resolve a model selection.
REFERENCE_NAMES = {
    "G150": "roman_wfi_grism_optmodel_ctx0001.yaml",
    "P127": "roman_wfi_prism_optmodel_ctx0001.yaml",
}
ABSFLUX_NAMES = {
    "G150": "roman_wfi_grism_absflux_0001.asdf",
    "P127": "roman_wfi_prism_absflux_0001.asdf",
}


def _reference_names(element, optmodel=None):
    """Resolve the optical model and default science flux response."""
    name = DEFAULT_MODELS[element] if optmodel is None else str(optmodel)
    if name == "ctx0001":
        return REFERENCE_NAMES[element], ABSFLUX_NAMES[element]
    if name == "gdps":
        if element != "G150":
            raise ValueError("The GDPS 20261214 model is only available for G150.")
        # The in-flight response is used for the stellar template only.
        # See calibration/GDPS.md for the independent photometry check.
        return gdps.OPTMODEL, ABSFLUX_NAMES[element]
    raise ValueError(f"Unknown bundled model {name!r}.")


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
    """Load a GDPS in-flight, CRDS ground or tutorial v0.5 optical model."""

    def __init__(self, path):
        self.path = Path(path)
        raw = self.path.read_bytes()
        self.sha256 = sha256(raw).hexdigest()
        document = yaml.safe_load(raw)

        self._legacy = "roman" not in document
        reference = document if self._legacy else document["roman"]
        detector = reference["detector_model"]
        optical = reference["optical_model"]
        self.distortion = (gdps.ChipDistortion(detector)
                           if detector.get("chip_distortion") is not None else None)
        # GDPS overlays trace_sca_x/y directly on the L2 array. The earlier
        # ctx0001 implementation uses FITS reference pixels with origin 1.
        self._center = np.array([detector["crpix1"], detector["crpix2"]])
        if self.distortion is None:
            self._center -= 1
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

    @property
    def orders(self):
        """Only orders with a complete coefficient set, excluding placeholders."""
        return tuple(sorted(int(k.replace("m", "-")) for k, v in self._orders.items()
                            if v and all(v.get(key) is not None for key in self._coefficient_keys)))

    def reference_positions(self, detector, xy):
        """Batch the first-order reference positions needed for stellar registration."""
        t = self.trace(detector, *xy.T, wavelength=[self.reference_wavelength])
        return np.column_stack((t.x[:, 0], t.y[:, 0]))

    def field_pixels(self, detector, focal):
        """Convert field angles in arcsec to ideal, undistorted SCA pixels."""
        centre = self._sca_centers[_detector_number(detector)]
        return self._center + (focal / self._pixel_scale - centre * self._plate_scale) * [self._x_sign, 1.]

    def field_to_sca(self, detector, focal_x, focal_y):
        """Convert field angles in degrees to the model's direct SCA pixels."""
        focal = np.stack(np.broadcast_arrays(focal_x, focal_y), axis=-1)
        xy = self.field_pixels(detector, focal * 3600.)
        x, y = xy[..., 0], xy[..., 1]
        if self.distortion is not None:
            return self.distortion.transform(_detector_number(detector), x, y)
        return x, y

    def trace(
        self, detector, x, y, *, order=1, wavelength=None, output_detector=None
    ) -> Trace:
        """Evaluate in a specified exposure's detector coordinates.

        The detector, x and y identify the undispersed position in the same
        pointing as the exposure. Integer pixels are pixel centers.
        The output detector defaults to the input detector and can be set for
        a trace reaching a neighboring detector. Samples off the output SCA
        are retained for the caller to clip against detector bounds. For
        matching arrays of positions, the last output axis is wavelength.
        With GDPS, supply its distorted reference SCA pixels (field_to_sca),
        not raw GWCS pixels. Output beyond its distortion margin is NaN.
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
        x, y = np.broadcast_arrays(np.asarray(x, dtype=float), np.asarray(y, dtype=float))
        if not np.all(np.isfinite([x, y])):
            raise ValueError("The undispersed detector position must be finite")

        if self.distortion is not None:
            x, y = self.distortion.transform(source_sca, x, y, inverse=True)
            if not np.all(np.isfinite([x, y])):
                raise ValueError("Direct position outside the GDPS distortion domain.")
        sx, sy = self._sca_centers[source_sca]
        scale = self._plate_scale * self._pixel_scale / 3600
        focal_x = (sx + self._x_sign * (x - self._center[0]) / self._plate_scale) * scale
        focal_y = (sy + (y - self._center[1]) / self._plate_scale) * scale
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
        delta_x = polyval(delta_y, np.asarray(crv)[..., None], tensor=False)
        tx, ty = self._sca_centers[target_sca]
        trace_x = self._center[0] + self._x_sign * self._plate_scale * (ref_x[..., None] + delta_x * trace_scale - tx)
        trace_y = self._center[1] + self._plate_scale * (ref_y[..., None] + delta_y * trace_scale - ty)
        if not np.all(np.isfinite([trace_x, trace_y])):
            raise ValueError(f"Nonfinite trace from {self.path} for detector {detector}")
        if self.distortion is not None:
            trace_x, trace_y = self.distortion.transform(target_sca, trace_x, trace_y)
        return Trace(wavelength, trace_x, trace_y)


@cache
def _bundled_model(element, optmodel=None):
    name, _ = _reference_names(element, optmodel)
    with as_file(files(__package__) / "references" / name) as path:
        return OpticalModel(path)


def _select_model(element, optmodel):
    if optmodel is None or str(optmodel) in ("gdps", "ctx0001"):
        return _bundled_model(element, optmodel)
    model = OpticalModel(optmodel)
    if model.disperser != {"G150": "GRISM", "P127": "PRISM"}[element]:
        raise ValueError(f"The optical model is for {model.disperser}, exposure is {element}.")
    return model


def _model_xy(exp, model, xy, sky=None):
    """Convert one or many L2 positions to the optical model's input frame.

    Retain the original L2 pixels for footprint tests and registration.
    GDPS projects the sky directly, then round-trips through the reference
    SCA with separate forward and inverse polynomials even for width one.
    """
    if getattr(model, "distortion", None) is None:
        return xy
    if sky is None:
        if exp.wcs is None:
            raise ValueError("GDPS needs the L2 WCS to project --xy onto the sky.")
        sky = exp.wcs(*xy, with_bounding_box=False)
    x, y = model.field_to_sca(exp.detector, *gdps.field_angles(exp, *sky))
    # A forward transform near the margin can move a catalogue entry beyond
    # the inverse polynomial's domain. Exclude it before batch evaluation.
    valid = model.distortion.valid(x, y)
    if np.ndim(x) == 0 and not valid:
        raise ValueError(f"Direct position outside the GDPS distortion domain of {exp.detector}.")
    return np.where(valid, x, np.nan), np.where(valid, y, np.nan)


def _check_footprint(exp, x, y, trace):
    """Keep extrapolated direct positions only when the dispersed trace is visible."""
    if exp.on_detector(x, y):
        return
    if not exp.on_detector(trace.x, trace.y).any():
        raise ValueError(f"Target and trace are outside {exp.path.name}'s WFI detector.")
    warnings.warn(f"{exp.path.name}: direct position outside the detector, extrapolating the WCS.",
                  stacklevel=3)


def _target_trace(exp, model, ra, dec, stars, *, order=1, wavelength=None, allow_off_detector=True,
                  field_registration=None):
    """Predict a target and retain its stellar fit to register the rest of the field."""
    x, y = exp.detector_position((ra, dec), allow_off_detector=allow_off_detector)
    model_xy = _model_xy(exp, model, (x, y), (ra, dec))
    fit = None
    dx = dy = 0.
    if field_registration is not None:
        from .field import _bind
        if stars is not None:
            raise ValueError("Choose either registration_stars or field_registration.")
        fit = _bind(exp, model, field_registration)
    elif stars is not None:
        fit = fit_registration(model, exp.detector, exp.wcs, *read_stars(stars, exp, model=model))
    if fit is not None:
        dx, dy = fit.offset(x, y)
        if fit.extrapolated(x, y):
            hull = "map training" if field_registration is not None else "stellar"
            warnings.warn(f"{exp.path.name}: Extrapolating registration outside the {hull} hull.", stacklevel=3)

    def predict(wave):
        t = model.trace(exp.detector, *model_xy, order=order, wavelength=wave)
        return Trace(t.wavelength, t.x + dx, t.y + dy)

    trace = predict(wavelength)
    if not exp.on_detector(x, y):
        # A requested line can miss the chip even if the full trace crosses it.
        _check_footprint(exp, x, y, trace if wavelength is None else predict(None))
    return trace, fit, (float(dx), float(dy))


def get_trace(filename, ra, dec, *, order=1, wavelength=None, optmodel=None, registration_stars=None,
              field_registration=None, clip=False, allow_off_detector=True, return_offset=False):
    """Return (xpix, ypix, wavelength) arrays for G150 (0, 1, 2) or P127 (1).

    Give ICRS degrees and optionally wavelengths in Å. Pixels are zero-based
    on the input detector. Set clip=True for on-detector samples only.
    Defaults to in-flight GDPS for G150 and ctx0001 for P127.
    Set optmodel="ctx0001" for the ground G150 model or supply a YAML path.
    GDPS returns NaN outside its 1000-pixel distortion margin.
    An off-detector direct position requires an intersecting trace. The
    stellar match CSV, measure_gaia_stars table or a register_field solution
    (field_registration) supplies first-order shifts,
    approximate for other orders.

    Set return_offset=True to append (dx, dy) as a fourth result. These
    signed detector pixels have already been added to the trace before
    clipping. Without registration the offset is (0., 0.).
    """
    from .products import open_exposure

    with open_exposure(filename, lazy=True) as exp:
        trace, _, offset = _target_trace(
            exp, _select_model(exp.element, optmodel), ra, dec, registration_stars,
            order=order, wavelength=wavelength, allow_off_detector=allow_off_detector,
            field_registration=field_registration)
        keep = exp.on_detector(trace.x, trace.y) if clip else slice(None)
        result = trace.x[keep], trace.y[keep], trace.wavelength[keep]
        return (*result, offset) if return_offset else result


def get_trace_offset(filename, ra, dec, *, registration_stars=None, field_registration=None,
                     optmodel=None, allow_off_detector=True):
    """Preview the first-order (dx, dy) in detector pixels at an ICRS target.

    Supply the table from measure_gaia_stars or its CSV as registration_stars,
    or a register_field solution or ECSV as field_registration. The result is
    the full translation to add to the unregistered optical model at this
    position, including any detector map and field rotation. The same model,
    footprint and extrapolation checks apply as in get_trace.
    """
    from .products import open_exposure

    if registration_stars is None and field_registration is None:
        raise ValueError("Supply registration_stars or field_registration to preview an offset.")
    with open_exposure(filename, lazy=True) as exp:
        model = _select_model(exp.element, optmodel)
        # A translation is independent of wavelength. Only off-detector
        # targets need the full trace for the footprint check.
        _, _, offset = _target_trace(
            exp, model, ra, dec, registration_stars, wavelength=[model.reference_wavelength],
            field_registration=field_registration, allow_off_detector=allow_off_detector)
        return offset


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
            self.inflight = meta.get("filename") == gdps.ABSFLUX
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
                # The 20261214 sensitivity instead takes a rate density per nm.
                per_nm = (reference_response if self.inflight else
                          reference_response / np.gradient(wavelength_nm, edge_order=2))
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
