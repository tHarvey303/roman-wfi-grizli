"""Read Roman WFI L2 calibrated rate images without modifying the inputs."""

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import asdf
from astropy.coordinates import SkyCoord
import numpy as np
import roman_datamodels  # Registers Roman ASDF tags.


ELEMENTS = {"GRISM": "G150", "G150": "G150", "PRISM": "P127", "P127": "P127"}


def dispersion_position_angle(wcs, x, y):
    """Sky PA east of north, from the blue to the red side of the trace."""
    if wcs is None or len(x) < 2:
        return None
    bounds = np.array([len(x)//3, 2*len(x)//3])
    try:
        ra, dec = wcs(np.asarray(x)[bounds], np.asarray(y)[bounds], with_bounding_box=False)
        if not np.all(np.isfinite([ra, dec])):
            return None
        sky = SkyCoord(ra, dec, unit="deg")
        if sky[0].separation(sky[1]).degree > 0:
            return float(sky[0].position_angle(sky[1]).degree)
    except (ValueError, TypeError):
        return None
    return None


def archived_dispersion_position_angle(path, x, y):
    """Recover the physical PA for an extraction written before DISP_PA."""
    source = Path(path)
    sidecar = source.with_name(source.name.replace("_cal.asdf", "_wcs.asdf"))
    for candidate in dict.fromkeys((sidecar, source)):
        if not candidate.is_file():
            continue
        try:
            with asdf.open(candidate, lazy_load=True) as af:
                root = af["roman"]
                wcs = root.get("wcs_l2")
                if wcs is None:
                    wcs = root.get("meta", {}).get("wcs")
                angle = dispersion_position_angle(wcs, x, y)
                if angle is not None:
                    return angle
        except (OSError, KeyError, TypeError, ValueError):
            continue
    return None


@dataclass
class Exposure:
    path: Path
    element: str
    detector: str
    science: np.ndarray
    error: np.ndarray
    dq: np.ndarray
    wcs: object
    roll: float | None
    context: str | None
    obstime: object | None = None
    observation_id: str | None = None
    pointing: dict | None = None
    va_scale: float | None = None
    cal_version: str | None = None

    def detector_position(self, sky, *, allow_off_detector=False):
        """Project one ICRS coordinate onto this exposure's undispersed frame."""
        if self.wcs is None:
            raise ValueError(f"{self.path.name} has no WCS. Supply --xy for this exposure.")
        x, y = self.wcs.invert(*sky, with_bounding_box=False)
        return self.check_position((x, y), allow_off_detector=allow_off_detector)

    def on_detector(self, x, y):
        """Test zero-based pixel centres against the outer detector edges."""
        ny, nx = self.science.shape
        return (x >= -.5) & (x < nx - .5) & (y >= -.5) & (y < ny - .5)

    def check_position(self, xy, *, allow_off_detector=False):
        x, y = (float(value) for value in xy)
        if not np.isfinite([x, y]).all():
            raise ValueError(f"Nonfinite detector position in {self.path.name}.")
        if not allow_off_detector and not self.on_detector(x, y):
            raise ValueError(f"Target ({x:.2f}, {y:.2f}) is outside {self.path.name}'s WFI detector.")
        return x, y


@contextmanager
def open_exposure(path, *, element=None, lazy=False):
    """Keep the ASDF open, optionally leaving detector arrays lazy for WCS queries."""
    path = Path(path).resolve()
    with asdf.open(path, lazy_load=True) as af:
        image = af.tree.get("roman", {})
        meta = image.get("meta", {})
        instrument = meta.get("instrument", {})
        if instrument.get("name") != "WFI" or any(k not in image for k in ("data", "err", "dq")):
            raise ValueError(f"{path.name} is missing the Roman L2 WFI data, err or dq planes.")
        recorded = ELEMENTS.get(str(instrument.get("optical_element", "")).upper())
        if recorded and element and recorded != element:
            raise ValueError(f"{path.name} is {recorded}, but --element requests {element}.")
        selected = recorded or element
        if selected is None:
            raise ValueError(f"{path.name} has no spectroscopic element in its metadata. "
                             "Use --element only for a dispersed simulation with imaging metadata.")
        if meta.get("cal_step", {}).get("flux") == "COMPLETE":
            raise ValueError(f"{path.name} is flux-converted. Supply the L2 rate image in DN/s.")
        if image["data"].shape != (4088, 4088):
            raise ValueError(f"{path.name} must be a 4088 × 4088 L2 detector exposure.")
        detector = instrument.get("detector")
        if detector not in {f"WFI{i:02d}" for i in range(1, 19)}:
            raise ValueError(f"Invalid Roman WFI detector {detector!r} in {path.name}.")
        wcsinfo = meta.get("wcsinfo", {})
        roll = meta.get("pointing", {}).get("pa_aperture", wcsinfo.get("roll_ref"))
        if roll is None or not np.isfinite(roll) or not 0 <= roll <= 360:
            roll = wcsinfo.get("roll_ref")
        roll = float(roll) if roll is not None and np.isfinite(roll) and 0 <= roll <= 360 else None
        planes = image["data"], image["err"], image["dq"]
        if not lazy:
            planes = tuple(map(np.asarray, planes))
        timing = meta.get("exposure", {})
        yield Exposure(
            path, selected, detector, *planes, meta.get("wcs"), roll,
            meta.get("ref_file", {}).get("crds", {}).get("context"),
            timing.get("mid_time", timing.get("start_time")),
            meta.get("observation", {}).get("observation_id"),
            meta.get("pointing"), meta.get("velocity_aberration", {}).get("scale_factor"),
            meta.get("calibration_software_version"),
        )
