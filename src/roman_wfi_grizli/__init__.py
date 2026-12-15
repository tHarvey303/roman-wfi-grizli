"""Registration and single or joint spectral extraction for Roman WFI."""

from .components import Component, JointExtraction, extract_components
from .contaminants import find_contaminants
from .field import FieldRegistration, register_field
from .gaia import measure_gaia_stars
from .registration import Registration, fit_registration
from .roman_trace import get_trace, get_trace_offset

__all__ = [
    "Component", "JointExtraction", "Registration", "extract_components",
    "FieldRegistration", "find_contaminants", "fit_registration", "get_trace",
    "get_trace_offset", "measure_gaia_stars", "register_field",
]
