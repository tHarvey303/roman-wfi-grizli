"""Registration and single or joint spectral extraction for Roman WFI."""

from .components import Component, JointExtraction, extract_components
from .contaminants import find_contaminants
from .cross_orders import CrossOrderResult, model_cross_orders
from .field import FieldRegistration, register_field
from .gaia import measure_gaia_stars
from .registration import Registration, fit_registration
from .roman_trace import get_trace, get_trace_offset

__all__ = [
    "Component", "JointExtraction", "Registration", "extract_components",
    "FieldRegistration", "find_contaminants", "fit_registration", "get_trace",
    "CrossOrderResult", "get_trace_offset", "measure_gaia_stars", "model_cross_orders", "register_field",
]
