"""Registration and single or joint spectral extraction for Roman WFI."""

from .components import Component, JointExtraction, extract_components
from .registration import Registration, fit_registration
from .roman_trace import get_trace

__all__ = ["Component", "JointExtraction", "Registration", "extract_components", "fit_registration", "get_trace"]
