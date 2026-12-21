"""
CSS codes and their CNOT schedules: `CSSCode`, the GF(2) module, greedy edge coloring,
and small reference codes. Lifted-product and group-algebra names are imported from
their own modules.
"""

from qec_atom.codes import gf2
from qec_atom.codes.css_code import CSSCode
from qec_atom.codes.schedules import Schedule, greedy_edge_coloring
from qec_atom.codes.standard_codes import repetition_code, rotated_surface_code, steane

__all__ = [
    "CSSCode",
    "Schedule",
    "gf2",
    "greedy_edge_coloring",
    "repetition_code",
    "rotated_surface_code",
    "steane",
]
