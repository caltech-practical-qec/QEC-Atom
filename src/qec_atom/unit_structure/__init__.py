"""
The unit decomposition of a template memory circuit: `parse_unit_structure` returns
its `UnitStructure` (the Pauli layer and the `CircuitTiling`), and
`compose_unit_structure` composes it back into the DEM at any admissible round count.
"""

from qec_atom.unit_structure.compose import compose_unit_structure
from qec_atom.unit_structure.infer import infer_unit_rounds
from qec_atom.unit_structure.parse import parse_unit_structure
from qec_atom.unit_structure.types import (
    CircuitBlock,
    CircuitTiling,
    TemplateTooShortError,
    UnitBlock,
    UnitStructure,
)

__all__ = [
    "CircuitBlock",
    "CircuitTiling",
    "TemplateTooShortError",
    "UnitBlock",
    "UnitStructure",
    "compose_unit_structure",
    "infer_unit_rounds",
    "parse_unit_structure",
]
