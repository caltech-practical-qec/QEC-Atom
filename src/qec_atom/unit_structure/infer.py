"""
`infer_unit_rounds`: the unit length of an external template circuit that declares
none. The unit offset is never inferred.
"""

from __future__ import annotations

import logging

import numpy as np
import stim

from qec_atom.circuit_maps import detector_rounds
from qec_atom.unit_structure._parse.boundary import MIN_BODY_UNITS
from qec_atom.unit_structure.parse import parse_unit_structure

logger = logging.getLogger(__name__)


def _repeat_body_rounds(circuit: stim.Circuit) -> int | None:
    """
    Return the number of distinct detector rounds in the body of the circuit's single
    top-level `REPEAT` block, or None when it has no such block or the body declares
    no detector.
    """
    repeats = [inst for inst in circuit if isinstance(inst, stim.CircuitRepeatBlock)]
    if len(repeats) != 1:
        return None
    coords = repeats[0].body_copy().get_detector_coordinates()
    rounds = {tuple(c)[2] for c in coords.values() if len(c) > 2}
    return len(rounds) or None


def infer_unit_rounds(circuit: stim.Circuit, *, unit_offset: int) -> int:
    """
    Return the smallest unit length at which `parse_unit_structure` accepts the
    circuit.

    The candidates run from 1 to the detector rounds of the circuit's single
    top-level `REPEAT` body when it has one, and otherwise to the number of detector
    rounds divided by `MIN_BODY_UNITS`. Each candidate costs one parse.

    Args:
        circuit: Template memory circuit, with `(x, y, round, type)` detector
            coordinates.
        unit_offset: Detector round `r` lies in unit `(r - unit_offset) //
            unit_rounds`; declared by the caller.

    Returns:
        The unit length `unit_rounds` to pass to `parse_unit_structure`.

    Raises:
        TypeError: When `circuit` is not a `stim.Circuit`.
        ValueError: When a detector lacks `(x, y, round, type)` coordinates, or the
            parse refuses every candidate; the last refusal is chained.

    """
    if not isinstance(circuit, stim.Circuit):
        raise TypeError(f"expected a stim.Circuit, got {type(circuit).__name__}")
    num_rounds = int(np.unique(detector_rounds(circuit)).size)
    bound = _repeat_body_rounds(circuit) or max(1, num_rounds // MIN_BODY_UNITS)
    last: ValueError | None = None
    for unit_rounds in range(1, bound + 1):
        try:
            parse_unit_structure(
                circuit, unit_rounds=unit_rounds, unit_offset=unit_offset
            )
        except ValueError as error:
            logger.info("unit length %d refused: %s", unit_rounds, error)
            last = error
            continue
        return unit_rounds
    raise ValueError(
        f"parse_unit_structure accepts the circuit at no unit length: tried every "
        f"unit length from 1 to {bound} at unit_offset={unit_offset}."
    ) from last
