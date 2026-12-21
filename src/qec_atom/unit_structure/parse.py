"""
`parse_unit_structure`: decompose a noisy template memory circuit, lossy or lossless,
into its `UnitStructure` by running the stages of `_parse` once.
"""

from __future__ import annotations

import stim

from qec_atom.circuit_maps import has_loss_instructions, strip_loss_instructions
from qec_atom.loss_sites import enumerate_loss_sites
from qec_atom.unit_structure._parse.assemble import assemble_unit_structure
from qec_atom.unit_structure._parse.boundary import unit_boundaries
from qec_atom.unit_structure._parse.fixed_point import check_fixed_point
from qec_atom.unit_structure._parse.loss_form import (
    LossForms,
    has_unreloaded_wire,
    loss_footprints,
    loss_forms,
)
from qec_atom.unit_structure._parse.partition import UnitPartition, partition_units
from qec_atom.unit_structure._parse.tiling import tile
from qec_atom.unit_structure.types import UnitStructure


def _loss_forms(circuit: stim.Circuit, partition: UnitPartition) -> LossForms:
    """
    Return the loss form of each declared unit of a lossy template circuit.

    Raises:
        ValueError: When some atom is never reloaded, so no unit repeats another.

    """
    sites = enumerate_loss_sites(circuit)
    if has_unreloaded_wire(circuit, sites, partition):
        raise ValueError(
            "the lossy template circuit holds an atom that is never reloaded: its "
            "wire has a loss site in every unit, so the losses accumulate and no "
            "unit repeats another. Such a circuit has no body; sample it whole "
            "with TableauSampler, or build a teleportation memory, which reloads "
            "every atom."
        )
    return loss_forms(sites, loss_footprints(circuit, sites), partition)


def parse_unit_structure(
    circuit: stim.Circuit, *, unit_rounds: int, unit_offset: int
) -> UnitStructure:
    """
    Decompose a noisy template memory circuit into its `UnitStructure`.

    The head and tail units that differ from the middle unit form the prologue and
    the epilogue, and the epilogue grows until the body's imprints reach body-shaped
    units. The Pauli layer is parsed from the circuit with its loss instructions
    stripped; on a lossy template a unit matches the middle unit only if its loss
    form matches too. The tiling is cut from the circuit as supplied, and one body
    block must map the noiseless state at the end of the prologue to itself. The
    result covers one residue class of round counts modulo `unit_rounds`.

    Args:
        circuit: Template memory circuit, lossy or lossless, holding at least
            `MIN_BODY_UNITS` body units, with an integer round as the third
            coordinate of every detector.
        unit_rounds: Detector rounds per unit.
        unit_offset: Detector round `r` lies in unit `(r - unit_offset) //
            unit_rounds`; `qec_atom.experiment.memory_unit_spec` gives both for the
            memory circuits.

    Returns:
        The `UnitStructure`, with the tiling of the circuit as supplied.

    Raises:
        TypeError: When `circuit` is not a `stim.Circuit`.
        TemplateTooShortError: When the template holds too few units.
        ValueError: When the circuit cannot be decomposed at the declared units.

    """
    if not isinstance(circuit, stim.Circuit):
        raise TypeError(f"expected a stim.Circuit, got {type(circuit).__name__}")
    is_lossy = has_loss_instructions(circuit)
    pauli_circuit = strip_loss_instructions(circuit) if is_lossy else circuit
    partition = partition_units(
        pauli_circuit, unit_rounds=unit_rounds, unit_offset=unit_offset
    )
    forms = _loss_forms(circuit, partition) if is_lossy else ()
    prologue_units, epilogue_units = unit_boundaries(partition, forms)
    layers = assemble_unit_structure(partition, prologue_units, epilogue_units)
    tiling = tile(circuit, layers)
    check_fixed_point(tiling)
    return layers.with_tiling(tiling)
