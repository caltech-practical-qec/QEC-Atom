"""
The loss form of each declared unit of a lossy template circuit: the wires whose loss
can change a detector of the unit, each with all of its loss sites. `unit_boundaries`
compares it beside the Pauli-layer form.
"""

from __future__ import annotations

import collections
import dataclasses

import numpy as np
import numpy.typing as npt
import stim

from qec_atom.circuit_maps import position_rounds, relabel_swaps
from qec_atom.loss_sites import LossSiteTable
from qec_atom.unit_structure._parse.partition import (
    PROBABILITY_DIGITS,
    UnitPartition,
    _row_key,
)

LongArray = npt.NDArray[np.int64]

#: `(relative round, x, y, type)` of the detectors of one unit, sorted.
_Rows = tuple[tuple[int, float, float, float], ...]

#: Key of one loss site in a wire of a unit's loss form: its rounded probability,
#: whether it is a pair site, and the detectors of the unit in the footprint of the
#: wire's atom.
_LossSiteKey = tuple[float, bool, _Rows]

#: Key of one wire in a unit's loss form: the keys of all its loss sites, sorted.
_WireKey = tuple[_LossSiteKey, ...]

#: Loss forms of the declared units, one multiset of `_WireKey` per unit.
LossForms = tuple[collections.Counter[_WireKey], ...]


def _is_operation(name: str) -> bool:
    """
    Return whether an instruction acts on the state: a unitary gate, a measurement or
    a reset. Noise channels, annotations and `TICK` do not.
    """
    data = stim.gate_data(name)
    return bool(data.is_unitary or data.produces_measurements or data.is_reset)


def _atom_detectors(flat: stim.Circuit) -> tuple[LongArray, dict[int, set[int]]]:
    """
    Find, before every operation of a circuit, the detectors whose detecting region
    holds each atom there.

    Args:
        flat: A flat circuit in which each qubit index names one atom
            (`relabel_swaps`).

    Returns:
        `(operations, held)`: int64 `[n_operations]`, the flat positions of the
        operations in order, and a map from `gap * num_qubits + atom` to the
        detector ids whose detecting region is not the identity on `atom` in gap
        `gap`, the stretch of the circuit between operation `gap - 1` and operation
        `gap`. An absent key holds no detector.

    """
    probe = stim.Circuit()
    operations: list[int] = []
    for position, instruction in enumerate(flat):
        if instruction.name == "TICK":
            continue
        if _is_operation(instruction.name):
            operations.append(position)
            probe.append("TICK")
        probe.append(instruction)
    held: dict[int, set[int]] = collections.defaultdict(set)
    num_qubits = flat.num_qubits
    for target, regions in probe.detecting_regions().items():
        if not target.is_relative_detector_id():
            continue
        for gap, pauli in regions.items():
            for atom in pauli.pauli_indices():
                held[gap * num_qubits + atom].add(target.val)
    return np.asarray(operations, dtype=np.int64), held


@dataclasses.dataclass(frozen=True)
class LossFootprints:
    """
    The footprint of every loss site, one per lost atom.

    Attributes:
        first: Per site, the detector ids in the footprint of its first (or only)
            atom.
        second: Per site, the detector ids in the footprint of the second atom of a
            pair site; empty for a single site.

    """

    first: tuple[frozenset[int], ...]
    second: tuple[frozenset[int], ...]


def loss_footprints(circuit: stim.Circuit, sites: LossSiteTable) -> LossFootprints:
    """
    Return the footprint of each atom a loss site loses: the detectors whose
    detecting region holds the atom somewhere between the site and the reload that
    ends its wire.

    A lost atom misses every later operation of its wire, so its loss can change no
    detector outside the footprint. The footprint is an upper bound: the canceled
    operations can leave a detector of the footprint unchanged.

    Args:
        circuit: The lossy circuit; `REPEAT` blocks are flattened and each `SWAP`
            is read as a relabeling, so a loss follows its atom.
        sites: `enumerate_loss_sites(circuit)`.

    Returns:
        The footprints in site order.

    """
    flat = relabel_swaps(circuit)
    operations, held = _atom_detectors(flat)
    num_qubits = flat.num_qubits
    cache: dict[tuple[int, int, int], frozenset[int]] = {}

    def of_atom(atom: int, first_gap: int, stop_gap: int) -> frozenset[int]:
        key = (atom, first_gap, stop_gap)
        if key not in cache:
            detectors: set[int] = set()
            for gap in range(first_gap, stop_gap):
                detectors |= held.get(gap * num_qubits + atom, set())
            cache[key] = frozenset(detectors)
        return cache[key]

    first_gaps = np.searchsorted(operations, sites.instr_idx, side="right")
    # The reload itself is operation `wire_end`; the gap before it is the last one
    # of the wire.
    stop_gaps = np.searchsorted(operations, sites.wire_end, side="right")
    first: list[frozenset[int]] = []
    second: list[frozenset[int]] = []
    for site in range(len(sites)):
        gap = int(first_gaps[site])
        first.append(
            of_atom(int(sites.q0[site]), gap, int(stop_gaps[sites.wire0[site]]))
        )
        second.append(
            of_atom(int(sites.q1[site]), gap, int(stop_gaps[sites.wire1[site]]))
            if sites.q1[site] >= 0
            else frozenset()
        )
    return LossFootprints(first=tuple(first), second=tuple(second))


def _unit_rows(footprint: frozenset[int], partition: UnitPartition) -> dict[int, _Rows]:
    """
    Split a footprint by declared unit: a map from each unit it reaches to its
    detectors in that unit, as sorted `(relative round, x, y, type)`.
    """
    view, dem = partition.view, partition.dem
    by_unit: dict[int, list[tuple[int, float, float, float]]] = {}
    for detector in footprint:
        unit = int(view.slice_of_det[detector])
        by_unit.setdefault(unit, []).append(
            _row_key(dem, detector, int(view.first_round[unit]))
        )
    return {unit: tuple(sorted(rows)) for unit, rows in by_unit.items()}


def loss_forms(
    sites: LossSiteTable, footprints: LossFootprints, partition: UnitPartition
) -> LossForms:
    """
    Return the loss form of each declared unit: the multiset of the wires whose
    footprint reaches the unit.

    A wire is keyed by all of its loss sites, each with its probability, its pair
    flag and the unit's detectors in the footprint of the wire's own atom, in
    coordinates relative to the unit; a site whose footprint misses the unit keeps
    its place with no detectors. The whole wire is compared because only its first
    loss has an effect and the lost measurements do not say where it happened. The
    footprint outside the unit is left out, so a unit's form does not depend on what
    follows it. Sites of probability 0 are skipped. A pair site appears in the wire
    of each of its atoms with that atom's footprint, and is not followed further
    into the other atom's wire.

    Args:
        sites: The loss sites of the lossy template circuit.
        footprints: `loss_footprints` of the same circuit.
        partition: The declared units of the template circuit's Pauli layer; the
            detector ids are those of the lossy circuit.

    Returns:
        One multiset per declared unit, in circuit order.

    """
    rows: dict[frozenset[int], dict[int, _Rows]] = {}
    wire_sites: list[list[tuple[float, bool, dict[int, _Rows]]]] = [
        [] for _ in range(sites.num_wires)
    ]
    for site in range(len(sites)):
        prob = round(float(sites.prob[site]), PROBABILITY_DIGITS)
        if prob == 0.0:
            continue
        is_pair = bool(sites.q1[site] >= 0)
        atoms = [(int(sites.wire0[site]), footprints.first[site])]
        if is_pair:
            atoms.append((int(sites.wire1[site]), footprints.second[site]))
        for wire, footprint in atoms:
            if footprint not in rows:
                rows[footprint] = _unit_rows(footprint, partition)
            wire_sites[wire].append((prob, is_pair, rows[footprint]))
    forms: list[collections.Counter[_WireKey]] = [
        collections.Counter() for _ in range(partition.view.num_slices)
    ]
    for members in wire_sites:
        for unit in sorted({unit for _, _, by_unit in members for unit in by_unit}):
            forms[unit][
                tuple(
                    sorted(
                        (prob, is_pair, by_unit.get(unit, ()))
                        for prob, is_pair, by_unit in members
                    )
                )
            ] += 1
    return tuple(forms)


def has_unreloaded_wire(
    circuit: stim.Circuit, sites: LossSiteTable, partition: UnitPartition
) -> bool:
    """
    Return whether some wire holds a loss site in every declared unit, so that its
    atom is never reloaded while the template runs and no unit repeats another.

    Args:
        circuit: The lossy template circuit.
        sites: `enumerate_loss_sites(circuit)`.
        partition: The declared units of the template circuit's Pauli layer.

    """
    view = partition.view
    flat = circuit.flattened()
    rounds = position_rounds(flat, partition.dem.det_round)[: len(flat)]
    first_unit = (int(view.first_round[0]) - partition.unit_offset) // (
        partition.unit_rounds
    )
    position_unit = np.minimum(
        (rounds - partition.unit_offset) // partition.unit_rounds - first_unit,
        view.num_slices - 1,
    )
    site_unit = position_unit[sites.instr_idx]
    seen = np.zeros((sites.num_wires, view.num_slices), dtype=bool)
    seen[sites.wire0, site_unit] = True
    pair = sites.is_pair
    seen[sites.wire1[pair], site_unit[pair]] = True
    return bool(seen.all(axis=1).any())
