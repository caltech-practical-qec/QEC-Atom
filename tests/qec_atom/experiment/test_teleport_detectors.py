"""
Tests of the detector definition of the memory circuits, rebuilt independently from
the `FullShotContext` tables.

Per check, the absolute syndrome is the measured parity XOR the sign (in a
teleportation round also XOR the projection outcome, which becomes the new sign). A
detector is the absolute syndrome XOR the previous round's, or the absolute syndrome
alone in the first round of a check and in the round after a teleportation round.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from qec_atom.codes import CSSCode, repetition_code, rotated_surface_code, steane
from qec_atom.circuit_maps import build_m2d_matrix
from qec_atom.experiment import (
    AtomicNoiseParams,
    FullShotContext,
    MemoryCircuitParams,
    build_full_shot_context,
)

from ..memory_params import memory_params


def _noiseless_context(code: CSSCode, params: MemoryCircuitParams) -> FullShotContext:
    """The builder's context with no noise injected."""
    return build_full_shot_context(code, params, AtomicNoiseParams())

CODES: dict[str, CSSCode] = {
    "repetition": repetition_code(3),
    "steane": steane(),
    "surface": rotated_surface_code(3),
}
TELE_PERIODS = [None, 1, 2, 3]
#: `(tele_period, tele_gadget)`: the standard memory once, each teleportation memory
#: per gadget.
TELE_CASES = [(None, "onebit")] + [
    (p, g) for p in TELE_PERIODS if p is not None for g in ("onebit", "knill")
]
ROUNDS = [6, 7]
#: Per gadget and check type, the readout whose parities give a teleportation round's
#: detectors. A check type a gadget does not list is measured by its ancillas in the
#: teleportation round, as in a standard round.
READ_ROLE = {
    "onebit": {"Z": "teleport"},
    "knill": {"X": "partner", "Z": "teleport"},
}

Key = tuple[str, int]


def _supports(code: CSSCode, check_type: str) -> list[list[int]]:
    count = code.mx if check_type == "X" else code.mz
    support = code.x_support if check_type == "X" else code.z_support
    return [list(support(j)) for j in range(count)]


def _readout_parities(
    records: FullShotContext, code: CSSCode, role: str, round_: int, check_type: str
) -> list[frozenset[int]]:
    """Per check, the records of one transversal readout on the check's support."""
    (readout,) = [r for r in records.readouts if r.role == role and r.round == round_]
    offset = min(readout.qubits)
    record_of = {q - offset: m for q, m in zip(readout.qubits, readout.meas)}
    return [frozenset(record_of[i] for i in s) for s in _supports(code, check_type)]


def _expected_detectors(
    records: FullShotContext,
    code: CSSCode,
    basis: str,
    rounds: int,
    tele_period: int | None,
    tele_gadget: str,
) -> dict[tuple[int, str, int], frozenset[int]]:
    """Every detector's measurement set, keyed by (round, check type, check)."""
    ancilla = {(a.round, a.check_type, a.check): a.meas for a in records.ancillas}
    is_tele = {r: tele_period is not None and r % tele_period == 0 for r in range(rounds + 2)}
    sign: dict[Key, frozenset[int] | None] = {}
    prev: dict[Key, frozenset[int] | None] = {}
    for check_type in "XZ":
        for j in range(code.mx if check_type == "X" else code.mz):
            key = (check_type, j)
            sign[key] = frozenset() if check_type == basis else None
            prev[key] = None
    out: dict[tuple[int, str, int], frozenset[int]] = {}
    for r in range(1, rounds + 2):
        final = r == rounds + 1
        for check_type in "XZ":
            if final and check_type != basis:
                continue
            count = code.mx if check_type == "X" else code.mz
            teleported = (
                is_tele[r] and not final and check_type in READ_ROLE[tele_gadget]
            )
            if final:
                measured = _readout_parities(records, code, "final", r, check_type)
            elif teleported:
                role = READ_ROLE[tele_gadget][check_type]
                measured = _readout_parities(records, code, role, r, check_type)
            else:
                measured = [frozenset([ancilla[(r, check_type, j)]]) for j in range(count)]
            for j in range(count):
                key = (check_type, j)
                if sign[key] is None:
                    # The first check of a type sets its sign; a teleportation round
                    # sets the new code's, its projection.
                    sign[key] = (
                        frozenset([ancilla[(r, check_type, j)]]) if teleported else measured[j]
                    )
                    continue
                absolute = measured[j] ^ sign[key]
                if teleported:
                    projection = frozenset([ancilla[(r, check_type, j)]])
                    absolute ^= projection
                    sign[key] = projection
                out[(r, check_type, j)] = absolute if prev[key] is None else absolute ^ prev[key]
                prev[key] = None if teleported else absolute
    return out


@pytest.mark.parametrize("rounds", ROUNDS)
@pytest.mark.parametrize(("tele_period", "tele_gadget"), TELE_CASES)
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_detectors_match_the_definition(
    name: str, basis: str, tele_period: int | None, tele_gadget: str, rounds: int
) -> None:
    """
    Every detector's measurement set is the one the definition gives.
    """
    code = CODES[name]
    records = _noiseless_context(code, memory_params(basis, rounds, tele_period, tele_gadget=tele_gadget))  # type: ignore[arg-type]
    expected = _expected_detectors(records, code, basis, rounds, tele_period, tele_gadget)
    m2d = build_m2d_matrix(records.circuit).tocsr()
    assert len(records.detectors) == len(expected)
    for i, d in enumerate(records.detectors):
        row = frozenset(m2d.indices[m2d.indptr[i] : m2d.indptr[i + 1]].tolist())
        assert row == expected[(d.round, d.check_type, d.check)], (i, d)


@pytest.mark.parametrize("tele_period", [2, 3])
def test_no_detector_holds_an_older_projection(tele_period: int) -> None:
    """
    A projection outcome enters only the teleportation round's detector and the next
    round's.
    """
    code, rounds = steane(), 4 * tele_period
    records = _noiseless_context(code, memory_params("Z", rounds, tele_period))
    m2d = build_m2d_matrix(records.circuit).tocsc()
    det_round = np.array([d.round for d in records.detectors])
    for a in records.ancillas:
        if a.round == 0 or a.round % tele_period:
            continue
        rows = m2d.indices[m2d.indptr[a.meas] : m2d.indptr[a.meas + 1]]
        assert set(det_round[rows].tolist()) <= {a.round, a.round + 1}, a


@pytest.mark.parametrize(
    ("tele_period", "tele_gadget", "native_basis"),
    [(*case, native) for case, native in itertools.product(TELE_CASES, ["Z", "X", "both"])],
)
@pytest.mark.parametrize("basis", ["X", "Z"])
@pytest.mark.parametrize("name", sorted(CODES))
def test_noiseless_raw_detector_values_are_zero(
    name: str, basis: str, tele_period: int | None, tele_gadget: str, native_basis: str
) -> None:
    """
    `D @ M` vanishes on every noiseless record, the random outcomes included, so the
    RAW detector baseline is zero.
    """
    records = _noiseless_context(
        CODES[name], memory_params(basis, 7, tele_period, native_basis=native_basis, tele_gadget=tele_gadget)  # type: ignore[arg-type]
    )
    m2d = build_m2d_matrix(records.circuit).astype(np.int64)
    shots = records.circuit.compile_sampler(seed=3).sample(32).astype(np.int64)
    assert not ((m2d @ shots.T) % 2).any()
