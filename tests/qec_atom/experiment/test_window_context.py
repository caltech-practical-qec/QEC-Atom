"""
Tests of `WindowContext`: the block role tables cut from a full-shot context, their
agreement with the builder's tables at any admissible round count, and the refusals
of `from_structure`.
"""

from __future__ import annotations

import dataclasses
import functools
from pathlib import Path

import numpy as np
import pytest

from qec_atom.codes import CSSCode, repetition_code, rotated_surface_code, steane
from qec_atom.experiment import (
    NO_CHECK,
    AncillaInfo,
    AtomicNoiseParams,
    BlockContext,
    DetectorInfo,
    FullShotContext,
    QubitRole,
    ReadoutInfo,
    WindowContext,
    build_full_shot_context,
    memory_unit_spec,
)
from qec_atom.unit_structure import parse_unit_structure

from ..lossy_fixtures import LOSSY_NOISE, lossy_window
from ..lp_codes import SMALL_LP_CODES, small_lp_code
from ..memory_params import memory_params
from ..round_insertions import measured_flip
from ..unit_structure.test_tiling import lead_unit_circuit, lead_unit_window

NOISE = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)
CODES_DIR = Path(__file__).resolve().parents[3] / "data" / "codes"
#: The shipped gross code and small lifted-product codes with several base-matrix
#: blocks, a 1-by-2 base, and an interleaved schedule.
LP_CODES = ("gross_144_12_12", *SMALL_LP_CODES)
#: (basis, template rounds, tele_period, tele_gadget): a standard template and a
#: teleportation template per gadget, each with enough body units for the parse.
TEMPLATES = (("Z", 6, None, "onebit"), ("X", 12, 2, "onebit"), ("X", 12, 2, "knill"))


@functools.lru_cache(maxsize=None)
def code(name: str) -> CSSCode:
    builtin = {
        "steane": steane,
        "repetition": lambda: repetition_code(3),
        "surface": lambda: rotated_surface_code(3),
    }
    if name in builtin:
        return builtin[name]()
    if name in SMALL_LP_CODES:
        return small_lp_code(name)
    return CSSCode.load(CODES_DIR / f"{name}.npz")


@functools.lru_cache(maxsize=None)
def full_shot(
    name: str,
    basis: str,
    rounds: int,
    tele_period: int | None,
    tele_gadget: str = "onebit",
) -> FullShotContext:
    params = memory_params(basis, rounds, tele_period, tele_gadget=tele_gadget)
    return build_full_shot_context(code(name), params, NOISE)


@functools.lru_cache(maxsize=None)
def window(
    name: str,
    basis: str,
    rounds: int,
    tele_period: int | None,
    tele_gadget: str = "onebit",
) -> WindowContext:
    template = full_shot(name, basis, rounds, tele_period, tele_gadget)
    unit_rounds, unit_offset = memory_unit_spec(template.params)
    return WindowContext.build(
        template, num_rounds=rounds, unit_rounds=unit_rounds, unit_offset=unit_offset
    )


def stream_tables(
    context: WindowContext, first_round: int
) -> tuple[tuple[DetectorInfo, ...], tuple[AncillaInfo, ...], tuple[ReadoutInfo, ...]]:
    """
    Shift the block roles of `context` to its stream: each block's rounds by the
    block's first detector round and its measurements by the block's first
    measurement, the prologue starting at `first_round` and measurement 0.
    """
    structure = context.structure
    tiling = structure.tiling
    units = structure.body_units_for(context.params.num_rounds)
    blocks = [(context.prologue, structure.prologue_rounds, tiling.prologue)]
    blocks += [(context.body, structure.unit_rounds, tiling.body)] * units
    blocks += [(context.epilogue, structure.epilogue_rounds, tiling.epilogue)]
    detectors: list[DetectorInfo] = []
    ancillas: list[AncillaInfo] = []
    readouts: list[ReadoutInfo] = []
    round0, meas0 = first_round, 0
    for block, width, circuit_block in blocks:
        detectors += [
            dataclasses.replace(
                d, round=d.round + round0, meas=tuple(m + meas0 for m in d.meas)
            )
            for d in block.detectors
        ]
        ancillas += [
            dataclasses.replace(a, round=a.round + round0, meas=a.meas + meas0)
            for a in block.ancillas
        ]
        readouts += [
            dataclasses.replace(
                r, round=r.round + round0, meas=tuple(m + meas0 for m in r.meas)
            )
            for r in block.readouts
        ]
        round0 += width
        meas0 += circuit_block.num_measurements
    return tuple(detectors), tuple(ancillas), tuple(readouts)


def tables(context: FullShotContext) -> tuple[tuple, tuple, tuple]:
    return context.detectors, context.ancillas, context.readouts


def first_round(context: FullShotContext) -> int:
    return min(d.round for d in context.detectors)


def builder_cases() -> list[tuple[str, str, int, int | None, str]]:
    """Every builder code at every template; the repetition code has no X checks."""
    return [
        (name, basis, rounds, tele_period, tele_gadget)
        for name in ("steane", "repetition", "surface", *LP_CODES)
        for basis, rounds, tele_period, tele_gadget in TEMPLATES
        if not (name == "repetition" and basis == "X")
    ]


CASE_NAMES = ("name", "basis", "rounds", "tele_period", "tele_gadget")


@pytest.mark.parametrize(CASE_NAMES, builder_cases())
def test_block_roles_shifted_to_the_template_stream_equal_its_tables(
    name: str, basis: str, rounds: int, tele_period: int | None, tele_gadget: str
) -> None:
    template = full_shot(name, basis, rounds, tele_period, tele_gadget)
    context = window(name, basis, rounds, tele_period, tele_gadget)

    shifted = stream_tables(context, first_round(template))

    assert shifted == tables(template)


@pytest.mark.parametrize(CASE_NAMES, builder_cases())
def test_block_roles_at_another_round_count_equal_the_builder_tables(
    name: str, basis: str, rounds: int, tele_period: int | None, tele_gadget: str
) -> None:
    template = full_shot(name, basis, rounds, tele_period, tele_gadget)
    unit_rounds, _ = memory_unit_spec(template.params)
    context = window(name, basis, rounds, tele_period, tele_gadget).with_rounds(
        rounds + 2 * unit_rounds
    )

    built = build_full_shot_context(code(name), context.params, NOISE)

    assert stream_tables(context, first_round(template)) == tables(built)


def test_the_context_copies_the_code_and_roles_and_sets_the_stream_rounds() -> None:
    template = full_shot("steane", "Z", 6, None)

    context = WindowContext.build(template, num_rounds=10, unit_rounds=1, unit_offset=1)

    assert context.code is template.code
    assert context.qubit_roles == template.qubit_roles
    assert context.params == dataclasses.replace(template.params, num_rounds=10)


def test_build_is_from_structure_on_the_parse_of_the_context_circuit() -> None:
    template = full_shot("steane", "X", 12, 2)
    structure = parse_unit_structure(template.circuit, unit_rounds=2, unit_offset=1)

    built = WindowContext.build(template, num_rounds=12, unit_rounds=2, unit_offset=1)
    direct = WindowContext.from_structure(template, structure, num_rounds=12)

    assert built.params == direct.params
    assert (built.prologue, built.body, built.epilogue) == (
        direct.prologue,
        direct.body,
        direct.epilogue,
    )


def test_block_roles_are_relative_to_the_block() -> None:
    context = window("steane", "Z", 6, None)

    rounds = {d.round for d in context.body.detectors}
    meas = [m for d in context.body.detectors for m in d.meas]

    assert rounds == {0}
    assert min(meas) < 0 <= max(meas)
    assert {a.round for a in context.body.ancillas} == {0}
    assert sorted(a.meas for a in context.body.ancillas) == list(
        range(len(context.body.ancillas))
    )


def test_the_final_readout_lies_in_the_epilogue() -> None:
    context = window("steane", "Z", 6, None)

    assert [r.role for r in context.epilogue.readouts] == ["final"]
    assert context.prologue.readouts == () and context.body.readouts == ()


@pytest.mark.parametrize(
    ("tele_gadget", "roles"),
    [("onebit", ["teleport"]), ("knill", ["partner", "teleport"])],
)
def test_the_teleportation_body_holds_the_teleportation_readouts(
    tele_gadget: str, roles: list[str]
) -> None:
    context = window("steane", "X", 12, 2, tele_gadget)

    assert sorted(r.role for r in context.body.readouts) == roles


def test_with_rounds_reuses_the_parse() -> None:
    context = window("steane", "Z", 6, None)

    longer = context.with_rounds(20)

    assert longer.structure is context.structure
    assert longer.body is context.body
    assert longer.params.num_rounds == 20


def test_with_rounds_refuses_an_inadmissible_round_count() -> None:
    context = window("steane", "X", 12, 2)

    with pytest.raises(ValueError, match="admissible round counts"):
        context.with_rounds(13)


def test_build_refuses_an_inadmissible_round_count() -> None:
    template = full_shot("steane", "X", 12, 2)

    with pytest.raises(ValueError, match="admissible round counts"):
        WindowContext.build(template, num_rounds=13, unit_rounds=2, unit_offset=1)


def test_a_noise_rebind_keeps_the_structure_and_takes_the_new_probabilities() -> None:
    context = window("steane", "Z", 6, None)
    louder = AtomicNoiseParams(
        p_reset=2e-3, p_meas=2e-3, p_dep_single=2e-3, p_dep_two=2e-3, p_dep_idle=2e-4
    )
    circuit = build_full_shot_context(code("steane"), context.params, louder).circuit
    rebound = parse_unit_structure(circuit, unit_rounds=1, unit_offset=1)
    old = context.structure

    replaced = dataclasses.replace(context, structure=rebound)

    assert replaced.structure is rebound
    assert replaced.body == context.body
    widths = ("prologue_rounds", "unit_rounds", "epilogue_rounds")
    assert [getattr(rebound, w) for w in widths] == [getattr(old, w) for w in widths]
    for new_block, old_block in (
        (rebound.prologue, old.prologue),
        (rebound.body, old.body),
        (rebound.epilogue, old.epilogue),
    ):
        assert np.array_equal(new_block.dem_columns, old_block.dem_columns)
        assert (new_block.h_diag != old_block.h_diag).nnz == 0
        assert np.all(new_block.p > old_block.p)


def test_from_structure_refuses_a_structure_of_another_round_count() -> None:
    template = full_shot("steane", "Z", 6, None)
    other = full_shot("steane", "Z", 8, None)
    structure = parse_unit_structure(other.circuit, unit_rounds=1, unit_offset=1)

    with pytest.raises(ValueError, match="parsed from another circuit"):
        WindowContext.from_structure(template, structure, num_rounds=6)


def test_from_structure_refuses_a_structure_of_another_noise_level() -> None:
    template = full_shot("steane", "Z", 6, None)
    louder = dataclasses.replace(NOISE, p_dep_two=2e-3)
    other = build_full_shot_context(steane(), template.params, louder)
    structure = parse_unit_structure(other.circuit, unit_rounds=1, unit_offset=1)

    with pytest.raises(ValueError, match="parsed from another circuit"):
        WindowContext.from_structure(template, structure, num_rounds=6)


def test_from_structure_refuses_tables_that_disagree_with_the_circuit() -> None:
    template = full_shot("steane", "Z", 6, None)
    structure = parse_unit_structure(template.circuit, unit_rounds=1, unit_offset=1)
    broken = dataclasses.replace(template, detectors=template.detectors[:-1])

    with pytest.raises(ValueError, match="detectors"):
        WindowContext.from_structure(broken, structure, num_rounds=6)


def test_from_structure_checks_a_leading_body_unit_against_its_own_m2d() -> None:
    template = full_shot("steane", "Z", 12, 2)
    lead = FullShotContext.from_circuit(
        lead_unit_circuit(12),
        template.code,
        template.params,
        qubit_roles=template.qubit_roles,
        ancillas=template.ancillas,
        readouts=template.readouts,
    )
    structure = lead_unit_window().structure

    context = WindowContext.from_structure(lead, structure, num_rounds=12)

    assert len(structure.tiling.body_lead) == 1
    assert context.body == lossy_window(12, 2).body
    # The same memory without the edit has a steady first body unit, which the
    # leading unit's m2d does not describe.
    steady = build_full_shot_context(
        steane(), memory_params("Z", 12, tele_period=2), LOSSY_NOISE
    )
    with pytest.raises(ValueError, match="depends on other measurements"):
        WindowContext.from_structure(steady, structure, num_rounds=12)


def test_from_structure_refuses_body_units_with_different_roles() -> None:
    template = full_shot("steane", "Z", 6, None)
    structure = parse_unit_structure(template.circuit, unit_rounds=1, unit_offset=1)
    middle_body_round = first_round(template) + structure.prologue_rounds + 1
    index = next(
        i for i, a in enumerate(template.ancillas) if a.round == middle_body_round
    )
    ancillas = list(template.ancillas)
    moved = ancillas[index]
    ancillas[index] = dataclasses.replace(moved, check=moved.check + 1)
    relabeled = dataclasses.replace(template, ancillas=tuple(ancillas))

    with pytest.raises(ValueError, match="body unit"):
        WindowContext.from_structure(relabeled, structure, num_rounds=6)


def test_from_structure_refuses_a_readout_split_across_blocks() -> None:
    template = full_shot("steane", "Z", 6, None)
    structure = parse_unit_structure(template.circuit, unit_rounds=1, unit_offset=1)
    first, *ancillas = template.ancillas
    final = template.readouts[-1]
    split = dataclasses.replace(
        final, qubits=(*final.qubits, 0), meas=(*final.meas, first.meas)
    )
    moved = dataclasses.replace(
        template, ancillas=tuple(ancillas), readouts=(*template.readouts[:-1], split)
    )

    with pytest.raises(ValueError, match="readout"):
        WindowContext.from_structure(moved, structure, num_rounds=6)


def test_a_bootstrapped_context_gives_a_window_context() -> None:
    template = full_shot("steane", "Z", 8, None)
    circuit = measured_flip(template.circuit)
    roles = (*template.qubit_roles, QubitRole(kind="other", index=-1, code_index=-1))
    bootstrapped = FullShotContext.from_circuit(
        circuit, template.code, template.params, qubit_roles=roles
    )

    context = WindowContext.build(
        bootstrapped, num_rounds=8, unit_rounds=1, unit_offset=1
    )

    assert sum(d.check == NO_CHECK for d in context.body.detectors) == 1
    assert stream_tables(context, 1) == tables(bootstrapped)


def test_the_block_contexts_are_frozen() -> None:
    context = window("steane", "Z", 6, None)

    with pytest.raises(dataclasses.FrozenInstanceError):
        context.body.detectors = ()  # type: ignore[misc]
    assert isinstance(context.body, BlockContext)
