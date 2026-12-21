"""
Tests of `build_window_context`: the window context of a stream at any round count,
parsed from a template the builder picks in the stream's residue class.
"""

from __future__ import annotations

import functools

import pytest

from qec_atom.codes import steane
from qec_atom.experiment import (
    WindowContext,
    build_full_shot_context,
    build_window_context,
    memory_unit_spec,
)
from qec_atom.simulation.stream_sampler import StreamDEMSampler, StreamTableauSampler
from qec_atom.unit_structure import (
    TemplateTooShortError,
    compose_unit_structure,
    parse_unit_structure,
)

from ..lossy_fixtures import LOSSY_NOISE
from ..memory_params import memory_params
from ..unit_structure.test_parse import NOISE, column_keys, direct_dem_matrices

#: `(tele_period, stream rounds)`, one stream per residue of the round count.
RESIDUE_CASES = [
    (period, 6 * period + residue)
    for period in (2, 3, 4)
    for residue in range(period)
]


@functools.lru_cache(maxsize=None)
def lossless_context(tele_period: int | None, rounds: int, gadget: str) -> WindowContext:
    params = memory_params("Z", rounds, tele_period, tele_gadget=gadget)
    return build_window_context(steane(), params, NOISE)


@pytest.mark.parametrize("gadget", ["onebit", "knill"])
@pytest.mark.parametrize(("tele_period", "rounds"), RESIDUE_CASES)
def test_the_epilogue_takes_the_rounds_past_the_last_whole_unit(
    gadget: str, tele_period: int, rounds: int
) -> None:
    structure = lossless_context(tele_period, rounds, gadget).structure
    residue = rounds % tele_period
    assert structure.prologue_rounds == tele_period
    assert structure.epilogue_rounds == tele_period + 1 + residue
    assert structure.body_units_for(rounds) == rounds // tele_period - 2


@pytest.mark.parametrize(("tele_period", "rounds"), RESIDUE_CASES)
def test_the_structure_composes_to_the_dem_of_the_stream_circuit(
    tele_period: int, rounds: int
) -> None:
    # Arrange
    context = lossless_context(tele_period, rounds, "onebit")
    # Act
    composed = compose_unit_structure(context.structure, rounds)
    # Assert
    assert context.params.num_rounds == rounds
    assert column_keys(*composed) == column_keys(
        *direct_dem_matrices(rounds, tele_period)
    )


def test_a_round_count_outside_the_templates_residue_class_is_built() -> None:
    # Arrange: a 16-round template covers the round counts 8 + 4k only.
    template = lossless_context(4, 16, "onebit")
    with pytest.raises(ValueError, match="admissible"):
        template.with_rounds(17)
    # Act
    context = lossless_context(4, 17, "onebit")
    # Assert
    assert context.structure.body_units_for(17) == 2


def test_a_standard_memory_streams_at_every_round_count() -> None:
    for rounds in (5, 6, 1000):
        context = lossless_context(None, rounds, "onebit")
        assert context.params.num_rounds == rounds
        assert context.structure.body_units_for(rounds) == rounds - 3


def test_a_long_stream_parses_a_short_template() -> None:
    context = lossless_context(4, 1001, "onebit")
    assert context.structure.epilogue_rounds == 6
    assert context.structure.body_units_for(1001) == 248
    assert context.structure.tiling.template_body_units == 2


@pytest.mark.parametrize("rounds", [12, 13])
def test_a_lossy_onebit_stream_gets_the_wider_prologue(rounds: int) -> None:
    # Arrange
    params = memory_params("Z", rounds, 2)
    # Act
    context = build_window_context(steane(), params, LOSSY_NOISE)
    # Assert
    structure = context.structure
    assert structure.prologue_rounds == 4
    assert structure.epilogue_rounds == 3 + rounds % 2
    assert structure.body_units_for(rounds) == rounds // 2 - 3
    sampler = StreamTableauSampler(
        context, commit_units=2, buffer_units=1, num_shots=2, seed=1
    )
    assert len(list(sampler)) == len(sampler.layouts)


def test_a_lossless_stream_samples_from_the_built_context() -> None:
    context = lossless_context(3, 20, "onebit")
    sampler = StreamDEMSampler(
        context, commit_units=2, buffer_units=1, num_shots=4, seed=1
    )
    items = list(sampler)
    assert len(items) == len(sampler.layouts)
    assert items[-1].target is not None


def test_a_stream_shorter_than_its_blocks_is_refused() -> None:
    # A one-bit memory at tele_period 4 needs 4 prologue and 5 epilogue rounds.
    with pytest.raises(ValueError, match="admissible"):
        lossless_context(4, 4, "onebit")


def test_the_parse_names_a_template_that_is_too_short() -> None:
    params = memory_params("Z", 8, 2)
    template = build_full_shot_context(steane(), params, LOSSY_NOISE)
    unit_rounds, unit_offset = memory_unit_spec(params)
    with pytest.raises(TemplateTooShortError, match="more rounds"):
        parse_unit_structure(
            template.circuit, unit_rounds=unit_rounds, unit_offset=unit_offset
        )


def test_gives_up_when_every_template_is_too_short(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A lossy one-bit memory needs the second template; allow only the first.
    monkeypatch.setattr("qec_atom.experiment.window_context._TEMPLATE_ATTEMPTS", 1)
    with pytest.raises(ValueError, match="no template") as raised:
        build_window_context(steane(), memory_params("Z", 12, 2), LOSSY_NOISE)
    assert isinstance(raised.value.__cause__, TemplateTooShortError)
