"""
Tests of the fixed-point check of `parse_unit_structure` and of the observable
baseline shares it makes exact.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np
import pytest
import stim

from qec_atom.circuit_maps import baseline_parities
from qec_atom.codes import CSSCode, steane
from qec_atom.experiment import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from qec_atom.unit_structure import parse_unit_structure

from ..lp_codes import SMALL_LP_CODES, small_lp_code
from ..round_insertions import logical_flip, measured_flip, period_six
from ..memory_params import memory_params, period_unit_spec

NOISE = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)
CODES_DIR = Path(__file__).resolve().parents[3] / "data" / "codes"
#: The codes the fixed-point check covers beside Steane: the shipped code files and
#: small lifted-product codes.
BUILDER_CODES = (
    "gross_144_12_12",
    "two_gross_288_12_18",
    *SMALL_LP_CODES,
)


@functools.lru_cache(maxsize=None)
def code(name: str) -> CSSCode:
    if name == "steane":
        return steane()
    if name in SMALL_LP_CODES:
        return small_lp_code(name)
    return CSSCode.load(CODES_DIR / f"{name}.npz")


@functools.lru_cache(maxsize=None)
def noisy(name: str, basis: str, rounds: int, tele_period: int | None) -> stim.Circuit:
    circuit = build_memory_circuit(code(name), memory_params(basis, rounds, tele_period=tele_period))
    return inject_noise_atomic(circuit, NOISE)


def parse(circuit: stim.Circuit, tele_period: int | None):  # noqa: ANN201
    unit_rounds, unit_offset = period_unit_spec(tele_period)
    return parse_unit_structure(circuit, unit_rounds=unit_rounds, unit_offset=unit_offset)


@pytest.mark.parametrize("name", ("steane", *BUILDER_CODES))
@pytest.mark.parametrize(("basis", "rounds", "tele_period"), [("Z", 6, None), ("X", 12, 2)])
def test_every_builder_code_passes_the_check(
    name: str, basis: str, rounds: int, tele_period: int | None
) -> None:
    structure = parse(noisy(name, basis, rounds, tele_period), tele_period)
    assert structure.body_baseline_periodic
    assert structure.tiling.body_reference_periodic


def test_a_logical_flip_in_every_body_unit_is_refused() -> None:
    support = np.flatnonzero(steane().lx[0]).tolist()
    circuit = logical_flip(noisy("steane", "Z", 8, None), support)
    with pytest.raises(ValueError, match="body changes the noiseless state"):
        parse(circuit, None)


def test_a_permutation_that_repeats_only_after_six_units_is_refused() -> None:
    circuit = period_six(noisy("steane", "Z", 8, None))
    with pytest.raises(ValueError, match="body changes the noiseless state"):
        parse(circuit, None)


def test_a_measurement_the_check_cannot_force_is_refused() -> None:
    def pair_measured(out: stim.Circuit, round_: float) -> None:
        out.append("MPP", [stim.target_z(7), stim.target_combiner(), stim.target_z(8)])

    from ..round_insertions import insert_per_round

    circuit = insert_per_round(noisy("steane", "Z", 8, None), pair_measured)
    with pytest.raises(ValueError, match="MPP"):
        parse(circuit, None)


@pytest.mark.parametrize("rounds", [7, 8, 9])
def test_a_measured_flip_streams_the_exact_observable_baseline(rounds: int) -> None:
    structure = parse(measured_flip(noisy("steane", "Z", 8, None)), None)
    want = baseline_parities(measured_flip(noisy("steane", "Z", rounds, None)))[1]
    got = structure.obs_baseline_for(structure.body_units_for(rounds))
    assert got.dtype == np.bool_
    assert np.array_equal(got, want)


def test_the_shares_compose_to_the_template_baseline() -> None:
    circuit = measured_flip(noisy("steane", "Z", 8, None))
    structure = parse(circuit, None)
    k = structure.tiling.template_body_units
    assert np.array_equal(structure.obs_baseline_for(k), baseline_parities(circuit)[1])
    assert structure.body.obs_baseline.tolist() == [True]
