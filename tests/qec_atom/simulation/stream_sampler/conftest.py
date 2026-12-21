"""
Shared fixtures: lossless Steane window contexts and structures (standard and
teleportation memory), the `measured_flip` circuit with nonzero baselines, and the
marginal comparison against stim's detector sampler.
"""

from __future__ import annotations

import dataclasses
import functools

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.codes import steane
from qec_atom.data.data_classes import RecordConvention
from qec_atom.experiment import (
    NO_CODE,
    FullShotContext,
    QubitRole,
    WindowContext,
    build_full_shot_context,
)
from qec_atom.experiment.noise_model import AtomicNoiseParams
from qec_atom.circuit_maps import baseline_parities, detector_rounds
from qec_atom.unit_structure import UnitStructure

from ...round_insertions import measured_flip
from ...memory_params import memory_params, period_unit_spec

#: Lossless noise: every loss probability keeps its default of zero.
NOISE = AtomicNoiseParams(
    p_reset=1e-3, p_meas=1e-3, p_dep_single=1e-3, p_dep_two=1e-3, p_dep_idle=1e-4
)


@functools.lru_cache(maxsize=None)
def noisy_full_shot(rounds: int, tele_period: int | None) -> FullShotContext:
    """Return the full-shot context of a Steane Z memory with `NOISE` injected."""
    params = memory_params("Z", rounds, tele_period=tele_period)
    return build_full_shot_context(steane(), params, NOISE)


def noisy_circuit(rounds: int, tele_period: int | None) -> stim.Circuit:
    """Return a Steane Z memory with `NOISE` injected."""
    return noisy_full_shot(rounds, tele_period).circuit


@functools.lru_cache(maxsize=None)
def flipped_circuit(rounds: int, tele_period: int | None) -> stim.Circuit:
    """
    Return `noisy_circuit(rounds, tele_period)` with a `measured_flip` after every
    batch of `DETECTOR`s, the final readout's included.

    Its reference record and baselines are nonzero; every builder circuit has
    all-zero baselines.
    """
    return measured_flip(noisy_circuit(rounds, tele_period))


def stream_order(circuit: stim.Circuit) -> npt.NDArray[np.int64]:
    """Detector indices of `circuit` in `(round, id)` order, the order of a stream."""
    rounds = detector_rounds(circuit)
    return np.lexsort((np.arange(circuit.num_detectors), rounds))


def detector_sampler_marginals(
    circuit: stim.Circuit, num_shots: int, convention: str, seed: int
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """
    Sample `circuit` with stim's detector sampler and convert to `convention`.

    Returns:
        `(det, obs)`: bool `[num_shots, num_detectors]` in stream order and bool
        `[num_shots, num_observables]`. Under FLIP they are stim's detection events and
        logical flips; under RAW, those XOR `baseline_parities(circuit)`.

    """
    det, obs = circuit.compile_detector_sampler(seed=seed).sample(
        num_shots, separate_observables=True
    )
    if RecordConvention(convention) is RecordConvention.RAW:
        det_baseline, obs_baseline = baseline_parities(circuit)
        det = det ^ det_baseline
        obs = obs ^ obs_baseline
    return det[:, stream_order(circuit)], obs


def marginal_gap(
    left: npt.NDArray[np.bool_], right: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """Per-column z-score of the difference of the marginals of two shot arrays."""
    p, q = left.mean(axis=0), right.mean(axis=0)
    error = np.sqrt(
        (p * (1 - p)) / left.shape[0] + (q * (1 - q)) / right.shape[0] + 1e-12
    )
    return np.abs(p - q) / error


def window_of(full_shot: FullShotContext, tele_period: int | None) -> WindowContext:
    """Return the window context of a template at its own round count."""
    unit_rounds, unit_offset = period_unit_spec(tele_period)
    return WindowContext.build(
        full_shot,
        num_rounds=full_shot.params.num_rounds,
        unit_rounds=unit_rounds,
        unit_offset=unit_offset,
    )


@functools.lru_cache(maxsize=None)
def noisy_window(rounds: int, tele_period: int | None) -> WindowContext:
    """Return the window context of `noisy_circuit(rounds, tele_period)`."""
    return window_of(noisy_full_shot(rounds, tele_period), tele_period)


@functools.lru_cache(maxsize=None)
def flipped_window(rounds: int, tele_period: int | None) -> WindowContext:
    """
    Return the window context of `flipped_circuit(rounds, tele_period)`, bootstrapped
    with `FullShotContext.from_circuit` and its spare qubit as an `"other"` qubit.
    """
    template = noisy_full_shot(rounds, tele_period)
    spare = QubitRole(kind="other", index=-1, code_index=NO_CODE)
    roles = (*template.qubit_roles, spare)
    full_shot = FullShotContext.from_circuit(
        flipped_circuit(rounds, tele_period),
        template.code,
        template.params,
        qubit_roles=roles,
    )
    return window_of(full_shot, tele_period)


def parsed(rounds: int, tele_period: int | None) -> UnitStructure:
    """Return the `UnitStructure` of `noisy_circuit(rounds, tele_period)`."""
    return noisy_window(rounds, tele_period).structure


def stream_context(structure: UnitStructure, rounds: int) -> WindowContext:
    """
    Return a window context at `rounds` rounds that holds `structure` in place of its
    own.

    `structure` is `flat_structure`, `tele_structure` or a modified copy of one;
    `StreamDEMSampler` reads only the structure and the round count.
    """
    base = noisy_window(8, None) if structure.unit_rounds == 1 else noisy_window(12, 2)
    params = dataclasses.replace(base.params, num_rounds=rounds)
    return dataclasses.replace(base, structure=structure, params=params)


@pytest.fixture(scope="module")
def flat_structure() -> UnitStructure:
    """Standard memory of 8 rounds."""
    return parsed(8, None)


@pytest.fixture(scope="module")
def tele_structure() -> UnitStructure:
    """Teleportation memory of 12 rounds with `tele_period=2`."""
    return parsed(12, 2)
