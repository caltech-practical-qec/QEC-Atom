"""
`StreamDEMSampler` against the dense reference implementation: bit-exact
replay of the sampled mechanism indicators, and the marginals of long streams.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.codes import steane
from qec_atom.data.data_classes import RecordConvention
from qec_atom.experiment import (
    WindowContext,
    build_full_shot_context,
    build_memory_circuit,
)
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from qec_atom.simulation.stream_sampler import StreamDEMSampler
from qec_atom.unit_structure import UnitStructure

from .conftest import NOISE, parsed, stream_context
from .dense_replay import DenseReplay, synthetic_structure
from .test_dem_sampler import committed_columns, record_samples, split_samples
from ...memory_params import memory_params, period_unit_spec

REPLAY_SHOTS = 200

#: (structure name, rounds, commit_units, buffer_units). "flat" at 3 rounds has no
#: body unit, so the prologue reaches the epilogue; "wide" has imprint_span 2, so at
#: chunk_units 1 the prologue reaches past the first chunk, and at 4 rounds (one
#: body unit) into the epilogue.
REPLAY_CASES = [
    ("flat", 12, 2, 1),
    ("flat", 12, 1, 0),
    ("flat", 11, 3, 0),
    ("flat", 3, 1, 1),
    ("tele2", 20, 2, 1),
    ("tele2", 6, 2, 1),
    ("tele1", 12, 2, 1),
    ("wide", 10, 2, 1),
    ("wide", 4, 2, 1),
]


def replay_structure(name: str) -> UnitStructure:
    if name == "flat":
        return parsed(8, None)
    if name == "tele2":
        return parsed(12, 2)
    if name == "tele1":
        return parsed(12, 1)
    return synthetic_structure(span=2, seed=4)


@pytest.mark.parametrize("convention", ["raw", "flip"])
@pytest.mark.parametrize("chunk", [1, 3, 32])
@pytest.mark.parametrize(("name", "rounds", "commit", "buffer"), REPLAY_CASES)
def test_every_window_replays_bit_identically_through_the_dense_assembly(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    rounds: int,
    commit: int,
    buffer: int,
    chunk: int,
    convention: str,
) -> None:
    structure = replay_structure(name)
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=REPLAY_SHOTS,
        seed=17,
        convention=convention,
        chunk_units=chunk,
    )
    recorded = record_samples(sampler, monkeypatch)
    items = list(iter(sampler))
    prologue, body, epilogue = split_samples(recorded, structure)
    assert body.shape[1] == sampler.num_body_units
    assert body.any() or sampler.num_body_units == 0

    windows, obs = DenseReplay(
        structure, rounds, commit, buffer, convention, prologue, body, epilogue
    ).stream()

    assert len(items) == len(windows)
    for item, expected in zip(items, windows, strict=True):
        assert np.array_equal(item.inputs.det_values, expected)
    target = items[-1].target
    assert target is not None
    assert np.array_equal(target.obs, obs)


MARGINAL_SHOTS = 200_000
MARGINAL_NOISE_SCALE = 10.0
MAX_Z = 6.0


def _z_scores(
    left: npt.NDArray[np.float64], right: npt.NDArray[np.float64], shots: int
) -> npt.NDArray[np.float64]:
    """Return two-sample z-scores of Bernoulli rates estimated on `shots` shots each."""
    error = np.sqrt((left * (1 - left) + right * (1 - right)) / shots) + 1e-12
    return np.asarray(np.abs(left - right) / error)


def _stream_rates(
    context: WindowContext, commit: int, chunk: int
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    structure = context.structure
    sampler = StreamDEMSampler(
        context,
        commit_units=commit,
        buffer_units=1,
        num_shots=MARGINAL_SHOTS,
        seed=2,
        convention=RecordConvention.FLIP,
        chunk_units=chunk,
    )
    items = list(iter(sampler))
    committed = np.concatenate(
        [
            committed_columns(item, layout, structure, commit)
            for item, layout in zip(items, sampler.layouts, strict=True)
        ],
        axis=1,
    )
    target = items[-1].target
    assert target is not None
    return committed, np.asarray(target.obs)


@pytest.mark.slow
@pytest.mark.parametrize("chunk", [1, 3, 32])
@pytest.mark.parametrize(("tele_period", "template_rounds"), [(None, 8), (1, 12), (2, 24)])
def test_long_stream_marginals_match_the_full_circuit(
    tele_period: int | None, template_rounds: int, chunk: int
) -> None:
    """Detector rates, neighbouring-pair rates and observable rates at p = 1e-2."""
    noise = AtomicNoiseParams(
        p_reset=NOISE.p_reset * MARGINAL_NOISE_SCALE,
        p_meas=NOISE.p_meas * MARGINAL_NOISE_SCALE,
        p_dep_single=NOISE.p_dep_single * MARGINAL_NOISE_SCALE,
        p_dep_two=NOISE.p_dep_two * MARGINAL_NOISE_SCALE,
        p_dep_idle=NOISE.p_dep_idle * MARGINAL_NOISE_SCALE,
    )

    def noisy(rounds: int) -> stim.Circuit:
        return inject_noise_atomic(
            build_memory_circuit(steane(), memory_params("Z", rounds, tele_period=tele_period)),
            noise,
        )

    unit_rounds, unit_offset = period_unit_spec(tele_period)
    params = memory_params("Z", template_rounds, tele_period=tele_period)
    template = WindowContext.build(
        build_full_shot_context(steane(), params, noise),
        num_rounds=template_rounds,
        unit_rounds=unit_rounds,
        unit_offset=unit_offset,
    )
    structure = template.structure
    rounds = (
        structure.prologue_rounds
        + structure.epilogue_rounds
        - 1
        + 7 * structure.unit_rounds
    )
    commit = max(1, structure.imprint_span)
    stream, stream_obs = _stream_rates(template.with_rounds(rounds), commit, chunk)

    circuit = noisy(rounds)
    coordinates = circuit.get_detector_coordinates()
    order = sorted(
        range(circuit.num_detectors),
        key=lambda d: (int(round(float(coordinates[d][2]))), d),
    )
    det, obs = circuit.compile_detector_sampler(seed=1234).sample(
        MARGINAL_SHOTS, separate_observables=True
    )
    full = np.asarray(det, dtype=bool)[:, order]
    assert stream.shape == full.shape

    worst_det = _z_scores(stream.mean(0), full.mean(0), MARGINAL_SHOTS).max()
    worst_pair = _z_scores(
        (stream[:, :-1] & stream[:, 1:]).mean(0),
        (full[:, :-1] & full[:, 1:]).mean(0),
        MARGINAL_SHOTS,
    ).max()
    worst_obs = _z_scores(
        stream_obs.mean(0), np.asarray(obs, dtype=bool).mean(0), MARGINAL_SHOTS
    ).max()
    assert worst_det < MAX_Z
    assert worst_pair < MAX_Z
    assert worst_obs < MAX_Z
