"""
Marginals of `StreamDEMSampler` against stim's detector sampler on the full
circuit.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.experiment import WindowContext
from qec_atom.simulation.stream_sampler import StreamDEMSampler
from qec_atom.unit_structure import UnitStructure

from .conftest import (
    detector_sampler_marginals,
    flipped_circuit,
    flipped_window,
    marginal_gap,
    noisy_circuit,
    noisy_window,
    stream_context,
)
from .test_dem_sampler import committed_columns

MARGINAL_SHOTS = 20_000


def committed_stream(
    sampler: StreamDEMSampler, structure: UnitStructure, commit: int
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """
    Run one stream and return its committed detectors, concatenated in stream order,
    and the target observables.
    """
    items = list(sampler)
    det = np.concatenate(
        [
            committed_columns(item, layout, structure, commit)
            for item, layout in zip(items, sampler.layouts, strict=True)
        ],
        axis=1,
    )
    target = items[-1].target
    assert target is not None
    return det, np.asarray(target.obs)


@pytest.mark.parametrize(
    ("fixture", "tele_period", "commit", "buffer"),
    [("flat_structure", None, 2, 1), ("tele_structure", 2, 2, 1)],
)
def test_detector_marginals_match_the_full_circuit(
    request: pytest.FixtureRequest,
    fixture: str,
    tele_period: int | None,
    commit: int,
    buffer: int,
) -> None:
    structure: UnitStructure = request.getfixturevalue(fixture)
    rounds = 12
    circuit = noisy_circuit(rounds, tele_period)
    sampler = StreamDEMSampler(
        stream_context(structure, rounds),
        commit_units=commit,
        buffer_units=buffer,
        num_shots=MARGINAL_SHOTS,
        seed=99,
        convention="flip",
    )
    got_det, _ = committed_stream(sampler, structure, commit)
    want_det, _ = detector_sampler_marginals(circuit, MARGINAL_SHOTS, "flip", seed=1234)
    assert got_det.shape == (MARGINAL_SHOTS, circuit.num_detectors)
    assert np.all(marginal_gap(got_det, want_det) < 5)


@pytest.mark.parametrize("convention", ["raw", "flip"])
@pytest.mark.parametrize(
    ("make_window", "make_circuit", "rounds", "stream_rounds", "tele_period"),
    [
        (noisy_window, noisy_circuit, 8, 8, None),
        (noisy_window, noisy_circuit, 12, 12, 2),
        (flipped_window, flipped_circuit, 8, 8, None),
        (flipped_window, flipped_circuit, 8, 9, None),
        (flipped_window, flipped_circuit, 8, 10, None),
    ],
    ids=["standard", "tele2", "measured_flip", "measured_flip_R9", "measured_flip_R10"],
)
def test_marginals_match_stim_detector_sampler(
    make_window: Callable[[int, int | None], WindowContext],
    make_circuit: Callable[[int, int | None], stim.Circuit],
    rounds: int,
    stream_rounds: int,
    tele_period: int | None,
    convention: str,
) -> None:
    """
    A stream of `stream_rounds` rounds from a template of `rounds` rounds has the
    marginals of stim's detector sampler on the circuit built at `stream_rounds`.
    """
    context = make_window(rounds, tele_period).with_rounds(stream_rounds)
    structure = context.structure
    truth = make_circuit(stream_rounds, tele_period)
    commit = 2
    sampler = StreamDEMSampler(
        context,
        commit_units=commit,
        buffer_units=1,
        num_shots=MARGINAL_SHOTS,
        seed=83,
        convention=convention,
    )
    got_det, got_obs = committed_stream(sampler, structure, commit)
    want_det, want_obs = detector_sampler_marginals(
        truth, MARGINAL_SHOTS, convention, seed=84
    )
    assert np.all(marginal_gap(got_det, want_det) < 5)
    assert np.all(marginal_gap(got_obs, want_obs) < 5)
