"""
Slow check that a gross-code tableau stream matches `TableauSampler` in marginals.
"""

from __future__ import annotations

import functools
import pathlib

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.codes import CSSCode
from qec_atom.data.window_data import WindowKind
from qec_atom.experiment import (
    WindowContext,
    build_full_shot_context,
    build_memory_circuit,
)
from qec_atom.experiment.noise_model import inject_noise_atomic
from qec_atom.simulation.full_shot_sampler import TableauSampler
from qec_atom.simulation.stream_sampler import StreamTableauSampler

from ...lossy_fixtures import LOSSY_NOISE, unit_spec
from ...memory_params import memory_params

pytestmark = pytest.mark.slow

CODE_PATH = (
    pathlib.Path(__file__).resolve().parents[4] / "data" / "codes" / "gross_144_12_12.npz"
)
REFERENCE_ROUNDS = 12
STREAM_ROUNDS = 16
TELE_PERIOD = 2
MARGINAL_SHOTS = 2000
MAX_Z = 5.0


@functools.lru_cache(maxsize=None)
def gross_circuit(rounds: int) -> stim.Circuit:
    """
    The lossy gross-code Z memory at `rounds` rounds and period `TELE_PERIOD`.
    """
    code = CSSCode.load(CODE_PATH)
    clean = build_memory_circuit(code, memory_params("Z", rounds, tele_period=TELE_PERIOD))
    return inject_noise_atomic(clean, LOSSY_NOISE)


def marginal_gap(
    left: npt.NDArray[np.bool_], right: npt.NDArray[np.bool_]
) -> npt.NDArray[np.float64]:
    """
    Per-column z-score of the difference of two marginals of `MARGINAL_SHOTS` shots.
    """
    p, q = left.mean(axis=0), right.mean(axis=0)
    error = np.sqrt((p * (1 - p) + q * (1 - q)) / MARGINAL_SHOTS + 1e-12)
    return np.abs(p - q) / error


def test_the_gross_stream_matches_the_tableau_sampler() -> None:
    code = CSSCode.load(CODE_PATH)
    params = memory_params("Z", REFERENCE_ROUNDS, tele_period=TELE_PERIOD)
    template = WindowContext.build(
        build_full_shot_context(code, params, LOSSY_NOISE),
        num_rounds=REFERENCE_ROUNDS,
        **unit_spec(TELE_PERIOD),
    )
    sampler = StreamTableauSampler(
        template.with_rounds(STREAM_ROUNDS),
        commit_units=2,
        buffer_units=1,
        num_shots=MARGINAL_SHOTS,
        seed=11,
    )
    # The body unit of a teleportation memory swaps the state back into the live code.
    assert sum(inst.name == "SWAP" for inst in sampler.tiling.body.circuit) == 1
    items = list(sampler)
    truth = gross_circuit(STREAM_ROUNDS)
    whole = TableauSampler(truth, seed=12).sample_batch(MARGINAL_SHOTS)
    # The stream orders each block's detectors by (round, id).
    coords = truth.get_detector_coordinates()
    order = np.array(
        sorted(range(truth.num_detectors), key=lambda d: (int(coords[d][2]), d))
    )

    # Keep each item's committed columns; concatenated they cover the whole circuit.
    tiling = sampler.tiling
    fired, dirty, lost = [], [], []
    for item, layout in zip(items, sampler.layouts, strict=True):
        inputs = item.inputs
        if layout.kind is WindowKind.PROLOGUE:
            det_w, rec_w = tiling.prologue.num_detectors, tiling.prologue.num_measurements
        elif layout.kind is WindowKind.BODY:
            det_w = sampler.commit_units * tiling.body.num_detectors
            rec_w = sampler.commit_units * tiling.body.num_measurements
        else:
            det_w, rec_w = inputs.det_values.shape[1], np.asarray(inputs.meas_lost).shape[1]
        fired.append(np.asarray(inputs.det_values)[:, :det_w])
        dirty.append(np.asarray(inputs.det_dirty)[:, :det_w])
        lost.append(np.asarray(inputs.meas_lost)[:, :rec_w])
    target = items[-1].target
    assert target is not None
    assert whole.det_dirty is not None
    assert whole.meas_lost is not None
    for got, want in (
        (np.concatenate(fired, axis=1), whole.det_values[:, order]),
        (np.concatenate(dirty, axis=1), whole.det_dirty[:, order]),
        (np.concatenate(lost, axis=1), whole.meas_lost),
        (np.asarray(target.obs), whole.obs),
    ):
        assert got.shape == want.shape
        assert np.all(marginal_gap(got, want) < MAX_Z)
