"""
`StreamTableauSampler` against `TableauSampler` on the same draw: the prologue block
of a seeded stream is bit-identical with the full shot, at the same seed, of the
template circuit cut after the prologue.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim

from qec_atom.circuit_maps import build_obs_supp_matrix
from qec_atom.simulation.full_shot_sampler import TableauSampler
from qec_atom.simulation.stream_sampler import StreamTableauSampler
from qec_atom.unit_structure import CircuitTiling
from qec_atom.unit_structure._parse.tiling import ANNOTATIONS

from ...lossy_fixtures import lossy_flipped_circuit, lossy_flipped_window
from .test_tableau_sampler import row_order

SHOTS = 32
SEED = 41


def prologue_circuit(template: stim.Circuit, tiling: CircuitTiling) -> stim.Circuit:
    """
    Return the template circuit cut after its prologue block: the block's
    instructions with the detectors on them, and every observable restricted to the
    block's measurements, which is the share of it the stream accumulates there.
    """
    flat = template.flattened()
    gates = stim.Circuit()
    cut = stim.Circuit()
    for instruction in flat:
        if instruction.name not in ANNOTATIONS:
            if gates == tiling.prologue.circuit:
                break
            gates.append(instruction)
        if instruction.name != "OBSERVABLE_INCLUDE":
            cut.append(instruction)
    assert gates == tiling.prologue.circuit
    assert cut.num_measurements == tiling.prologue.num_measurements
    assert cut.num_detectors == tiling.prologue.num_detectors
    obs_supp = build_obs_supp_matrix(flat).tocsr()
    for observable in range(obs_supp.shape[0]):
        support = obs_supp.indices[
            obs_supp.indptr[observable] : obs_supp.indptr[observable + 1]
        ]
        own = sorted(int(m) for m in support if m < cut.num_measurements)
        if own:
            targets = [stim.target_rec(m - cut.num_measurements) for m in own]
            cut.append("OBSERVABLE_INCLUDE", targets, observable)
    return cut


@pytest.mark.parametrize(("rounds", "tele_period"), [(12, 2), (6, 1)])
@pytest.mark.parametrize("convention", ["raw", "flip"])
@pytest.mark.parametrize("zero_meas_lost", [True, False])
@pytest.mark.parametrize("loss_cancel_pauli", [False, True])
def test_the_prologue_of_a_seeded_stream_is_the_full_shot_of_its_circuit(
    rounds: int,
    tele_period: int,
    convention: str,
    zero_meas_lost: bool,
    loss_cancel_pauli: bool,
) -> None:
    """
    The spare qubit of the flipped circuit is measured with reference value 1 and
    lost in some shots, where the order of the FLIP XOR and the zeroing of a lost
    measurement shows in the detector and observable values.
    """
    options = {
        "seed": SEED,
        "convention": convention,
        "zero_meas_lost": zero_meas_lost,
        "loss_cancel_pauli": loss_cancel_pauli,
    }
    stream = StreamTableauSampler(
        lossy_flipped_window(rounds, tele_period),
        commit_units=2,
        buffer_units=1,
        num_shots=SHOTS,
        **options,  # type: ignore[arg-type]
    )
    block = next(stream._blocks())
    circuit = prologue_circuit(
        lossy_flipped_circuit(rounds, tele_period), stream.tiling
    )
    whole = TableauSampler(circuit, **options).sample_batch(SHOTS)

    assert whole.meas_lost is not None and whole.det_dirty is not None
    reference = np.asarray(circuit.reference_sample(), dtype=bool)
    assert (whole.meas_lost & reference).any()
    order = row_order(circuit)
    assert np.array_equal(block.meas_lost, whole.meas_lost)
    assert np.array_equal(block.det_dirty, whole.det_dirty[:, order])
    assert np.array_equal(block.det_values, whole.det_values[:, order])
    assert circuit.num_observables == stream.tiling.num_observables
    assert np.array_equal(block.cumulative_obs, whole.obs)
