"""Tests for `SegmentWriter` against one loss-writer pass over the full circuit."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import stim

from qec_atom.simulation.full_shot_sampler import TableauSampler
from qec_atom.simulation.loss_writer import SegmentWriter

from ...lossy_fixtures import lossy_circuit

SHOTS = 16

#: sha256 of 16 shots of `TableauSampler._write` on `lossy_circuit(12, 2, "onebit")` at
#: seed 2026.
GOLDEN_WRITES = {
    False: "bbb507a8203b704dd65773d7d6a5087797eabdc0592f1af877be0f6bc36615c1",
    True: "afa0f7e61ef1d6108cb1619bc2a7bd2ab945a2bef2f02a108258b6363cef97e5",
}


@pytest.fixture(scope="module")
def circuit() -> stim.Circuit:
    return lossy_circuit(12, 2, "onebit").flattened()


@pytest.mark.parametrize("loss_cancel_pauli", [False, True])
def test_a_fixed_seed_writes_the_pinned_shots(
    circuit: stim.Circuit, loss_cancel_pauli: bool
) -> None:
    sampler = TableauSampler(circuit, seed=2026, loss_cancel_pauli=loss_cancel_pauli)
    digest = hashlib.sha256()
    for _ in range(SHOTS):
        text, meas_lost, seed = sampler._write()
        digest.update(text.encode())
        digest.update(meas_lost.tobytes())
        digest.update(str(seed).encode())
    assert digest.hexdigest() == GOLDEN_WRITES[loss_cancel_pauli]


def cut_points(circuit: stim.Circuit, pieces: int) -> list[int]:
    """Return `pieces + 1` instruction indices that split `circuit` evenly."""
    return [round(k * len(circuit) / pieces) for k in range(pieces + 1)]


@pytest.mark.parametrize("loss_cancel_pauli", [False, True])
def test_a_single_segment_matches_the_tableau_sampler_writer(
    circuit: stim.Circuit, loss_cancel_pauli: bool
) -> None:
    sampler = TableauSampler(circuit, seed=2026, loss_cancel_pauli=loss_cancel_pauli)
    writer = SegmentWriter(
        [circuit], circuit.num_qubits, seed=2026, loss_cancel_pauli=loss_cancel_pauli
    )
    fresh = np.zeros(circuit.num_qubits, dtype=np.uint8)
    lost_any = False
    for _ in range(SHOTS):
        text, meas_lost, seed = sampler._write()
        got_text, got_lost, _ = writer.write(0, fresh)
        assert got_text == text
        assert np.array_equal(got_lost, meas_lost)
        assert writer.next_seed() == seed
        lost_any = lost_any or bool(meas_lost.any())
    assert lost_any


@pytest.mark.parametrize("pieces", [2, 7])
def test_threading_the_state_through_segments_reproduces_one_pass(
    circuit: stim.Circuit, pieces: int
) -> None:
    bounds = cut_points(circuit, pieces)
    segments = [circuit[lo:hi] for lo, hi in zip(bounds[:-1], bounds[1:], strict=True)]
    whole = SegmentWriter([circuit], circuit.num_qubits, seed=7)
    parts = SegmentWriter(segments, circuit.num_qubits, seed=7)
    fresh = np.zeros(circuit.num_qubits, dtype=np.uint8)
    for _ in range(SHOTS):
        text, meas_lost, final = whole.write(0, fresh)
        state = fresh
        texts, losses = [], []
        for index in range(parts.num_segments):
            piece, piece_lost, state = parts.write(index, state)
            texts.append(piece)
            losses.append(piece_lost)
        assert "".join(texts) == text
        assert np.array_equal(np.concatenate(losses), meas_lost)
        assert np.array_equal(state, final)


def test_an_atom_that_arrives_lost_stays_lost_until_its_reset() -> None:
    segment = stim.Circuit("M 0 1\nR 0\nM 0 1")
    writer = SegmentWriter([segment], 2, seed=1)
    text, meas_lost, state = writer.write(0, np.array([1, 0], dtype=np.uint8))
    assert meas_lost.tolist() == [1, 0, 0, 0]
    assert state.tolist() == [0, 0]
    assert text.startswith("RX 0\nM 0 1\n")


def test_a_lost_atom_leaves_the_segment_lost() -> None:
    writer = SegmentWriter([stim.Circuit("I_ERROR(1) 1\nH 0 1\nM 0")], 2, seed=1)
    text, meas_lost, state = writer.write(0, np.zeros(2, dtype=np.uint8))
    assert state.tolist() == [0, 1]
    assert meas_lost.tolist() == [0]
    assert "H 0\n" in text


def test_a_swap_carries_the_loss_of_the_atom_it_moves() -> None:
    writer = SegmentWriter([stim.Circuit("I_ERROR(1) 1\nSWAP 0 1\nM 0 1")], 2, seed=1)
    text, meas_lost, state = writer.write(0, np.zeros(2, dtype=np.uint8))
    assert meas_lost.tolist() == [1, 0]
    assert state.tolist() == [1, 0]
    assert "SWAP 0 1\n" in text


def test_a_swap_moves_the_surviving_state() -> None:
    circuit = stim.Circuit("I_ERROR(1) 1\nX 0\nSWAP 0 1\nM 1")
    writer = SegmentWriter([circuit], 2, seed=1)
    text, meas_lost, _ = writer.write(0, np.zeros(2, dtype=np.uint8))
    simulator = stim.TableauSimulator(seed=1)
    simulator.do(stim.Circuit(text))
    assert meas_lost.tolist() == [0]
    assert simulator.current_measurement_record() == [True]


@pytest.mark.parametrize(("cancel", "kept"), [(False, True), (True, False)])
def test_loss_cancel_pauli_decides_a_half_lost_pair(cancel: bool, kept: bool) -> None:
    writer = SegmentWriter(
        [stim.Circuit("DEPOLARIZE2(0.1) 0 1")], 2, seed=1, loss_cancel_pauli=cancel
    )
    text, _, _ = writer.write(0, np.array([1, 0], dtype=np.uint8))
    assert ("DEPOLARIZE2" in text) is kept


def test_the_incoming_state_is_not_modified() -> None:
    writer = SegmentWriter([stim.Circuit("I_ERROR(1) 0 1\nR 1")], 2, seed=1)
    atom_lost = np.zeros(2, dtype=np.uint8)
    _, _, state = writer.write(0, atom_lost)
    assert atom_lost.tolist() == [0, 0]
    assert state.tolist() == [1, 0]


def test_reports_its_segments() -> None:
    writer = SegmentWriter([stim.Circuit("M 0"), stim.Circuit("MR 0 1")], 3, seed=1)
    assert writer.num_segments == 2
    assert writer.num_qubits == 3
    assert writer.num_measurements(0) == 1
    assert writer.num_measurements(1) == 2


@pytest.mark.parametrize("probability", [1e-18, 1e-20, 1e-30, 1e-300])
def test_a_vanishing_loss_probability_loses_no_atom(probability: float) -> None:
    num_qubits = 64
    targets = " ".join(str(q) for q in range(num_qubits))
    writer = SegmentWriter(
        [stim.Circuit(f"I_ERROR({probability!r}) {targets}")], num_qubits, seed=1
    )
    for _ in range(200):
        _, _, state = writer.write(0, np.zeros(num_qubits, dtype=np.uint8))
        assert not state.any()


@pytest.mark.parametrize("index", [-1, 2, 7])
def test_refuses_a_segment_index_out_of_range(index: int) -> None:
    writer = SegmentWriter([stim.Circuit("M 0"), stim.Circuit("M 0 1")], 2, seed=1)
    with pytest.raises(IndexError, match="segment"):
        writer.write(index, np.zeros(2, dtype=np.uint8))
    with pytest.raises(IndexError, match="segment"):
        writer.num_measurements(index)


def test_refuses_a_state_of_the_wrong_length() -> None:
    writer = SegmentWriter([stim.Circuit("M 0")], 2, seed=1)
    with pytest.raises(ValueError, match="shape"):
        writer.write(0, np.zeros(3, dtype=np.uint8))


def test_refuses_a_segment_that_is_not_a_circuit() -> None:
    with pytest.raises(TypeError, match="stim.Circuit"):
        SegmentWriter(["M 0"], 1)


def test_refuses_a_segment_wider_than_the_state() -> None:
    with pytest.raises(ValueError, match="qubits"):
        SegmentWriter([stim.Circuit("M 3")], 2)


def test_refuses_the_gates_the_tableau_sampler_refuses() -> None:
    with pytest.raises(NotImplementedError):
        SegmentWriter([stim.Circuit("MY 0")], 1)



def test_write_returns_the_text_meas_lost_and_outgoing_state(
    circuit: stim.Circuit,
) -> None:
    writer = SegmentWriter([circuit], circuit.num_qubits, seed=11)
    written = writer.write(0, np.zeros(circuit.num_qubits, dtype=np.uint8))
    assert len(written) == 3
    text, meas_lost, atom_lost = written
    assert isinstance(text, str)
    assert meas_lost.shape == (writer.num_measurements(0),)
    assert atom_lost.shape == (circuit.num_qubits,)



def test_write_takes_only_the_segment_and_the_incoming_state() -> None:
    writer = SegmentWriter([stim.Circuit("I_ERROR(1) 0\nM 0")], 1, seed=1)
    with pytest.raises(TypeError):
        writer.write(0, np.zeros(1, dtype=np.uint8), True)  # type: ignore[call-arg]


def test_the_options_are_keyword_only() -> None:
    with pytest.raises(TypeError):
        SegmentWriter([stim.Circuit("M 0")], 1, 7)  # type: ignore[misc]
