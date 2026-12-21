"""
Tests of loss site and wire enumeration.
"""

from __future__ import annotations

import numpy as np
import pytest
import stim

from qec_atom.codes import repetition_code
from qec_atom.experiment import (
    AtomicNoiseParams,
    build_memory_circuit,
    inject_noise_atomic,
)
from qec_atom.loss_sites import LossSiteTable, enumerate_loss_sites

from .memory_params import memory_params

#: Three atoms with single and pair loss sites, a measure-reset and a plain
#: measurement; site indices in the tests refer to this circuit.
HAND_CIRCUIT = """
R 0 1 2
I_ERROR(0.1) 0 1 2
Z 0
I_ERROR(0.2) 0
TICK
CX 0 2
I_ERROR(0.1) 0 2
II_ERROR(0.05) 0 2
CX 1 2
I_ERROR(0.1) 1 2
MR 2
DETECTOR rec[-1]
X_ERROR(0.01) 0
I_ERROR(0.1) 2
CX 0 2
CX 1 2
M 2
DETECTOR rec[-1] rec[-2]
M(0.02) 0 1
OBSERVABLE_INCLUDE(0) rec[-2]
"""


@pytest.fixture(scope="module")
def hand_circuit() -> stim.Circuit:
    return stim.Circuit(HAND_CIRCUIT)


class TestHandCircuit:
    """
    Loss sites and wires of the hand-written circuit.
    """

    @pytest.fixture(scope="class")
    def sites(self, hand_circuit: stim.Circuit) -> LossSiteTable:
        return enumerate_loss_sites(hand_circuit)

    def test_counts_single_and_pair_sites(self, sites: LossSiteTable) -> None:
        assert len(sites) == 10
        assert int(np.sum(sites.q1 < 0)) == 9
        assert int(np.sum(sites.q1 >= 0)) == 1

    def test_sites_are_in_circuit_order(self, sites: LossSiteTable) -> None:
        assert np.all(np.diff(sites.instr_idx) >= 0)
        assert sites.instr_idx.tolist() == [1, 1, 1, 3, 6, 6, 7, 9, 9, 13]

    def test_atoms_and_probabilities(self, sites: LossSiteTable) -> None:
        assert sites.q0.tolist() == [0, 1, 2, 0, 0, 2, 0, 1, 2, 2]
        assert sites.q1.tolist() == [-1, -1, -1, -1, -1, -1, 2, -1, -1, -1]
        assert sites.prob.tolist() == pytest.approx(
            [0.1, 0.1, 0.1, 0.2, 0.1, 0.1, 0.05, 0.1, 0.1, 0.1]
        )

    def test_wires_split_at_reload_only(self, sites: LossSiteTable) -> None:
        assert sites.num_wires == 4
        assert sites.wire_qubit.tolist() == [0, 1, 2, 2]
        q2_wires = sites.wire0[sites.q0 == 2].tolist()
        assert q2_wires == [2, 2, 2, 3]
        assert sites.wire1[6] == 2 and sites.wire0[6] == 0

    def test_wire_end_is_the_reload_or_the_circuit_end(
        self, sites: LossSiteTable, hand_circuit: stim.Circuit
    ) -> None:
        n = len(hand_circuit.flattened())
        assert sites.wire_end.tolist() == [n, n, 10, n]

    def test_wire1_is_minus_one_for_single_sites(self, sites: LossSiteTable) -> None:
        assert np.all(sites.wire1[sites.q1 < 0] == -1)

    def test_lossless_circuit_has_no_sites(self) -> None:
        sites = enumerate_loss_sites(stim.Circuit("R 0\nM 0\nDETECTOR rec[-1]"))
        assert len(sites) == 0
        assert sites.num_wires == 0


class TestBuiltCircuit:
    """
    Loss sites of a memory circuit and of `REPEAT` blocks.
    """

    def test_site_count_matches_instruction_targets(self) -> None:
        code = repetition_code(3)
        noisy = inject_noise_atomic(
            build_memory_circuit(code, memory_params("Z", 2)),
            AtomicNoiseParams(p_loss_single=1e-3, p_loss_two=4e-3, p_loss_idle=1e-4),
        )
        flat = noisy.flattened()
        expected = sum(
            len(i.targets_copy()) for i in flat if i.name == "I_ERROR"
        ) + sum(len(i.targets_copy()) // 2 for i in flat if i.name == "II_ERROR")
        sites = enumerate_loss_sites(noisy)
        assert len(sites) == expected
        assert set(np.unique(sites.prob).tolist()) == {1e-4, 1e-3, 2e-3}

    def test_repeat_blocks_are_flattened(self) -> None:
        circuit = stim.Circuit("R 0\nREPEAT 3 {\nI_ERROR(0.1) 0\nTICK\n}\nM 0")
        assert len(enumerate_loss_sites(circuit)) == 3
