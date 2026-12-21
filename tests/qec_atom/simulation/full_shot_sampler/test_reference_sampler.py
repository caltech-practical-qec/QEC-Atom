"""Tests for `TableauSampler` against a pure-Python reference implementation."""

from __future__ import annotations

import itertools
import pathlib
import unittest

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.codes import CSSCode
from qec_atom.experiment.memory_circuit import build_memory_circuit
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from qec_atom.data.data_classes import RecordConvention
from qec_atom.simulation import TableauSampler
from qec_atom.circuit_maps import build_m2d_matrix
from ...lossy_fixtures import lossy_circuit
from ...memory_params import memory_params

_PC2_WORDS = (
    "IX", "IY", "IZ",
    "XI", "XX", "XY", "XZ",
    "YI", "YX", "YY", "YZ",
    "ZI", "ZX", "ZY", "ZZ",
)


def _single_qubit_marginal(
    name: str, args: list[float], operand: int
) -> tuple[str, list[float]]:
    """Return the single-qubit channel a two-qubit channel leaves on `operand`."""
    if name == "DEPOLARIZE2":
        return "DEPOLARIZE1", [0.8 * args[0]]
    if name == "PAULI_CHANNEL_2":
        marginal = {"X": 0.0, "Y": 0.0, "Z": 0.0}
        for word, prob in zip(_PC2_WORDS, args):
            pauli = word[operand]
            if pauli != "I":
                marginal[pauli] += prob
        return "PAULI_CHANNEL_1", [marginal["X"], marginal["Y"], marginal["Z"]]
    raise NotImplementedError(f"no marginal implemented for {name}")


_Z_MEAS = frozenset({"M", "MZ", "MR", "MRZ"})
_X_MEAS = frozenset({"MX", "MRX"})

_CODE_PATH = (
    pathlib.Path(__file__).resolve().parents[4] / "data" / "codes" / "gross_144_12_12.npz"
)


def _parity_rows(
    circuit: stim.Circuit,
) -> tuple[npt.NDArray[np.int64], npt.NDArray[np.int64]]:
    """
    Return the measurement-to-detector and observable rows of `circuit` (0/1
    `[num_detectors, num_measurements]` and `[num_observables, num_measurements]`),
    read from the `rec` targets of its `DETECTOR` and `OBSERVABLE_INCLUDE`
    instructions.
    """
    dep = np.zeros((circuit.num_detectors, circuit.num_measurements), dtype=np.int64)
    obs = np.zeros((circuit.num_observables, circuit.num_measurements), dtype=np.int64)
    detector = 0
    measured = 0
    for inst in circuit.flattened():
        if inst.name in ("DETECTOR", "OBSERVABLE_INCLUDE"):
            row = (
                dep[detector]
                if inst.name == "DETECTOR"
                else obs[int(inst.gate_args_copy()[0])]
            )
            for t in inst.targets_copy():
                if not t.is_measurement_record_target:
                    raise NotImplementedError(f"no parity of a {t!r} target")
                row[measured + t.value] = (row[measured + t.value] + 1) % 2
            detector += inst.name == "DETECTOR"
        else:
            measured += inst.num_measurements
    return dep, obs


class ReferenceTableauSampler:
    """
    Pure-Python reference implementation of `TableauSampler` that shares no code
    with its Cython/C++ path. It builds each loss-applied circuit with
    `stim.Circuit.append` and applies an explicit single-qubit marginal to the
    survivor of a half-lost pair instead of emitting the two-qubit channel whole.
    """

    def __init__(
        self,
        circuit: stim.Circuit,
        zero_meas_lost: bool,
        seed: int,
        loss_cancel_pauli: bool = False,
        convention: RecordConvention = RecordConvention.RAW,
    ) -> None:
        self.flat = list(circuit.flattened())
        self.loss_cancel_pauli = loss_cancel_pauli
        self.convention = convention
        self.num_qubits = circuit.num_qubits
        self.num_measurements = circuit.num_measurements
        self.zero_meas_lost = zero_meas_lost
        self.rng = np.random.default_rng(seed)
        self.dep, self.obs_supp = _parity_rows(circuit)
        self.reference = np.asarray(circuit.reference_sample(), dtype=np.uint8)

    def _apply_losses(
        self, lost: npt.NDArray[np.bool_], dirty: npt.NDArray[np.uint8]
    ) -> stim.Circuit:
        """
        Return one shot's loss-applied circuit. Draws loss events into `lost` (bool
        `[n_qubits]`) and sets `dirty` (uint8 `[n_meas]`) to 1 where the measured atom
        is lost; both are updated in place.
        """
        out = stim.Circuit()
        midx = 0
        for inst in self.flat:
            name = inst.name
            if name == "I_ERROR":
                p = inst.gate_args_copy()[0]
                for t in inst.targets_copy():
                    if not lost[t.value] and self.rng.random() < p:
                        lost[t.value] = True
                continue
            if name == "II_ERROR":
                p = inst.gate_args_copy()[0]
                ts = [t.value for t in inst.targets_copy()]
                for i in range(0, len(ts) - 1, 2):
                    q1, q2 = ts[i], ts[i + 1]
                    if not (lost[q1] and lost[q2]) and self.rng.random() < p:
                        lost[q1] = lost[q2] = True
                continue
            try:
                data = stim.gate_data(name)
            except KeyError:
                continue
            args = inst.gate_args_copy()
            ts = [t.value for t in inst.targets_copy()]
            if data.produces_measurements:
                is_x = name in _X_MEAS
                reset_name = "R" if is_x else "RX"
                lost_now = [q for q in ts if lost[q]]
                for i, q in enumerate(ts):
                    if lost[q]:
                        dirty[midx + i] = 1
                if lost_now:
                    out.append(reset_name, lost_now)
                    out.append("TICK")
                out.append(name, ts, args)
                out.append("TICK")
                if data.is_reset:
                    lost[ts] = False
                midx += len(ts)
            elif data.is_reset:
                lost[ts] = False
                out.append(name, ts, args)
                out.append("TICK")
            elif name == "SWAP":
                # A SWAP relabels atoms: it always runs, and each loss flag follows
                # its state.
                for i in range(0, len(ts) - 1, 2):
                    lost[ts[i]], lost[ts[i + 1]] = lost[ts[i + 1]], lost[ts[i]]
                out.append(name, ts, args)
                out.append("TICK")
            elif data.is_two_qubit_gate:
                keep: list[int] = []
                survivors: tuple[list[int], list[int]] = ([], [])
                for i in range(0, len(ts) - 1, 2):
                    if not lost[ts[i]] and not lost[ts[i + 1]]:
                        keep += [ts[i], ts[i + 1]]
                    elif lost[ts[i]] != lost[ts[i + 1]]:
                        operand = 1 if lost[ts[i]] else 0
                        survivors[operand].append(ts[i + operand])
                if keep:
                    out.append(name, keep, args)
                    out.append("TICK")
                if not self.loss_cancel_pauli and data.is_noisy_gate:
                    for operand, targets in enumerate(survivors):
                        if not targets:
                            continue
                        marg_name, marg_args = _single_qubit_marginal(
                            name, args, operand
                        )
                        out.append(marg_name, targets, marg_args)
                        out.append("TICK")
            elif data.is_single_qubit_gate:
                keep = [q for q in ts if not lost[q]]
                if keep:
                    out.append(name, keep, args)
                    out.append("TICK")
        return out

    def sample_batch(
        self, num_shots: int
    ) -> tuple[
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
        npt.NDArray[np.bool_],
    ]:
        """Return `(obs, meas_lost, det_values, det_dirty)` of `num_shots` shots."""
        fm, lm, det, dd = [], [], [], []
        for _ in range(num_shots):
            lost = np.zeros(self.num_qubits, dtype=bool)
            dirty = np.zeros(self.num_measurements, dtype=np.uint8)
            adapted = self._apply_losses(lost, dirty)
            sim = stim.TableauSimulator(seed=int(self.rng.integers(0, 2**62)))
            sim.do(adapted)
            meas = np.array(sim.current_measurement_record(), dtype=np.uint8)
            if self.convention is RecordConvention.FLIP:
                meas ^= self.reference
            dirty_dets = np.asarray(self.dep.dot(dirty)) > 0
            if self.zero_meas_lost:
                meas = np.where(dirty.astype(bool), 0, meas)
            obs = np.asarray(self.obs_supp.dot(meas)) % 2
            dets = np.asarray(self.dep.dot(meas)) % 2
            fm.append(obs.astype(bool))
            lm.append(dirty.astype(bool))
            det.append(dets.astype(bool))
            dd.append(dirty_dets)
        return np.array(fm), np.array(lm), np.array(det), np.array(dd)


def _max_rate_z(
    a: npt.NDArray[np.bool_], b: npt.NDArray[np.bool_]
) -> float:
    """Return the largest two-proportion z-score over the columns of `a` and `b`."""
    n = a.shape[0]
    pool = (a.sum(0) + b.sum(0)) / (2 * n)
    se = np.sqrt(np.maximum(pool * (1 - pool) * 2 / n, 1e-12))
    return float((np.abs(a.mean(0) - b.mean(0)) / se).max())


def _shot_mean_t(a: npt.NDArray[np.floating], b: npt.NDArray[np.floating]) -> float:
    """Return Welch's t statistic for the difference of the means of `a` and `b`."""
    se = np.sqrt(a.var(ddof=1) / a.size + b.var(ddof=1) / b.size)
    return float((a.mean() - b.mean()) / max(se, 1e-12))


class TestReferenceAgreementDeterministic(unittest.TestCase):

    CIRCUITS = {
        "cx_cancelled_by_lost_control": """
            R 0 1
            X 0
            I_ERROR(1) 0
            CX 0 1
            M 0 1
            DETECTOR rec[-1]
        """,
        "loss_persists_through_plain_m": """
            R 0
            I_ERROR(1) 0
            M 0
            TICK
            M 0
        """,
        "mr_reloads_atom": """
            R 0
            I_ERROR(1) 0
            MR 0
            X 0
            TICK
            M 0
        """,
        "explicit_reset_reloads_atom": """
            R 0
            I_ERROR(1) 0
            R 0
            X 0
            M 0
        """,
        "ii_error_loses_pair": """
            R 0 1 2 3
            X 2
            II_ERROR(1) 0 1
            X_ERROR(1) 0 3
            M 0 1 2 3
            DETECTOR rec[-4] rec[-3]
            DETECTOR rec[-2] rec[-1]
        """,
        "ii_error_fires_when_partner_lost": """
            R 0 1
            I_ERROR(1) 0
            II_ERROR(1) 0 1
            X 1
            M 0 1
        """,
        "mx_basis_reset_injection": """
            RX 0 1
            Z 1
            I_ERROR(1) 0
            MX 0 1
        """,
        "swap_moves_the_loss_flag": """
            R 0 1
            X 0
            I_ERROR(1) 1
            SWAP 0 1
            M 0 1
            DETECTOR rec[-1]
            DETECTOR rec[-2]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """,
    }

    def test_exact_agreement_on_deterministic_loss_circuits(self) -> None:
        for convention in RecordConvention:
            for label, text in self.CIRCUITS.items():
                with self.subTest(circuit=label, convention=convention):
                    circuit = stim.Circuit(text)
                    fast = TableauSampler(
                        circuit,
                        zero_meas_lost=True,
                        seed=11,
                        convention=convention,
                    )
                    got = fast.sample_batch(8)
                    ref = ReferenceTableauSampler(
                        circuit,
                        zero_meas_lost=True,
                        seed=22,
                        convention=convention,
                    )
                    fm, lm, det, dd = ref.sample_batch(8)
                    np.testing.assert_array_equal(got.meas_lost, lm, err_msg=label)
                    np.testing.assert_array_equal(got.det_dirty, dd, err_msg=label)
                    np.testing.assert_array_equal(got.det_values, det, err_msg=label)
                    np.testing.assert_array_equal(got.obs, fm, err_msg=label)


class TestReferenceAgreementSmallCircuit(unittest.TestCase):

    N_SHOTS = 3000
    Z_MAX = 5.0

    def _circuit(self) -> stim.Circuit:
        return stim.Circuit("""
            R 0 1 2
            X_ERROR(0.02) 0 1
            I_ERROR(0.05) 0 1 2
            CX 0 2 1 2
            DEPOLARIZE2(0.02) 0 2 1 2
            # Asymmetric: the marginal is X=0.04,Z=0.01 on the first operand
            # and X=0.02,Z=0.01 on the second, so a half-lost pair only agrees
            # with the reference if the surviving operand's position is used.
            PAULI_CHANNEL_2(0.02,0,0,0.04,0,0,0,0,0,0,0,0,0,0,0.01) 0 2 1 2
            II_ERROR(0.03) 0 2 1 2
            M(0.01) 2
            R 2
            I_ERROR(0.05) 0 1 2
            CX 0 2 1 2
            M(0.01) 2
            DETECTOR rec[-1] rec[-2]
            M 0 1
            OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
        """)

    def test_rates_match_reference_for_all_flag_combinations(self) -> None:
        for zero_meas_lost, loss_cancel_pauli, convention in itertools.product(
            (True, False), (True, False), tuple(RecordConvention)
        ):
                with self.subTest(
                    zero_meas_lost=zero_meas_lost,
                    loss_cancel_pauli=loss_cancel_pauli,
                    convention=convention,
                ):
                    circuit = self._circuit()
                    fast = TableauSampler(
                        circuit,
                        zero_meas_lost=zero_meas_lost,
                        seed=33,
                        loss_cancel_pauli=loss_cancel_pauli,
                        convention=convention,
                    )
                    got = fast.sample_batch(self.N_SHOTS)
                    ref = ReferenceTableauSampler(
                        circuit,
                        zero_meas_lost=zero_meas_lost,
                        seed=44,
                        loss_cancel_pauli=loss_cancel_pauli,
                        convention=convention,
                    )
                    fm, lm, det, dd = ref.sample_batch(self.N_SHOTS)
                    self.assertLess(_max_rate_z(got.meas_lost, lm), self.Z_MAX)
                    self.assertLess(_max_rate_z(got.det_dirty, dd), self.Z_MAX)
                    self.assertLess(_max_rate_z(got.det_values, det), self.Z_MAX)
                    self.assertLess(_max_rate_z(got.obs, fm), self.Z_MAX)


@pytest.mark.slow
class TestReferenceAgreementTeleportation(unittest.TestCase):
    """
    A lossy Steane memory that teleports every 4 rounds; each teleportation round of
    the one-bit and the Knill gadget relabels atoms with `SWAP`.
    """

    N_SHOTS = 3000
    Z_MAX = 5.0

    def test_rates_match_reference_on_teleportation_memories(self) -> None:
        for tele_gadget in ("onebit", "knill"):
            with self.subTest(tele_gadget=tele_gadget):
                circuit = lossy_circuit(8, 4, tele_gadget)
                self.assertIn("SWAP", {inst.name for inst in circuit.flattened()})
                fast = TableauSampler(circuit, zero_meas_lost=True, seed=55)
                got = fast.sample_batch(self.N_SHOTS)
                ref = ReferenceTableauSampler(circuit, zero_meas_lost=True, seed=66)
                fm, lm, det, dd = ref.sample_batch(self.N_SHOTS)
                self.assertLess(_max_rate_z(got.meas_lost, lm), self.Z_MAX)
                self.assertLess(_max_rate_z(got.det_dirty, dd), self.Z_MAX)
                self.assertLess(_max_rate_z(got.det_values, det), self.Z_MAX)
                self.assertLess(_max_rate_z(got.obs, fm), self.Z_MAX)


@pytest.mark.slow
class TestReferenceAgreementGross144(unittest.TestCase):

    N_SHOTS = 2000
    Z_MAX = 5.0
    T_MAX = 4.0
    P = 0.005

    @classmethod
    def setUpClass(cls) -> None:
        if not _CODE_PATH.exists():
            raise unittest.SkipTest(f"code file not found: {_CODE_PATH}")
        code = CSSCode.load(_CODE_PATH)
        cls.n = code.n
        circuit = build_memory_circuit(code, memory_params("X", rounds=2))
        params = AtomicNoiseParams(
            p_reset=cls.P,
            p_meas=cls.P,
            p_data_meas=cls.P,
            p_dep_single=cls.P,
            p_dep_two=cls.P,
            p_dep_idle=cls.P,
            p_loss_idle=cls.P,
            p_loss_single=cls.P,
            p_loss_two=cls.P,
        )
        cls.noisy = inject_noise_atomic(circuit, params)
        fast = TableauSampler(
            cls.noisy, zero_meas_lost=True, seed=101
        )
        cls.got = fast.sample_batch(cls.N_SHOTS)
        ref = ReferenceTableauSampler(
            cls.noisy, zero_meas_lost=True, seed=202
        )
        cls.ref_fm, cls.ref_lm, cls.ref_det, cls.ref_dd = ref.sample_batch(
            cls.N_SHOTS
        )

    def test_dirty_det_equals_dependency_or_of_lost_meas(self) -> None:
        dep = build_m2d_matrix(self.noisy)
        recomputed = (
            np.asarray(dep.dot(self.got.meas_lost.astype(np.uint8).T)) > 0
        ).T
        np.testing.assert_array_equal(recomputed, self.got.det_dirty)

    def test_dirty_detectors_keep_their_values(self) -> None:
        self.assertTrue(
            (self.got.det_values & self.got.det_dirty).any(),
            "expected at least one dirty detector with value 1",
        )

    def test_loss_marks_the_final_measurement_layer(self) -> None:
        total = self.noisy.num_measurements
        final_layer = self.got.meas_lost[:, total - self.n :]
        self.assertEqual(final_layer.shape[1], self.n)
        self.assertTrue(final_layer.any())

    def test_per_column_rates_match_reference(self) -> None:
        self.assertLess(_max_rate_z(self.got.meas_lost, self.ref_lm), self.Z_MAX)
        self.assertLess(_max_rate_z(self.got.det_dirty, self.ref_dd), self.Z_MAX)
        self.assertLess(_max_rate_z(self.got.det_values, self.ref_det), self.Z_MAX)
        self.assertLess(_max_rate_z(self.got.obs, self.ref_fm), self.Z_MAX)

    def test_shot_level_dirty_fraction_matches_reference(self) -> None:
        t = _shot_mean_t(self.got.meas_lost.mean(1), self.ref_lm.mean(1))
        self.assertLess(abs(t), self.T_MAX)

    def test_shot_level_detector_fraction_matches_reference(self) -> None:
        t = _shot_mean_t(self.got.det_values.mean(1), self.ref_det.mean(1))
        self.assertLess(abs(t), self.T_MAX)


if __name__ == "__main__":
    unittest.main()
