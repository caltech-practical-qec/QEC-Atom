"""Tests for `TableauSampler`: loss model, record conventions, flags and refusals."""

from __future__ import annotations

import time
import unittest

import numpy as np
import pytest
import stim

from qec_atom.data.data_classes import RecordConvention, SimData
from qec_atom.simulation import TableauSampler


def _rep_circuit(p_dep: float = 0.001, p_loss: float = 0.001) -> stim.Circuit:
    """Return a two-round repetition code on data qubits 0 and 1 with noise and loss."""
    return stim.Circuit(f"""
        # Round 1 parity check
        CX 0 2 1 2
        DEPOLARIZE2({p_dep}) 0 2 1 2
        I_ERROR({p_loss}) 0 1 2
        M 2
        DEPOLARIZE1({p_dep}) 0 1
        # Round 2 parity check
        R 2
        CX 0 2 1 2
        DEPOLARIZE2({p_dep}) 0 2 1 2
        I_ERROR({p_loss}) 0 1 2
        M 2
        DETECTOR rec[-1] rec[-2]
        # final data readout
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    """)


def _lossless_circuit() -> stim.Circuit:
    return _rep_circuit(p_dep=0.001, p_loss=0.0)


class TestSamplerCoreOutputShape(unittest.TestCase):
    def setUp(self) -> None:
        self.circuit = _rep_circuit()
        self.sampler = TableauSampler(self.circuit, seed=0)

    def test_returns_simdata(self) -> None:
        r = self.sampler.sample()
        self.assertIsInstance(r, SimData)

    def test_det_shape_matches_circuit(self) -> None:
        r = self.sampler.sample()
        n_det = self.circuit.num_detectors
        self.assertEqual(r.det_values.shape, (1, n_det))

    def test_obs_shape_is_num_observables(self) -> None:
        r = self.sampler.sample()
        self.assertEqual(r.obs.shape, (1, self.circuit.num_observables))
        self.assertEqual(self.circuit.num_observables, 1)

    def test_lost_meas_shape_is_total_meas(self) -> None:
        r = self.sampler.sample()
        self.assertEqual(r.meas_lost.shape, (1, self.circuit.num_measurements))

    def test_det_dtype_bool(self) -> None:
        r = self.sampler.sample()
        self.assertEqual(r.det_values.dtype, bool)

    def test_obs_dtype_bool(self) -> None:
        r = self.sampler.sample()
        self.assertEqual(r.obs.dtype, bool)

    def test_lost_meas_dtype_bool(self) -> None:
        r = self.sampler.sample()
        self.assertEqual(r.meas_lost.dtype, bool)

    def test_dirty_det_shape_matches_det(self) -> None:
        r = self.sampler.sample()
        self.assertEqual(r.det_dirty.shape, r.det_values.shape)


class TestSamplerCoreOutputValues(unittest.TestCase):
    def test_no_loss_no_dirty_detectors(self) -> None:
        s = TableauSampler(_lossless_circuit(), seed=0)
        for _ in range(200):
            r = s.sample()
            self.assertFalse(
                np.any(r.det_dirty),
                "det_dirty set despite zero loss probability",
            )

    def test_no_loss_no_dirty_lost_meas(self) -> None:
        s = TableauSampler(_lossless_circuit(), seed=0)
        for _ in range(200):
            r = s.sample()
            self.assertFalse(
                np.any(r.meas_lost),
                "meas_lost set despite zero loss probability",
            )

    def test_loss_causes_dirty_detectors(self) -> None:
        s = TableauSampler(_rep_circuit(p_loss=0.1), seed=0)
        found_dirty = False
        for _ in range(500):
            r = s.sample()
            if np.any(r.det_dirty):
                found_dirty = True
                break
        self.assertTrue(found_dirty, "No dirty detector seen with p_loss=0.1 over 500 shots")

    def test_loss_appears_in_lost_meas(self) -> None:
        s = TableauSampler(_rep_circuit(p_loss=0.1), seed=0)
        found_lost = False
        for _ in range(500):
            r = s.sample()
            if np.any(r.meas_lost):
                found_lost = True
                break
        self.assertTrue(found_lost, "No meas_lost set with p_loss=0.1 over 500 shots")


class TestSamplerCoreDeterminism(unittest.TestCase):
    def test_same_seed_same_result(self) -> None:
        circ = _rep_circuit()
        s1 = TableauSampler(circ, seed=0)
        s2 = TableauSampler(circ, seed=0)
        for _ in range(10):
            r1 = s1.sample()
            r2 = s2.sample()
            np.testing.assert_array_equal(r1.obs, r2.obs)
            np.testing.assert_array_equal(r1.meas_lost, r2.meas_lost)
            np.testing.assert_array_equal(r1.det_values, r2.det_values)

    def test_different_seeds_differ(self) -> None:
        circ = _rep_circuit(p_dep=0.05, p_loss=0.05)
        s1 = TableauSampler(circ, seed=0)
        s2 = TableauSampler(circ, seed=99)
        mismatch = False
        for _ in range(100):
            r1 = s1.sample()
            r2 = s2.sample()
            if not np.array_equal(r1.det_values, r2.det_values):
                mismatch = True
                break
        self.assertTrue(
            mismatch, "two different seeds returned identical shots for 100 shots"
        )


class TestSamplerCoreMultiShotCorrectness(unittest.TestCase):

    def test_multishot_consistent_output_shape(self) -> None:
        s = TableauSampler(_rep_circuit(), seed=0)
        expected_obs_shape = s.sample().obs.shape
        expected_det_shape = s.sample().det_values.shape
        for _ in range(998):
            r = s.sample()
            self.assertEqual(r.obs.shape, expected_obs_shape)
            self.assertEqual(r.det_values.shape, expected_det_shape)

    def test_high_loss_rate_same_structure(self) -> None:
        s = TableauSampler(_rep_circuit(p_loss=0.5), seed=0)
        ref = s.sample()
        n_obs = ref.obs.shape[1]
        n_lost = ref.meas_lost.shape[1]
        n_det = ref.det_values.shape[1]
        for _ in range(200):
            r = s.sample()
            self.assertEqual(r.obs.shape[1], n_obs)
            self.assertEqual(r.meas_lost.shape[1], n_lost)
            self.assertEqual(r.det_values.shape[1], n_det)


def _noisy_meas_circuit(p_meas: float) -> stim.Circuit:
    """Return a circuit with noisy detector measurements and a noiseless observable."""
    return stim.Circuit(f"""
        CX 0 2 1 2
        M({p_meas}) 2
        R 2
        CX 0 2 1 2
        M({p_meas}) 2
        DETECTOR rec[-1] rec[-2]
        M({p_meas}) 0 1
        M 0 1
        DETECTOR rec[-3] rec[-5]
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    """)


class TestMeasurementNoiseSplit(unittest.TestCase):
    def test_obs_is_noiseless(self) -> None:
        s_noisy = TableauSampler(_noisy_meas_circuit(p_meas=0.5), seed=7)
        for _ in range(200):
            r = s_noisy.sample()
            self.assertFalse(r.obs.any(), "obs deviated from the observable baseline")

    def test_detectors_use_noisy_path(self) -> None:
        s_noisy = TableauSampler(_noisy_meas_circuit(p_meas=0.3), seed=1)
        s_clean = TableauSampler(_noisy_meas_circuit(p_meas=0.0), seed=1)
        num_shots = 500
        fires_noisy = sum(int(np.any(s_noisy.sample().det_values)) for _ in range(num_shots))
        fires_clean = sum(int(np.any(s_clean.sample().det_values)) for _ in range(num_shots))
        self.assertGreater(
            fires_noisy, fires_clean,
            "detectors with measurement noise should read 1 more often than noiseless ones",
        )

    def test_meas_flip_rate_matches_probability(self) -> None:
        p_meas = 0.25
        circuit = stim.Circuit(f"""
            M({p_meas}) 0
            M 0
            DETECTOR rec[-2]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        s = TableauSampler(circuit, seed=5)
        num_shots = 2000
        fired = 0
        for _ in range(num_shots):
            r = s.sample()
            fired += int(r.det_values[0, 0])
            self.assertFalse(r.obs[0, 0])
        self.assertAlmostEqual(fired / num_shots, p_meas, delta=0.03)


class TestLossPersistsThroughMeasurement(unittest.TestCase):

    def test_lost_qubit_flagged_in_both_final_layers(self) -> None:
        circuit = stim.Circuit("""
            I_ERROR(1.0) 0
            M(0.1) 0
            M 0
            DETECTOR rec[-2]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        s = TableauSampler(circuit, seed=0)
        for _ in range(50):
            r = s.sample()
            self.assertTrue(r.meas_lost[0, 0], "the noisy measurement must be lost")
            self.assertTrue(r.meas_lost[0, 1], "the noiseless measurement must be lost")
            self.assertTrue(r.det_dirty[0, 0], "a detector on a lost atom must be dirty")

    def test_mr_reloads_atom(self) -> None:
        circuit = stim.Circuit("""
            I_ERROR(1.0) 0
            MR 0
            M 0
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        s = TableauSampler(circuit, seed=0)
        for _ in range(50):
            r = s.sample()
            self.assertTrue(r.meas_lost[0, 0], "MR of a lost atom must be lost")
            self.assertFalse(r.meas_lost[0, 1], "MR resets, so the atom is reloaded")


def _correlated_loss_circuit(p_corr: float) -> stim.Circuit:
    return stim.Circuit(f"""
        II_ERROR({p_corr}) 0 1
        CX 0 2 1 2
        M 2
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    """)


def _two_pair_circuit(p_corr: float) -> stim.Circuit:
    return stim.Circuit(f"""
        II_ERROR({p_corr}) 0 1 2 3
        CX 0 4 1 4 2 4 3 4
        M 4
        M 0 1 2 3
        OBSERVABLE_INCLUDE(0) rec[-4] rec[-3] rec[-2] rec[-1]
    """)


class TestCorrelatedLoss(unittest.TestCase):
    def test_certain_loss_marks_both_qubits(self) -> None:
        s = TableauSampler(_correlated_loss_circuit(p_corr=1.0), seed=0)
        for _ in range(100):
            r = s.sample()
            self.assertTrue(r.meas_lost[0, 1], "qubit 0 not marked lost")
            self.assertTrue(r.meas_lost[0, 2], "qubit 1 not marked lost")

    def test_zero_prob_no_loss(self) -> None:
        s = TableauSampler(_correlated_loss_circuit(p_corr=0.0), seed=0)
        for _ in range(200):
            r = s.sample()
            self.assertFalse(np.any(r.meas_lost), "unexpected loss with p=0")

    def test_partner_of_already_lost_qubit_can_still_be_lost(self) -> None:
        circuit = stim.Circuit("""
            I_ERROR(1.0) 0
            II_ERROR(1.0) 0 1
            M 0 1
        """)
        s = TableauSampler(circuit, seed=0)
        for _ in range(100):
            r = s.sample()
            self.assertTrue(r.meas_lost[0, 0], "qubit 0 not marked lost")
            self.assertTrue(
                r.meas_lost[0, 1],
                "II_ERROR must still be able to lose the partner of an "
                "already-lost qubit",
            )

    def test_losses_are_correlated(self) -> None:
        s = TableauSampler(_correlated_loss_circuit(p_corr=0.5), seed=0)
        for _ in range(1000):
            r = s.sample()
            lost_q0 = bool(r.meas_lost[0, 1])
            lost_q1 = bool(r.meas_lost[0, 2])
            self.assertEqual(
                lost_q0, lost_q1,
                "II_ERROR lost only one atom of the pair (0, 1)",
            )

    def test_independent_pairs_are_uncorrelated(self) -> None:
        s = TableauSampler(_two_pair_circuit(p_corr=0.5), seed=0)
        num_shots = 2000
        both_lost = 0
        pair0_only = 0
        pair1_only = 0
        neither = 0
        for _ in range(num_shots):
            r = s.sample()
            p0_lost = bool(r.meas_lost[0, 1])
            p1_lost = bool(r.meas_lost[0, 3])
            if p0_lost and p1_lost:
                both_lost += 1
            elif p0_lost:
                pair0_only += 1
            elif p1_lost:
                pair1_only += 1
            else:
                neither += 1
        for count in (both_lost, pair0_only, pair1_only, neither):
            self.assertAlmostEqual(count / num_shots, 0.25, delta=0.05)


@pytest.mark.throughput
class TestThroughput(unittest.TestCase):

    def test_throughput_above_baseline(self) -> None:
        circ = _rep_circuit(p_dep=0.001, p_loss=0.001)
        s = TableauSampler(circ, seed=0)
        n_warmup = 50
        num_shots = 2000
        for _ in range(n_warmup):
            s.sample()
        t0 = time.perf_counter()
        for _ in range(num_shots):
            s.sample()
        elapsed = time.perf_counter() - t0
        throughput = num_shots / elapsed
        min_throughput = 3000
        self.assertGreater(
            throughput,
            min_throughput,
            f"Throughput {throughput:.0f} shots/sec below {min_throughput} threshold",
        )


class TestSamplerCoreErrorPaths:
    def test_the_options_are_keyword_only(self) -> None:
        with pytest.raises(TypeError):
            TableauSampler(_rep_circuit(), True)  # type: ignore[misc]
        with pytest.raises(TypeError):
            TableauSampler(_rep_circuit(), True, 42)  # type: ignore[misc]


    def test_non_circuit_raises_type_error(self) -> None:
        with pytest.raises(TypeError):
            TableauSampler(42)  # type: ignore[arg-type]

    def test_repeat_block_is_handled_transparently(self) -> None:
        circuit = stim.Circuit("""
            REPEAT 3 {
                CX 0 1
            }
            M 0 1
            OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
        """)
        s = TableauSampler(circuit, seed=0)
        r = s.sample()
        assert r.obs.shape == (1, 1)

    def test_mpp_raises_not_implemented_error(self) -> None:
        circuit = stim.Circuit("M 0\nMPP X0*Z1")
        with pytest.raises(NotImplementedError, match="MPP"):
            TableauSampler(circuit)

    def test_my_raises_not_implemented_error(self) -> None:
        circuit = stim.Circuit("MY 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
        with pytest.raises(NotImplementedError, match="MY"):
            TableauSampler(circuit)

    def test_mry_raises_not_implemented_error(self) -> None:
        circuit = stim.Circuit("MRY 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
        with pytest.raises(NotImplementedError, match="MRY"):
            TableauSampler(circuit)

    def test_measurement_with_flip_arg_does_not_raise(self) -> None:
        circuit = stim.Circuit("M(0.01) 0\nOBSERVABLE_INCLUDE(0) rec[-1]")
        TableauSampler(circuit, seed=0)


class TestUnsupportedTargets:

    @pytest.mark.parametrize(
        "label,text",
        [
            ("rec_controlled_gate", "M 0\nCX rec[-1] 1\nM 1"),
            ("sweep_controlled_gate", "CX sweep[0] 1\nM 1"),
            ("pauli_target_correlated_error", "E(0.5) X0 X1\nM 0 1"),
            ("inverted_measurement_target", "R 0\nM !0"),
            ("heralded_erase", "HERALDED_ERASE(0.1) 0\nM 0"),
        ],
    )
    def test_raises_not_implemented_on_non_plain_target(
        self, label: str, text: str
    ) -> None:
        with pytest.raises(NotImplementedError, match="not supported"):
            TableauSampler(stim.Circuit(text), seed=0)


class TestLostObservable:

    _CIRCUIT = """
        I_ERROR(1.0) 0
        MX 0
        OBSERVABLE_INCLUDE(0) rec[-1]
    """

    def test_zero_meas_lost_zeroes_lost_observable(self) -> None:
        s = TableauSampler(stim.Circuit(self._CIRCUIT), zero_meas_lost=True, seed=0)
        for _ in range(100):
            r = s.sample()
            assert r.meas_lost[0, 0], "the atom must be lost under I_ERROR(1.0)"
            assert not r.obs[0, 0]

    def test_raw_lost_measurement_randomizes_obs(self) -> None:
        s = TableauSampler(stim.Circuit(self._CIRCUIT), zero_meas_lost=False, seed=0)
        results = [int(s.sample().obs[0, 0]) for _ in range(200)]
        frac = sum(results) / len(results)
        assert 0.35 < frac < 0.65, f"expected an observable value rate near 0.5, got {frac}"

    def test_loss_outside_support_leaves_obs_deterministic(self) -> None:
        circuit = stim.Circuit("""
            I_ERROR(1.0) 0
            M 0 1
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        s = TableauSampler(circuit, zero_meas_lost=False, seed=0)
        for _ in range(50):
            r = s.sample()
            assert r.meas_lost[0, 0] and not r.meas_lost[0, 1]
            assert not r.obs[0, 0]

    def test_obs_tracks_logical_parity(self) -> None:
        for flip_qubit, expected in ((0, True), (1, False)):
            circuit = stim.Circuit(f"""
                R 0 1 2
                X_ERROR(1.0) {flip_qubit}
                CX 0 2 1 2
                M 2
                DETECTOR rec[-1]
                M 0 1
                OBSERVABLE_INCLUDE(0) rec[-2]
            """)
            s = TableauSampler(circuit, seed=0)
            for _ in range(20):
                assert bool(s.sample().obs[0, 0]) is expected


class TestZeroMeasLostDetectors:

    _OVERLAP_CIRCUIT = """
        R 0 1
        X_ERROR(1.0) 1
        I_ERROR(1.0) 0
        M 0 1
        DETECTOR rec[-2] rec[-1]
    """

    def test_lost_measurement_contributes_deterministic_zero(self) -> None:
        circuit = stim.Circuit("""
            R 0
            I_ERROR(1.0) 0
            M(0.5) 0
            DETECTOR rec[-1]
        """)
        s = TableauSampler(
            circuit, zero_meas_lost=True, seed=0
        )
        for _ in range(200):
            r = s.sample()
            assert r.det_dirty[0, 0], "detector with a lost dependency must be dirty"
            assert not r.det_values[0, 0], (
                "a lost measurement must read 0 despite measurement noise"
            )

    def test_a_dirty_detector_keeps_its_value(self) -> None:
        circuit = stim.Circuit(self._OVERLAP_CIRCUIT)
        s = TableauSampler(
            circuit, zero_meas_lost=True, seed=0
        )
        for _ in range(50):
            r = s.sample()
            assert r.det_values[0, 0] and r.det_dirty[0, 0], (
                "a dirty detector must keep its value"
            )


class TestAdditionalBehavioral:
    def test_explicit_reset_clears_loss_flag(self) -> None:
        circuit = stim.Circuit("""
            I_ERROR(1.0) 0
            R 0
            M 0
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        s = TableauSampler(circuit, seed=0)
        for _ in range(50):
            r = s.sample()
            assert not r.meas_lost[0, 0], "R 0 must clear the loss flag"

    @pytest.mark.slow
    def test_i_error_loss_rate_statistical(self) -> None:
        p_loss = 0.2
        circuit = stim.Circuit(
            f"I_ERROR({p_loss}) 0\nM 0\nOBSERVABLE_INCLUDE(0) rec[-1]"
        )
        s = TableauSampler(circuit, seed=0)
        n = 3000
        losses = sum(int(s.sample().meas_lost[0, 0]) for _ in range(n))
        assert abs(losses / n - p_loss) < 0.02, (
            f"I_ERROR({p_loss}) rate: expected ~{p_loss}, got {losses/n:.4f}"
        )


def _scale_circuit(
    n_data: int, p_dep: float = 0.001, p_loss: float = 0.001
) -> stim.Circuit:
    ancilla = n_data
    tgts = " ".join(str(i) for i in range(n_data))
    cx_pairs = " ".join(f"{i} {ancilla}" for i in range(n_data))
    obs = " ".join(f"rec[-{i + 1}]" for i in range(n_data))
    return stim.Circuit(f"""
        CX {cx_pairs}
        DEPOLARIZE1({p_dep}) {tgts} {ancilla}
        I_ERROR({p_loss}) {tgts} {ancilla}
        M {ancilla}
        R {ancilla}
        CX {cx_pairs}
        DEPOLARIZE1({p_dep}) {tgts} {ancilla}
        I_ERROR({p_loss}) {tgts} {ancilla}
        M {ancilla}
        DETECTOR rec[-1] rec[-2]
        M {tgts}
        OBSERVABLE_INCLUDE(0) {obs}
    """)


@pytest.mark.throughput
@pytest.mark.parametrize(
    "n_data,min_shots_per_sec",
    [
        (3, 3_000),
        (50, 300),
        (200, 50),
    ],
)
def test_throughput_parametrized(n_data: int, min_shots_per_sec: int) -> None:
    circ = _scale_circuit(n_data)
    s = TableauSampler(circ, seed=0)
    n_warmup, num_shots = 20, 500
    for _ in range(n_warmup):
        s.sample()
    t0 = time.perf_counter()
    for _ in range(num_shots):
        s.sample()
    elapsed = time.perf_counter() - t0
    throughput = num_shots / elapsed
    assert throughput >= min_shots_per_sec, (
        f"{n_data}-qubit circuit: {throughput:.0f} shots/sec < {min_shots_per_sec}"
    )


class TestSampleBatch(unittest.TestCase):
    def test_returns_simdata_with_correct_shapes(self) -> None:
        circ = _rep_circuit()
        s = TableauSampler(circ, seed=0)
        num_shots = 8
        sd = s.sample_batch(num_shots)
        self.assertIsInstance(sd, SimData)
        self.assertEqual(sd.obs.shape, (num_shots, circ.num_observables))
        self.assertEqual(sd.det_values.shape, (num_shots, circ.num_detectors))
        self.assertEqual(sd.meas_lost.shape, (num_shots, circ.num_measurements))
        self.assertEqual(sd.det_dirty.shape, (num_shots, circ.num_detectors))

    def test_empty_batch_returns_zero_rows(self) -> None:
        circ = _rep_circuit()
        sd = TableauSampler(circ, seed=0).sample_batch(0)
        self.assertEqual(len(sd), 0)
        self.assertEqual(sd.obs.shape, (0, circ.num_observables))
        self.assertEqual(sd.meas_lost.shape[0], 0)

    def test_rows_match_sequential_sample_under_fixed_seed(self) -> None:
        circ = _rep_circuit()
        num_shots = 16
        batch = TableauSampler(circ, seed=123).sample_batch(num_shots)
        looped = TableauSampler(circ, seed=123)
        for i in range(num_shots):
            sd = looped.sample()
            np.testing.assert_array_equal(batch.obs[i], sd.obs[0])
            np.testing.assert_array_equal(batch.det_values[i], sd.det_values[0])


_TOY_REFERENCE_CIRCUIT = """
R 0 1
X 0
TICK
M({p_meas}) 0
M 1
DETECTOR rec[-2]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]
"""
_TOY_DET_BASELINE = np.array([True, True])
_TOY_OBS_BASELINE = np.array([True])


def _toy_reference_circuit(p_meas: float, p_loss: float = 0.0) -> stim.Circuit:
    """Return a circuit whose reference record is nonzero; `p_loss` loses atom 0."""
    text = _TOY_REFERENCE_CIRCUIT.format(p_meas=p_meas)
    if p_loss > 0:
        text = text.replace("TICK\n", f"TICK\nI_ERROR({p_loss}) 0\n")
    return stim.Circuit(text)


class TestRecordConventionRaw:

    def test_default_tag_is_raw(self) -> None:
        data = TableauSampler(_toy_reference_circuit(0.0), seed=1).sample_batch(2)
        assert data.convention is RecordConvention.RAW
        assert TableauSampler(_toy_reference_circuit(0.0), seed=1).sample().convention is RecordConvention.RAW

    def test_noiseless_nonzero_reference_reads_the_baseline(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.0)
        data = TableauSampler(circuit, seed=1).sample_batch(64)
        assert (data.det_values == _TOY_DET_BASELINE).all()
        assert (data.obs == _TOY_OBS_BASELINE).all()

    def test_raw_rates_are_stim_events_shifted_by_the_baseline(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.25)
        n = 40_000
        raw = TableauSampler(circuit, seed=7).sample_batch(n)
        det, obs = circuit.compile_detector_sampler(seed=7).sample(
            n, separate_observables=True
        )
        tol = 0.02
        assert np.allclose(
            raw.det_values.mean(axis=0), (det ^ _TOY_DET_BASELINE).mean(axis=0), atol=tol
        )
        assert np.allclose(
            raw.obs.mean(axis=0), (obs ^ _TOY_OBS_BASELINE).mean(axis=0), atol=tol
        )

    def test_lost_measurement_reads_zero_so_its_detectors_read_zero(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.0, p_loss=1.0)
        data = TableauSampler(circuit, seed=3, zero_meas_lost=True).sample_batch(64)
        assert data.meas_lost[:, 0].all()
        assert data.det_dirty.all()
        assert not data.det_values.any()
        assert not data.obs.any()

    def test_lost_measurement_is_random_without_zero_meas_lost(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.0, p_loss=1.0)
        data = TableauSampler(circuit, seed=3, zero_meas_lost=False).sample_batch(400)
        frac = data.det_values[:, 0].mean()
        assert 0.35 < frac < 0.65


class TestRecordConventionFlip:

    def test_tag_is_flip(self) -> None:
        s = TableauSampler(
            _toy_reference_circuit(0.0), seed=1, convention=RecordConvention.FLIP
        )
        assert s.sample().convention is RecordConvention.FLIP
        assert s.sample_batch(3).convention is RecordConvention.FLIP
        assert s.sample_batch(0).convention is RecordConvention.FLIP

    def test_accepts_the_string_spelling(self) -> None:
        s = TableauSampler(_toy_reference_circuit(0.0), seed=1, convention="flip")
        assert s.sample().convention is RecordConvention.FLIP

    def test_refuses_unknown_convention(self) -> None:
        with pytest.raises(ValueError):
            TableauSampler(_toy_reference_circuit(0.0), seed=1, convention="events")

    def test_noiseless_nonzero_reference_circuit_reports_no_events(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.0)
        data = TableauSampler(
            circuit, seed=1, convention=RecordConvention.FLIP
        ).sample_batch(64)
        assert not data.det_values.any()
        assert not data.obs.any()

    def test_event_rates_match_stim_detector_sampler(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.25)
        n = 40_000
        flip = TableauSampler(
            circuit, seed=7, convention=RecordConvention.FLIP
        ).sample_batch(n)
        det, obs = circuit.compile_detector_sampler(seed=7).sample(
            n, separate_observables=True
        )
        tol = 0.02
        assert np.allclose(flip.det_values.mean(axis=0), det.mean(axis=0), atol=tol)
        assert np.allclose(flip.obs.mean(axis=0), obs.mean(axis=0), atol=tol)

    def test_lost_measurement_with_reference_one_contributes_no_event(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.0, p_loss=1.0)
        data = TableauSampler(
            circuit, seed=3, zero_meas_lost=True, convention=RecordConvention.FLIP
        ).sample_batch(64)
        assert data.meas_lost[:, 0].all()
        assert not data.det_values.any()
        assert not data.obs.any()


class TestRecordConventionRelation:

    def test_lossless_shots_differ_by_exactly_the_baseline(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.3)
        raw = TableauSampler(circuit, seed=5).sample_batch(256)
        flip = TableauSampler(
            circuit, seed=5, convention=RecordConvention.FLIP
        ).sample_batch(256)
        np.testing.assert_array_equal(raw.det_values, flip.det_values ^ _TOY_DET_BASELINE)
        np.testing.assert_array_equal(raw.obs, flip.obs ^ _TOY_OBS_BASELINE)

    def test_lossy_flip_is_not_raw_xor_baseline_on_lost_entries(self) -> None:
        circuit = _toy_reference_circuit(p_meas=0.0, p_loss=1.0)
        raw = TableauSampler(circuit, seed=5).sample_batch(16)
        flip = TableauSampler(
            circuit, seed=5, convention=RecordConvention.FLIP
        ).sample_batch(16)
        assert not raw.det_values.any() and not flip.det_values.any()
        assert (raw.det_values ^ _TOY_DET_BASELINE != flip.det_values).all()


_HALF_LOST_PAIR_CIRCUIT = """
R 0 1
I_ERROR(1.0) 0
TICK
CX 0 1
DEPOLARIZE2({p}) 0 1
TICK
M 0 1
DETECTOR rec[-1]
"""


def _half_lost_pair_circuit(p: float) -> stim.Circuit:
    return stim.Circuit(_HALF_LOST_PAIR_CIRCUIT.format(p=p))


_PC2_ARGS = (0.1, 0, 0, 0.2, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.05)
_PC2_FLIP_FIRST = 0.2
_PC2_FLIP_SECOND = 0.1


def _pc2_half_lost_circuit(operands: str) -> stim.Circuit:
    """Return the half-lost pair circuit with `PAULI_CHANNEL_2` on `operands`."""
    args = ",".join(f"{a:.17g}" for a in _PC2_ARGS)
    return stim.Circuit(
        _HALF_LOST_PAIR_CIRCUIT.format(p=0.0).replace(
            "DEPOLARIZE2(0.0) 0 1", f"PAULI_CHANNEL_2({args}) {operands}"
        )
    )


class TestCancelPauliErrors:

    N = 50_000

    def test_cancel_leaves_the_survivor_error_free(self) -> None:
        data = TableauSampler(
            _half_lost_pair_circuit(0.75), seed=1, loss_cancel_pauli=True
        ).sample_batch(200)
        assert not data.det_values.any()

    def test_default_pulses_the_survivor(self) -> None:
        data = TableauSampler(_half_lost_pair_circuit(0.75), seed=1).sample_batch(200)
        assert data.det_values.any()

    def test_survivor_gets_the_depolarize2_marginal(self) -> None:
        p = 0.75
        data = TableauSampler(
            _half_lost_pair_circuit(p), seed=1, loss_cancel_pauli=False
        ).sample_batch(self.N)
        assert abs(float(data.det_values[:, 0].mean()) - 8 * p / 15) < 0.01

    def test_as_is_emission_matches_an_explicit_marginal_on_the_survivor(self) -> None:
        p = 0.75
        marginal = stim.Circuit(
            _HALF_LOST_PAIR_CIRCUIT.format(p=p).replace(
                f"DEPOLARIZE2({p}) 0 1", f"DEPOLARIZE1({0.8 * p:.17g}) 1"
            )
        )
        as_is = TableauSampler(
            _half_lost_pair_circuit(p), seed=7
        ).sample_batch(self.N)
        explicit = TableauSampler(marginal, seed=9).sample_batch(self.N)
        assert abs(
            float(as_is.det_values[:, 0].mean())
            - float(explicit.det_values[:, 0].mean())
        ) < 0.01

    def test_survivor_gets_the_pauli_channel_2_marginal(self) -> None:
        data = TableauSampler(
            _pc2_half_lost_circuit("0 1"), seed=1
        ).sample_batch(self.N)
        assert abs(float(data.det_values[:, 0].mean()) - _PC2_FLIP_SECOND) < 0.01

    def test_pauli_channel_2_marginal_follows_the_operand_position(self) -> None:
        data = TableauSampler(
            _pc2_half_lost_circuit("1 0"), seed=1
        ).sample_batch(self.N)
        assert abs(float(data.det_values[:, 0].mean()) - _PC2_FLIP_FIRST) < 0.01

    def test_fully_lost_pair_emits_nothing(self) -> None:
        circuit = stim.Circuit("""
            R 0 1
            I_ERROR(1.0) 0 1
            TICK
            CX 0 1
            DEPOLARIZE2(0.75) 0 1
            TICK
            MR 0 1
            M 0 1
            DETECTOR rec[-1]
            DETECTOR rec[-2]
        """)
        for loss_cancel_pauli in (False, True):
            sampler = TableauSampler(
                circuit, seed=1, loss_cancel_pauli=loss_cancel_pauli
            )
            for _ in range(20):
                text, _, _ = sampler._write()
                assert "DEPOLARIZE" not in text
                assert "CX" not in text

    def test_intact_pair_is_unchanged(self) -> None:
        circuit = stim.Circuit(_HALF_LOST_PAIR_CIRCUIT.format(p=0.75).replace("I_ERROR(1.0)", "I_ERROR(0.0)"))
        off = TableauSampler(circuit, seed=5, loss_cancel_pauli=False).sample_batch(4000)
        on = TableauSampler(circuit, seed=5, loss_cancel_pauli=True).sample_batch(4000)
        assert abs(float(on.det_values.mean()) - float(off.det_values.mean())) < 0.03


class TestBookkeepingEdgeCases:
    def test_dirty_detector_with_256_lost_measurements_is_reported_dirty(self) -> None:
        n = 256
        qubits = " ".join(map(str, range(n)))
        recs = " ".join(f"rec[-{k}]" for k in range(1, n + 1))
        circuit = stim.Circuit(
            f"R {qubits}\nI_ERROR(1.0) {qubits}\nTICK\nM {qubits}\nDETECTOR {recs}"
        )
        data = TableauSampler(circuit, seed=3).sample()
        assert data.meas_lost.all()
        assert data.det_dirty[0, 0]

    def test_measurement_free_circuit_samples(self) -> None:
        data = TableauSampler(stim.Circuit("R 0\nTICK\nH 0"), seed=3).sample()
        assert data.meas_lost.shape == (1, 0)
        assert data.det_values.shape == (1, 0)
