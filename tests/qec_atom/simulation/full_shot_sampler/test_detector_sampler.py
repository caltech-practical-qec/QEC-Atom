"""Tests for `DetectorSampler`."""

from __future__ import annotations

import unittest

import numpy as np
import stim

from qec_atom.data.data_classes import RecordConvention, SimData
from qec_atom.simulation import DetectorSampler, TableauSampler


def _noisy_circuit(p_dep: float = 0.02, p_meas: float = 0.0) -> stim.Circuit:
    """Two rounds of a `Z0 Z1` check on ancilla 2, one detector, observable `Z0 Z1`."""
    return stim.Circuit(f"""
        CX 0 2 1 2
        DEPOLARIZE2({p_dep}) 0 2 1 2
        M({p_meas}) 2
        DEPOLARIZE1({p_dep}) 0 1
        R 2
        CX 0 2 1 2
        DEPOLARIZE2({p_dep}) 0 2 1 2
        M({p_meas}) 2
        DETECTOR rec[-1] rec[-2]
        M({p_meas}) 0 1
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    """)


def _noiseless_circuit() -> stim.Circuit:
    return _noisy_circuit(p_dep=0.0, p_meas=0.0)


def _loss_circuit() -> stim.Circuit:
    return stim.Circuit("""
        CX 0 2 1 2
        I_ERROR(0.01) 0 1 2
        M 2
        R 2
        CX 0 2 1 2
        M 2
        DETECTOR rec[-1] rec[-2]
        M 0 1
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    """)


class TestConstruction(unittest.TestCase):
    def test_refuses_non_circuit(self) -> None:
        with self.assertRaises(TypeError):
            DetectorSampler(42)  # type: ignore[arg-type]

    def test_the_options_are_keyword_only(self) -> None:
        with self.assertRaises(TypeError):
            DetectorSampler(_noisy_circuit(), 42)  # type: ignore[misc]

    def test_refuses_single_qubit_loss(self) -> None:
        with self.assertRaises(ValueError):
            DetectorSampler(_loss_circuit())

    def test_refuses_two_qubit_loss_inside_repeat(self) -> None:
        circ = stim.Circuit("""
            REPEAT 2 {
                CX 0 1
                II_ERROR(0.01) 0 1
                M 0 1
            }
        """)
        with self.assertRaises(ValueError):
            DetectorSampler(circ)


class TestOutputShape(unittest.TestCase):
    def setUp(self) -> None:
        self.circuit = _noisy_circuit(p_meas=0.05)
        self.sampler = DetectorSampler(self.circuit, seed=0)

    def test_sample_returns_simdata(self) -> None:
        self.assertIsInstance(self.sampler.sample(), SimData)

    def test_sample_shapes(self) -> None:
        r = self.sampler.sample()
        self.assertEqual(r.obs.shape, (1, self.circuit.num_observables))
        self.assertEqual(r.det_values.shape, (1, self.circuit.num_detectors))

    def test_sample_loss_fields_are_none(self) -> None:
        for _ in range(20):
            r = self.sampler.sample()
            self.assertIsNone(r.meas_lost)
            self.assertIsNone(r.det_dirty)

    def test_sample_batch_returns_simdata(self) -> None:
        num_shots = 32
        sd = self.sampler.sample_batch(num_shots)
        self.assertIsInstance(sd, SimData)
        self.assertEqual(sd.obs.shape, (num_shots, self.circuit.num_observables))
        self.assertEqual(sd.det_values.shape, (num_shots, self.circuit.num_detectors))
        self.assertEqual(len(sd), num_shots)
        self.assertIsNone(sd.meas_lost)
        self.assertIsNone(sd.det_dirty)
        for arr in (sd.obs, sd.det_values):
            self.assertEqual(arr.dtype, bool)

    def test_zero_observable_circuit(self) -> None:
        circ = stim.Circuit("M(0.1) 0\nDETECTOR rec[-1]")
        sd = DetectorSampler(circ, seed=0).sample_batch(5)
        self.assertEqual(sd.obs.shape, (5, 0))


class TestStatisticalConsistencyNoLoss(unittest.TestCase):
    """Per-detector and per-observable rates agree with `TableauSampler`."""

    def test_detector_and_observable_rates_match(self) -> None:
        circuit = _noisy_circuit(p_dep=0.03, p_meas=0.1)
        num_shots = 20_000
        d = DetectorSampler(circuit, seed=1).sample_batch(num_shots)
        t = TableauSampler(circuit, seed=2).sample_batch(num_shots)
        np.testing.assert_allclose(
            d.det_values.mean(axis=0), t.det_values.mean(axis=0), atol=0.03
        )
        np.testing.assert_allclose(d.obs.mean(axis=0), t.obs.mean(axis=0), atol=0.03)


class TestSharedFinalReadout(unittest.TestCase):
    """Measurement noise on the final data readout flips both `obs` and `det_values`."""

    def test_readout_noise_reaches_obs_and_detectors(self) -> None:
        circuit = stim.Circuit("""
            CX 0 2 1 2
            M 2
            R 2
            CX 0 2 1 2
            M 2
            DETECTOR rec[-1] rec[-2]
            M(0.3) 0 1
            DETECTOR rec[-1] rec[-2] rec[-3]
            OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
        """)
        d = DetectorSampler(circuit, seed=3).sample_batch(256)
        self.assertTrue(d.obs.any())
        self.assertFalse(d.det_values[:, 0].any())
        np.testing.assert_array_equal(d.det_values[:, 1], d.obs[:, 0])


class TestDeterministicConsistencyNoNoise(unittest.TestCase):
    def test_obs_deterministic_and_detectors_silent(self) -> None:
        circuit = _noiseless_circuit()
        d = DetectorSampler(circuit, seed=0).sample_batch(64)
        self.assertFalse(np.any(d.obs))
        self.assertFalse(np.any(d.det_values))

    def test_flip_matches_stim_detector_sampler_exactly(self) -> None:
        circuit = _noisy_circuit(p_dep=0.05, p_meas=0.1)
        det, obs = circuit.compile_detector_sampler(seed=7).sample(
            16, separate_observables=True
        )
        d = DetectorSampler(
            circuit, seed=7, convention=RecordConvention.FLIP
        ).sample_batch(16)
        np.testing.assert_array_equal(d.det_values, det)
        np.testing.assert_array_equal(d.obs, obs)

    def test_raw_equals_stim_on_a_zero_reference_circuit(self) -> None:
        circuit = _noisy_circuit(p_dep=0.05, p_meas=0.1)
        det, obs = circuit.compile_detector_sampler(seed=7).sample(
            16, separate_observables=True
        )
        d = DetectorSampler(circuit, seed=7).sample_batch(16)
        np.testing.assert_array_equal(d.det_values, det)
        np.testing.assert_array_equal(d.obs, obs)

    def test_matches_tableau_sampler(self) -> None:
        circuit = _noiseless_circuit()
        d = DetectorSampler(circuit, seed=0).sample_batch(8)
        t = TableauSampler(circuit, seed=0).sample_batch(8)
        np.testing.assert_array_equal(d.obs, t.obs)
        np.testing.assert_array_equal(d.det_values, t.det_values)


_NONZERO_REFERENCE_CIRCUIT = """
R 0 1
X 0
M({p_meas}) 0
M 1
DETECTOR rec[-2]
DETECTOR rec[-2] rec[-1]
OBSERVABLE_INCLUDE(0) rec[-2]
"""
#: Baseline of `_NONZERO_REFERENCE_CIRCUIT`: qubit 0 is flipped to 1, so its detectors
#: and the observable read 1 without noise.
_DET_BASELINE = np.array([True, True])
_OBS_BASELINE = np.array([True])


def _nonzero_reference_circuit(p_meas: float) -> stim.Circuit:
    return stim.Circuit(_NONZERO_REFERENCE_CIRCUIT.format(p_meas=p_meas))


class TestRecordConvention(unittest.TestCase):
    """RAW and FLIP on a circuit whose reference record is nonzero."""

    def test_default_tag_is_raw(self) -> None:
        s = DetectorSampler(_noiseless_circuit(), seed=0)
        self.assertIs(s.sample().convention, RecordConvention.RAW)
        self.assertIs(s.sample_batch(2).convention, RecordConvention.RAW)

    def test_flip_tag(self) -> None:
        s = DetectorSampler(_noiseless_circuit(), seed=0, convention="flip")
        self.assertIs(s.sample().convention, RecordConvention.FLIP)
        self.assertIs(s.sample_batch(2).convention, RecordConvention.FLIP)

    def test_refuses_unknown_convention(self) -> None:
        with self.assertRaises(ValueError):
            DetectorSampler(_noiseless_circuit(), seed=0, convention="events")

    def test_raw_noiseless_reads_the_baseline(self) -> None:
        d = DetectorSampler(_nonzero_reference_circuit(0.0), seed=0).sample_batch(32)
        self.assertTrue((d.det_values == _DET_BASELINE).all())
        self.assertTrue((d.obs == _OBS_BASELINE).all())

    def test_flip_noiseless_is_silent(self) -> None:
        d = DetectorSampler(
            _nonzero_reference_circuit(0.0), seed=0, convention=RecordConvention.FLIP
        ).sample_batch(32)
        self.assertFalse(d.det_values.any())
        self.assertFalse(d.obs.any())

    def test_raw_is_stim_event_xor_baseline_shot_by_shot(self) -> None:
        circuit = _nonzero_reference_circuit(0.3)
        det, obs = circuit.compile_detector_sampler(seed=9).sample(
            64, separate_observables=True
        )
        d = DetectorSampler(circuit, seed=9).sample_batch(64)
        np.testing.assert_array_equal(d.det_values, det ^ _DET_BASELINE)
        np.testing.assert_array_equal(d.obs, obs ^ _OBS_BASELINE)

    def test_raw_agrees_with_tableau_raw_on_nonzero_reference(self) -> None:
        circuit = _nonzero_reference_circuit(0.0)
        d = DetectorSampler(circuit, seed=0).sample_batch(8)
        t = TableauSampler(circuit, seed=0).sample_batch(8)
        np.testing.assert_array_equal(d.det_values, t.det_values)
        np.testing.assert_array_equal(d.obs, t.obs)


if __name__ == "__main__":
    unittest.main()
