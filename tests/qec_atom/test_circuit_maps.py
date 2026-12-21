"""Tests for `circuit_maps`."""

from __future__ import annotations

import numpy as np
import pytest
import stim

from qec_atom.circuit_maps import (
    relabel_swaps,
    build_m2d_matrix,
    build_obs_supp_matrix,
    detector_coordinates,
    detector_rounds,
    has_loss_instructions,
    position_rounds,
    strip_loss_instructions,
    baseline_parities,
)


def _toy_circuit() -> stim.Circuit:
    return stim.Circuit("""
        CX 0 2 1 2
        M(0.1) 2
        R 2
        CX 0 2 1 2
        M(0.2) 2
        DETECTOR rec[-1] rec[-2]
        M(0.3) 0 1
        OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
    """)


def _surface_code() -> stim.Circuit:
    return stim.Circuit.generated(
        "surface_code:rotated_memory_z",
        distance=5,
        rounds=5,
        after_clifford_depolarization=0.01,
        before_measure_flip_probability=0.01,
    )


def _dense_m2d_and_obs_supp(circuit: stim.Circuit) -> tuple[np.ndarray, np.ndarray]:
    """
    Return dense `D` and `O` from stim's `compile_m2d_converter` applied to the
    identity, the reference implementation for both builders.
    """
    eye = np.eye(circuit.num_measurements, dtype=np.bool_)
    det, obs = circuit.compile_m2d_converter().convert(
        measurements=eye, separate_observables=True
    )
    return np.asarray(det, dtype=np.uint8).T, np.asarray(obs, dtype=np.uint8).T


class TestBuildM2DMatrix:
    """
    Tests for `build_m2d_matrix`.
    """

    def test_shape(self) -> None:
        circ = _toy_circuit()
        m2d = build_m2d_matrix(circ)
        assert m2d.shape == (circ.num_detectors, circ.num_measurements)
        assert m2d.dtype == np.uint8

    def test_matches_dense_on_toy_circuit(self) -> None:
        circ = _toy_circuit()
        np.testing.assert_array_equal(
            build_m2d_matrix(circ).toarray(),
            _dense_m2d_and_obs_supp(circ)[0],
        )

    def test_matches_dense_on_surface_code(self) -> None:
        circ = _surface_code()
        np.testing.assert_array_equal(
            build_m2d_matrix(circ).toarray(),
            _dense_m2d_and_obs_supp(circ)[0],
        )

    def test_repeat_blocks_are_flattened(self) -> None:
        circ = stim.Circuit("""
            REPEAT 3 {
                M 0
                DETECTOR rec[-1]
            }
        """)
        m2d = build_m2d_matrix(circ).toarray()
        np.testing.assert_array_equal(m2d, np.eye(3, dtype=np.uint8))


class TestMeasurementCounting:
    """
    Product measurements (`MPP`, `MXX`) advance the measurement count like stim.
    """

    _CIRCUIT = """
        R 0 1 2
        MPP X0*X1 Z2
        MXX 0 1
        M 0 1 2
        DETECTOR rec[-1]
        DETECTOR rec[-4]
        OBSERVABLE_INCLUDE(0) rec[-6]
    """

    def test_detector_matrix_matches_stim_on_product_measurements(self) -> None:
        circ = stim.Circuit(self._CIRCUIT)
        np.testing.assert_array_equal(
            build_m2d_matrix(circ).toarray(),
            _dense_m2d_and_obs_supp(circ)[0],
        )

    def test_observable_matrix_matches_stim_on_product_measurements(self) -> None:
        circ = stim.Circuit(self._CIRCUIT)
        np.testing.assert_array_equal(
            build_obs_supp_matrix(circ).toarray(),
            _dense_m2d_and_obs_supp(circ)[1],
        )


class TestBuildObsSuppMatrix:
    """
    Tests for `build_obs_supp_matrix`.
    """

    def test_shape_and_toy_values(self) -> None:
        circ = _toy_circuit()
        m2d = build_obs_supp_matrix(circ)
        assert m2d.shape == (1, circ.num_measurements)
        np.testing.assert_array_equal(m2d.toarray(), [[0, 0, 1, 1]])

    def test_matches_dense_on_surface_code(self) -> None:
        circ = _surface_code()
        np.testing.assert_array_equal(
            build_obs_supp_matrix(circ).toarray(),
            _dense_m2d_and_obs_supp(circ)[1],
        )

    def test_two_layer_circuit_points_at_noiseless_layer(self) -> None:
        """
        Record offsets resolve against the measurements before each annotation.
        """
        circ = stim.Circuit("""
            M(0.1) 0 1
            TICK
            M 0 1
            DETECTOR rec[-3]
            OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
        """)
        np.testing.assert_array_equal(
            build_obs_supp_matrix(circ).toarray(), [[0, 0, 1, 1]]
        )
        np.testing.assert_array_equal(
            build_m2d_matrix(circ).toarray(), [[0, 1, 0, 0]]
        )

    def test_multiple_includes_accumulate_and_duplicates_cancel(self) -> None:
        circ = stim.Circuit("""
            M 0 1 2
            OBSERVABLE_INCLUDE(0) rec[-3]
            OBSERVABLE_INCLUDE(0) rec[-2] rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        np.testing.assert_array_equal(
            build_obs_supp_matrix(circ).toarray(), [[1, 1, 0]]
        )

    def test_observable_indices_out_of_order(self) -> None:
        circ = stim.Circuit("""
            M 0 1
            OBSERVABLE_INCLUDE(1) rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-2]
        """)
        np.testing.assert_array_equal(
            build_obs_supp_matrix(circ).toarray(), [[1, 0], [0, 1]]
        )

    def test_empty_observable_raises(self) -> None:
        circ = stim.Circuit("""
            M 0 1
            OBSERVABLE_INCLUDE(2) rec[-1]
        """)
        with pytest.raises(ValueError, match="empty support"):
            build_obs_supp_matrix(circ)

    def test_pauli_target_raises(self) -> None:
        circ = stim.Circuit("""
            M 0
            OBSERVABLE_INCLUDE(0) rec[-1] X1
        """)
        with pytest.raises(ValueError, match="non-record"):
            build_obs_supp_matrix(circ)

    def test_no_observables_gives_empty_matrix(self) -> None:
        circ = stim.Circuit("M 0 1\nDETECTOR rec[-1]")
        m2d = build_obs_supp_matrix(circ)
        assert m2d.shape == (0, 2)


class TestHasLossInstructions:
    """
    Tests for `has_loss_instructions`.
    """

    def test_top_level_loss(self) -> None:
        assert has_loss_instructions(stim.Circuit("I_ERROR(0.1) 0\nM 0"))

    def test_loss_inside_repeat(self) -> None:
        circ = stim.Circuit("REPEAT 2 {\nII_ERROR(0.1) 0 1\nM 0\n}")
        assert has_loss_instructions(circ)

    def test_no_loss(self) -> None:
        assert not has_loss_instructions(stim.Circuit("DEPOLARIZE1(0.1) 0\nM(0.01) 0"))


class TestStripLossInstructions:
    """
    Tests for `strip_loss_instructions`.
    """

    def test_drops_loss_inside_repeat_and_flattens(self) -> None:
        circ = stim.Circuit("REPEAT 2 {\nII_ERROR(0.1) 0 1\nX_ERROR(0.2) 0\nM 0\n}")
        expected = stim.Circuit("X_ERROR(0.2) 0\nM 0\nX_ERROR(0.2) 0\nM 0")
        assert strip_loss_instructions(circ) == expected

    def test_stripped_circuit_is_lossless(self) -> None:
        circ = stim.Circuit("I_ERROR(0.1) 0\nDEPOLARIZE1(0.1) 0\nM 0")
        assert not has_loss_instructions(strip_loss_instructions(circ))


class TestReferenceParities:
    """
    Tests for `baseline_parities`.
    """

    def test_zero_reference_gives_zero_baselines(self) -> None:
        circuit = stim.Circuit("""
            R 0 1
            M 0 1
            DETECTOR rec[-2]
            DETECTOR rec[-2] rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-1]
        """)
        det, obs = baseline_parities(circuit)
        assert det.dtype == bool and obs.dtype == bool
        assert det.shape == (2,) and obs.shape == (1,)
        assert not det.any() and not obs.any()

    def test_deterministic_x_shifts_the_baseline(self) -> None:
        circuit = stim.Circuit("""
            R 0 1
            X 0
            M(0.3) 0
            M 1
            DETECTOR rec[-2]
            DETECTOR rec[-2] rec[-1]
            DETECTOR rec[-1]
            OBSERVABLE_INCLUDE(0) rec[-2]
            OBSERVABLE_INCLUDE(1) rec[-1]
        """)
        det, obs = baseline_parities(circuit)
        np.testing.assert_array_equal(det, [True, True, False])
        np.testing.assert_array_equal(obs, [True, False])

    def test_ignores_noise_channels(self) -> None:
        circuit = stim.Circuit("""
            R 0
            X_ERROR(1) 0
            M 0
            DETECTOR rec[-1]
        """)
        det, _ = baseline_parities(circuit)
        assert not det.any()

    def test_circuit_without_observables(self) -> None:
        circuit = stim.Circuit("R 0\nX 0\nM 0\nDETECTOR rec[-1]")
        det, obs = baseline_parities(circuit)
        np.testing.assert_array_equal(det, [True])
        assert obs.shape == (0,)


def test_relabel_swaps_relabels_every_later_target_and_keeps_positions() -> None:
    circuit = stim.Circuit("R 0 1 2\nSWAP 0 2\nH 0\nSWAP 0 1\nCX 0 2\nM 0 1 2")
    relabeled = relabel_swaps(circuit)
    assert str(relabeled) == str(
        stim.Circuit("R 0 1 2\nTICK\nH 2\nTICK\nCX 1 0\nM 1 2 0")
    )
    assert len(relabeled) == len(circuit.flattened())


def test_relabel_swaps_leaves_a_swap_free_circuit_unchanged() -> None:
    circuit = stim.Circuit("R 0 1\nREPEAT 2 {\nCX 0 1\nTICK\n}\nM 0 1\nDETECTOR rec[-1]")
    assert relabel_swaps(circuit) == circuit.flattened()


def test_relabel_swaps_keeps_a_measurement_record_equivalent() -> None:
    circuit = stim.Circuit("X 0\nSWAP 0 1\nM 0 1\nDETECTOR rec[-1]")
    relabeled = relabel_swaps(circuit)
    assert circuit.reference_sample().tolist() == [False, True]
    assert relabeled.reference_sample().tolist() == [False, True]


def test_relabel_swaps_keeps_tags_so_no_neighbours_fuse() -> None:
    # Dropping the tag would fuse the two I_ERROR into one and shift every later
    # flat position by one.
    circuit = stim.Circuit("R 0 1\nI_ERROR[loss](0.1) 0\nI_ERROR(0.1) 1\nM 0 1")
    relabeled = relabel_swaps(circuit)
    assert len(relabeled) == len(circuit.flattened())
    assert str(relabeled) == str(circuit.flattened())


def test_relabel_swaps_relabels_pauli_targets() -> None:
    circuit = stim.Circuit(
        "SWAP 0 1\nSWAP 1 2\nH 0\nMPP X0*Z1\nE(0.1) X0 Y1\nMPP !Z0"
    )
    relabeled = relabel_swaps(circuit)
    assert str(relabeled) == str(
        stim.Circuit("TICK\nH 1\nMPP X1*Z2\nE(0.1) X1 Y2\nMPP !Z1")
    )
    assert len(relabeled) == len(circuit.flattened())


def test_relabel_swaps_keeps_an_mpp_record_equivalent() -> None:
    circuit = stim.Circuit("R 0 1\nX 0\nSWAP 0 1\nMPP Z0\nDETECTOR rec[-1]")
    relabeled = relabel_swaps(circuit)
    assert circuit.reference_sample().tolist() == [False]
    assert relabeled.reference_sample().tolist() == [False]


def _two_round_circuit() -> stim.Circuit:
    """Detector rounds 0, 1, 1 at flat positions 2, 4, 5; an observable trails them."""
    return stim.Circuit("""
        R 0 1
        M 0
        DETECTOR(0, 0, 0, 0) rec[-1]
        M 1
        DETECTOR(0, 0, 1, 0) rec[-1]
        DETECTOR(1, 0, 1, 1) rec[-2]
        M 0
        OBSERVABLE_INCLUDE(0) rec[-1]
    """)


def test_position_rounds_give_the_round_of_the_next_detector() -> None:
    circuit = _two_round_circuit()
    rounds = position_rounds(circuit, detector_rounds(circuit))
    assert rounds.dtype == np.int64
    assert rounds.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_position_rounds_end_one_past_the_last_instruction() -> None:
    circuit = stim.Circuit("""
        R 0
        REPEAT 3 {
            M 0
            DETECTOR(0, 0, 0, 0) rec[-1]
            SHIFT_COORDS(0, 0, 1)
        }
        M 0
    """)
    rounds = position_rounds(circuit, detector_rounds(circuit))
    assert rounds.shape == (len(circuit.flattened()) + 1,)
    assert rounds[-1] == 3
    assert rounds[-2] == 3


def test_position_rounds_refuse_decreasing_rounds() -> None:
    circuit = stim.Circuit("""
        M 0
        DETECTOR(0, 0, 1, 0) rec[-1]
        M 1
        DETECTOR(0, 0, 0, 0) rec[-1]
    """)
    with pytest.raises(ValueError, match="do not increase monotonically"):
        position_rounds(circuit, detector_rounds(circuit))


def test_detector_coordinates_are_x_y_round_and_type() -> None:
    circuit = _two_round_circuit()
    coords = detector_coordinates(circuit)
    assert coords.dtype == np.float64
    assert coords.tolist() == [[0, 0, 0, 0], [0, 0, 1, 0], [1, 0, 1, 1]]
    assert detector_rounds(circuit).tolist() == [0, 1, 1]


@pytest.mark.parametrize(
    "detector",
    [
        "DETECTOR rec[-1]",
        "DETECTOR(0, 0, 1) rec[-1]",
        "DETECTOR(0, 0, 1, 0, 0) rec[-1]",
        "DETECTOR(0, 0, 1.5, 0) rec[-1]",
        "DETECTOR(0, 0, 1, 2) rec[-1]",
    ],
    ids=["none", "three", "five", "fractional_round", "type_two"],
)
def test_detector_coordinates_refuse_anything_but_x_y_round_and_type(
    detector: str,
) -> None:
    circuit = stim.Circuit("M 0\n" + detector)
    with pytest.raises(ValueError, match="detector 0"):
        detector_coordinates(circuit)
    with pytest.raises(ValueError, match="detector 0"):
        detector_rounds(circuit)
