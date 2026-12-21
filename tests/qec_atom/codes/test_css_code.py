"""
Tests for `CSSCode`: construction, shape checks, validation, supports, save and load.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from qec_atom.codes import CSSCode, gf2, rotated_surface_code
from ..memory_params import memory_params

HAMMING = np.array(
    [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]],
    dtype=bool,
)


def _steane() -> CSSCode:
    """
    Steane code from the Hamming matrix, with default coordinates and schedules.
    """
    return CSSCode.from_check_matrices(HAMMING, HAMMING, name="steane")


def test_from_check_matrices_shapes_and_defaults() -> None:
    code = _steane()
    assert (code.n, code.k, code.mx, code.mz) == (7, 1, 3, 3)
    assert code.lx.dtype == np.bool_ and code.lz.dtype == np.bool_
    assert code.qubit_coords.shape == (7, 2)
    assert code.x_ancilla_coords.shape == (3, 2)
    assert code.z_ancilla_coords.shape == (3, 2)
    assert len(code.x_schedule) == 3 and len(code.z_schedule) == 3
    assert not code.interleaved
    assert code.name == "steane"
    code.validate()


def test_from_check_matrices_accepts_int_input() -> None:
    code = CSSCode.from_check_matrices(HAMMING.astype(int), HAMMING.astype(int))
    assert code.hx.dtype == np.bool_


def test_from_check_matrices_refuses_column_mismatch() -> None:
    with pytest.raises(ValueError, match="columns"):
        CSSCode.from_check_matrices(HAMMING, HAMMING[:, :6])


def test_from_check_matrices_refuses_non_commuting_checks() -> None:
    h = np.array([[1, 0, 0]], dtype=bool)
    with pytest.raises(ValueError, match="CSS"):
        CSSCode.from_check_matrices(h, h)


def test_from_check_matrices_requires_both_logicals() -> None:
    with pytest.raises(ValueError, match="both"):
        CSSCode.from_check_matrices(HAMMING, HAMMING, lx=np.ones((1, 7), dtype=bool))


def test_post_init_refuses_non_bool_matrices() -> None:
    code = _steane()
    with pytest.raises(ValueError, match="bool"):
        dataclasses.replace(code, hx=code.hx.astype(np.uint8))


def test_post_init_refuses_wrong_coordinate_shape() -> None:
    code = _steane()
    with pytest.raises(ValueError, match="qubit_coords"):
        dataclasses.replace(code, qubit_coords=code.qubit_coords[:3])


def test_post_init_refuses_wrong_schedule_length() -> None:
    code = _steane()
    with pytest.raises(ValueError, match="x_schedule"):
        dataclasses.replace(code, x_schedule=code.x_schedule[:2])


def test_validate_detects_bad_logical() -> None:
    code = dataclasses.replace(_steane(), lx=np.zeros((1, 7), dtype=bool))
    with pytest.raises(ValueError, match="lx"):
        code.validate()


def test_validate_detects_a_missing_logical_pair() -> None:
    code = _steane()
    dropped = dataclasses.replace(code, lx=code.lx[:0], lz=code.lz[:0])
    with pytest.raises(ValueError, match="0 rows but n - rank"):
        dropped.validate()


def test_validate_detects_lx_anticommuting_with_hz() -> None:
    code = _steane()
    v = np.zeros(7, dtype=bool)
    v[[0, 1]] = True  # outside ker(hz), even overlap with lz
    assert gf2.matmul(HAMMING, v[:, None]).any()
    assert not gf2.matmul(code.lz, v[:, None]).any()
    with pytest.raises(ValueError, match="lx does not commute with hz"):
        dataclasses.replace(code, lx=code.lx ^ v).validate()


def test_from_check_matrices_reduces_entries_mod_2() -> None:
    code = CSSCode.from_check_matrices(HAMMING * 3 + 2, HAMMING.astype(int) + 4)
    np.testing.assert_array_equal(code.hx, HAMMING)
    np.testing.assert_array_equal(code.hz, HAMMING)


def test_validate_detects_schedule_missing_qubit() -> None:
    code = _steane()
    broken = list(code.x_schedule)
    broken[0] = broken[0][:-1]
    with pytest.raises(ValueError, match="schedule"):
        dataclasses.replace(code, x_schedule=tuple(broken)).validate()


def test_validate_detects_slot_conflict() -> None:
    code = _steane()
    conflicting = tuple(
        tuple((0, q) for _, q in entries) for entries in code.x_schedule
    )
    with pytest.raises(ValueError, match="slot"):
        dataclasses.replace(code, x_schedule=conflicting).validate()


def test_validate_checks_cross_type_conflicts_only_when_interleaved() -> None:
    code = _steane()
    assert code.x_schedule == code.z_schedule
    code.validate()
    with pytest.raises(ValueError, match="slot"):
        dataclasses.replace(code, interleaved=True).validate()


def _reverse_x_slots(code: CSSCode) -> CSSCode:
    """
    Copy of `code` with the X slots reversed.
    """
    top = max(slot for entries in code.x_schedule for slot, _ in entries)
    reversed_x = tuple(
        tuple((top - slot, q) for slot, q in entries) for entries in code.x_schedule
    )
    return dataclasses.replace(code, x_schedule=reversed_x)


def test_interleaved_surface_schedule_validates() -> None:
    dataclasses.replace(rotated_surface_code(3), interleaved=True).validate()


def test_interleaved_validate_refuses_odd_crossing_schedules() -> None:
    reversed_code = _reverse_x_slots(rotated_surface_code(3))
    dataclasses.replace(reversed_code, interleaved=False).validate()
    with pytest.raises(ValueError, match="X check .* Z check .* precede"):
        dataclasses.replace(reversed_code, interleaved=True).validate()


def test_interleaved_validate_agrees_with_stim_determinism() -> None:
    """
    `validate` accepts a random X slot permutation if and only if stim finds every
    detector deterministic.
    """
    from qec_atom.experiment.memory_circuit import build_memory_circuit

    base = rotated_surface_code(3)
    rng = np.random.default_rng(0)
    slots = sorted({slot for entries in base.x_schedule for slot, _ in entries})
    seen: set[bool] = set()
    for _ in range(12):
        perm = dict(zip(slots, rng.permutation(slots).tolist()))
        x_sched = tuple(
            tuple((perm[slot], q) for slot, q in entries) for entries in base.x_schedule
        )
        code = dataclasses.replace(base, x_schedule=x_sched, interleaved=True)
        try:
            code.validate()
            accepted = True
        except ValueError as exc:
            if "slot" in str(exc):
                continue
            accepted = False
        circuit = build_memory_circuit(code, memory_params("Z", 2))
        det = circuit.compile_detector_sampler(seed=1).sample(64)
        assert accepted is (not det.any()), perm
        seen.add(accepted)
    assert seen == {True, False}


def test_supports_match_matrices_and_are_cached() -> None:
    code = _steane()
    assert code.x_support(0) == tuple(np.flatnonzero(HAMMING[0]))
    assert code.z_support(2) == tuple(np.flatnonzero(HAMMING[2]))
    assert code.lx_support(0) == tuple(np.flatnonzero(code.lx[0]))
    assert code.lz_support() == tuple(np.flatnonzero(code.lz[0]))
    assert code.x_supports is code.x_supports


def test_n_comes_from_hz_when_there_are_no_x_checks() -> None:
    hz = np.array([[1, 1, 0], [0, 1, 1]], dtype=bool)
    code = CSSCode.from_check_matrices(np.zeros((0, 3), dtype=bool), hz)
    assert (code.n, code.mx, code.mz, code.k) == (3, 0, 2, 1)


def test_code_is_frozen() -> None:
    code = _steane()
    with pytest.raises(dataclasses.FrozenInstanceError):
        code.name = "other"  # type: ignore[misc]


def test_save_load_round_trip(tmp_path) -> None:
    code = CSSCode.from_check_matrices(
        HAMMING, HAMMING, name="steane", metadata={"d": 3, "tags": ["a"]}
    )
    path = code.save(tmp_path / "steane")
    assert path.suffix == ".npz"
    loaded = CSSCode.load(tmp_path / "steane")
    for name in ("hx", "hz", "lx", "lz", "qubit_coords", "x_ancilla_coords", "z_ancilla_coords"):
        np.testing.assert_array_equal(getattr(loaded, name), getattr(code, name))
        assert getattr(loaded, name).dtype == getattr(code, name).dtype
    assert loaded.x_schedule == code.x_schedule
    assert loaded.z_schedule == code.z_schedule
    assert loaded.interleaved == code.interleaved
    assert loaded.name == "steane"
    assert loaded.metadata == {"d": 3, "tags": ["a"]}


def test_load_missing_file_raises(tmp_path) -> None:
    with pytest.raises(FileNotFoundError):
        CSSCode.load(tmp_path / "missing.npz")


def test_save_refuses_non_json_metadata(tmp_path) -> None:
    code = CSSCode.from_check_matrices(HAMMING, HAMMING, metadata={"bad": object()})
    with pytest.raises(TypeError):
        code.save(tmp_path / "bad.npz")
