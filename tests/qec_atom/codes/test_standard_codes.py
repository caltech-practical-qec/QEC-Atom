"""
Tests for `qec_atom.codes.standard_codes`.
"""

from __future__ import annotations

import pytest

from qec_atom.codes import repetition_code, rotated_surface_code, steane


@pytest.mark.parametrize("d", [3, 5])
def test_rotated_surface_code_parameters(d: int) -> None:
    code = rotated_surface_code(d)
    assert (code.n, code.k) == (d * d, 1)
    assert code.mx == code.mz == (d * d - 1) // 2
    assert code.interleaved
    assert code.metadata["d"] == d
    slots = {slot for entries in code.x_schedule + code.z_schedule for slot, _ in entries}
    assert slots <= {0, 1, 2, 3}
    code.validate()


def test_steane_parameters() -> None:
    code = steane()
    assert (code.n, code.k, code.mx, code.mz) == (7, 1, 3, 3)
    assert code.metadata["d"] == 3
    code.validate()


@pytest.mark.parametrize("d", [2, 3, 5])
def test_repetition_code_parameters(d: int) -> None:
    code = repetition_code(d)
    assert (code.n, code.k, code.mx, code.mz) == (d, 1, 0, d - 1)
    assert code.metadata["d"] == d
    code.validate()


def test_repetition_code_refuses_small_distance() -> None:
    with pytest.raises(ValueError):
        repetition_code(1)


@pytest.mark.parametrize("d", [1, 2, 4])
def test_rotated_surface_code_refuses_even_or_small_distance(d: int) -> None:
    with pytest.raises(ValueError):
        rotated_surface_code(d)
