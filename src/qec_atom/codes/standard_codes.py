"""
Small reference codes for tests and examples: the Steane code, the repetition code, and
the rotated surface code, each validated before it is returned.
"""

from __future__ import annotations

import numpy as np

from qec_atom.codes.css_code import CSSCode


def steane() -> CSSCode:
    """
    The `[[7, 1, 3]]` Steane code, with `hx = hz` the `[7, 4]` Hamming check matrix,
    data qubits on a circle of radius 3, and greedy serial schedules.
    """
    h = np.array(
        [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]],
        dtype=bool,
    )
    lx = np.array([[1, 1, 1, 0, 0, 0, 0]], dtype=bool)
    lz = np.array([[1, 0, 0, 1, 1, 0, 0]], dtype=bool)
    angles = 2 * np.pi * np.arange(7) / 7
    coords = np.stack([np.cos(angles) * 3 + 3, np.sin(angles) * 3 + 3], axis=1)
    return CSSCode.from_check_matrices(
        h,
        h,
        name="steane_713",
        lx=lx,
        lz=lz,
        qubit_coords=coords,
        metadata={"d": 3, "family": "steane"},
    )


def repetition_code(d: int) -> CSSCode:
    """
    Distance-`d` repetition code with Z checks only (`mx = 0`): Z check `i` acts on
    qubits `i` and `i + 1`, `lz` is qubit 0, and `lx` is every qubit.

    Raises:
        ValueError: If `d < 2`.

    """
    if d < 2:
        raise ValueError("repetition code needs d >= 2")
    hz = np.zeros((d - 1, d), dtype=bool)
    for i in range(d - 1):
        hz[i, i] = hz[i, i + 1] = True
    lz = np.zeros((1, d), dtype=bool)
    lz[0, 0] = True
    lx = np.ones((1, d), dtype=bool)
    coords = np.stack([2.0 * np.arange(d), np.zeros(d)], axis=1)
    return CSSCode.from_check_matrices(
        np.zeros((0, d), dtype=bool),
        hz,
        name=f"repetition_d{d}",
        lx=lx,
        lz=lz,
        qubit_coords=coords,
        metadata={"d": d, "family": "repetition"},
    )


def rotated_surface_code(d: int) -> CSSCode:
    """
    Distance-`d` rotated surface code with an interleaved hook-aware CNOT schedule.
    Data qubit `(r, c)` is index `r * d + c` at coordinates `(2c, 2r)`, and ancillas
    sit at odd coordinates between them. X checks visit their NW, SW, NE, SE qubits
    and Z checks NW, NE, SW, SE, which keeps every X and Z ancilla measurement
    commuting when the half-rounds share slots. Weight-2 X checks lie on the left and
    right boundaries and weight-2 Z checks on the top and bottom; `lx` is row 0 and
    `lz` column 0.

    Raises:
        ValueError: If `d` is even or `d < 3`.

    """
    if d < 3 or d % 2 == 0:
        raise ValueError("rotated surface code needs an odd d >= 3")
    n = d * d
    hx_rows: list[np.ndarray] = []
    hz_rows: list[np.ndarray] = []
    x_coords: list[tuple[float, float]] = []
    z_coords: list[tuple[float, float]] = []
    x_sched: list[tuple[tuple[int, int], ...]] = []
    z_sched: list[tuple[tuple[int, int], ...]] = []
    for i in range(d + 1):
        for j in range(d + 1):
            is_x = (i + j) % 2 == 1
            if is_x:
                contacts = [(i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)]
            else:
                contacts = [(i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)]
            sched = tuple(
                (slot, r * d + c)
                for slot, (r, c) in enumerate(contacts)
                if 0 <= r < d and 0 <= c < d
            )
            weight = len(sched)
            if weight == 2:
                keep = (j in (0, d)) if is_x else (i in (0, d))
            else:
                keep = weight == 4
            if not keep:
                continue
            row = np.zeros(n, dtype=bool)
            row[[q for _, q in sched]] = True
            coord = (2.0 * j - 1.0, 2.0 * i - 1.0)
            if is_x:
                hx_rows.append(row)
                x_coords.append(coord)
                x_sched.append(sched)
            else:
                hz_rows.append(row)
                z_coords.append(coord)
                z_sched.append(sched)
    lz = np.zeros((1, n), dtype=bool)
    lz[0, [r * d for r in range(d)]] = True
    lx = np.zeros((1, n), dtype=bool)
    lx[0, list(range(d))] = True
    code = CSSCode(
        hx=np.array(hx_rows, dtype=bool),
        hz=np.array(hz_rows, dtype=bool),
        lx=lx,
        lz=lz,
        qubit_coords=np.array([(2.0 * c, 2.0 * r) for r in range(d) for c in range(d)]),
        x_ancilla_coords=np.array(x_coords, dtype=np.float64),
        z_ancilla_coords=np.array(z_coords, dtype=np.float64),
        x_schedule=tuple(x_sched),
        z_schedule=tuple(z_sched),
        interleaved=True,
        name=f"rotated_surface_d{d}",
        metadata={"d": d, "family": "rotated_surface"},
    )
    code.validate()
    return code
