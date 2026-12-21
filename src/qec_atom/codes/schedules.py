"""
The `Schedule` type of per-check CNOT schedules, the greedy edge coloring that builds
one from a code check matrix, and the int64 edge-list form saved in a code file.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

#: Entry `j` lists the `(slot, data_qubit)` pairs of the CNOTs of check `j` within its
#: half-round; slots are 0-based and relative to one check type, except in an
#: interleaved code, whose X and Z schedules share one slot axis over the round.
Schedule = tuple[tuple[tuple[int, int], ...], ...]


def greedy_edge_coloring(h: npt.ArrayLike) -> Schedule:
    """
    Greedy (first-fit) edge coloring of the Tanner graph of `h`, as a `Schedule`.
    Checks are visited row by row and their qubits column by column, and each CNOT
    takes the smallest slot free for both its check and its qubit. Valid for any code
    check matrix, but neither minimal in slot count nor hook-aware.
    """
    matrix = np.asarray(h, dtype=bool)
    qubit_busy: dict[int, set[int]] = {}
    schedule: list[tuple[tuple[int, int], ...]] = []
    for row in matrix:
        check_busy: set[int] = set()
        entries: list[tuple[int, int]] = []
        for q in np.flatnonzero(row):
            busy = qubit_busy.setdefault(int(q), set())
            slot = 0
            while slot in check_busy or slot in busy:
                slot += 1
            check_busy.add(slot)
            busy.add(slot)
            entries.append((slot, int(q)))
        schedule.append(tuple(entries))
    return tuple(schedule)


def schedule_to_edges(schedule: Schedule) -> npt.NDArray[np.int64]:
    """
    Flatten a schedule into int64 `[n_edges, 3]` rows `(check, slot, qubit)`, check by
    check.
    """
    rows = [(j, slot, q) for j, entries in enumerate(schedule) for slot, q in entries]
    return np.array(rows, dtype=np.int64).reshape(-1, 3)


def edges_to_schedule(edges: npt.ArrayLike, n_checks: int) -> Schedule:
    """
    Inverse of `schedule_to_edges`.

    Args:
        edges: `(check, slot, qubit)` rows, reshaped to `[n_edges, 3]`.
        n_checks: Number of checks; a check without rows gets an empty entry.

    Returns:
        The schedule, each entry keeping the sequence of its rows.

    """
    arr = np.asarray(edges, dtype=np.int64).reshape(-1, 3)
    entries: list[list[tuple[int, int]]] = [[] for _ in range(n_checks)]
    for j, slot, q in arr:
        entries[int(j)].append((int(slot), int(q)))
    return tuple(tuple(e) for e in entries)
