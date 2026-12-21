"""
Tests for `qec_atom.codes.schedules`.
"""

from __future__ import annotations

import numpy as np

from qec_atom.codes.schedules import (
    edges_to_schedule,
    greedy_edge_coloring,
    schedule_to_edges,
)

HAMMING = np.array(
    [[0, 0, 0, 1, 1, 1, 1], [0, 1, 1, 0, 0, 1, 1], [1, 0, 1, 0, 1, 0, 1]],
    dtype=bool,
)


def test_greedy_edge_coloring_covers_every_support_exactly() -> None:
    schedule = greedy_edge_coloring(HAMMING)
    assert len(schedule) == 3
    for j, entries in enumerate(schedule):
        assert sorted(q for _, q in entries) == list(np.flatnonzero(HAMMING[j]))


def test_greedy_edge_coloring_has_no_slot_conflicts() -> None:
    schedule = greedy_edge_coloring(HAMMING)
    busy: dict[int, set[int]] = {}
    for entries in schedule:
        slots = [slot for slot, _ in entries]
        assert len(slots) == len(set(slots))
        for slot, q in entries:
            assert q not in busy.setdefault(slot, set())
            busy[slot].add(q)


def test_greedy_edge_coloring_of_empty_matrix_is_empty() -> None:
    assert greedy_edge_coloring(np.zeros((0, 5), dtype=bool)) == ()


def test_edges_round_trip() -> None:
    schedule = greedy_edge_coloring(HAMMING)
    edges = schedule_to_edges(schedule)
    assert edges.shape == (int(HAMMING.sum()), 3)
    assert edges.dtype == np.int64
    assert edges_to_schedule(edges, len(schedule)) == schedule


def test_edges_to_schedule_keeps_empty_checks() -> None:
    edges = np.array([[1, 0, 2]], dtype=np.int64)
    assert edges_to_schedule(edges, 2) == ((), ((0, 2),))
