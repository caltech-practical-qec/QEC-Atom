"""
Block-wise CNOT schedules of lifted products: layers of `(check_block, data_block,
term)` triples, their default and seeded random packings, their expansion into a
per-check `Schedule`, and their recovery from CX or CZ layers. Here a block is an LP
block of `|G|` qubits or checks, never a code instance.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import numpy.typing as npt

from qec_atom.codes.schedules import Schedule

if TYPE_CHECKING:
    from qec_atom.codes.group_algebra import GroupAlgebra

#: One layer per slot, each a tuple of `(check_block, data_block, term)` triples in
#: which every check block and qubit block appears at most once.
BlockSchedule = tuple[tuple[tuple[int, int, int], ...], ...]
#: One layer per slot of `(check_row, data_column)` CZ pairs, in GAP element ordering.
CzLayers = tuple[tuple[tuple[int, int], ...], ...]
CheckType = Literal["X", "Z"]


def _triples(
    base_a: npt.NDArray[np.bool_],
    base_b: npt.NDArray[np.bool_],
    inverse_map: npt.NDArray[np.int64],
    check_type: CheckType,
) -> list[tuple[int, int, int, int, int, int]]:
    """
    Every triple of one check type with its sort keys, as `(check_block, data_block,
    term, sector, rank, base_index)`.

    `sector` is 0 (first) or 1 (second), `rank` the term's position within its
    base-matrix entry, and `base_index` the base-matrix index the check block sums
    over. Second-sector terms are inverted because those LP blocks hold the
    involution of a base entry.
    """
    m_a, n_a, _ = base_a.shape
    m_b, n_b, _ = base_b.shape
    out: list[tuple[int, int, int, int, int, int]] = []
    if check_type == "X":
        for i_a in range(m_a):
            for j_b in range(n_b):
                r = i_a * n_b + j_b
                for j_a in range(n_a):
                    for rank, t in enumerate(np.flatnonzero(base_a[i_a, j_a])):
                        out.append((r, j_a * n_b + j_b, int(t), 0, rank, j_a))
                for i_b in range(m_b):
                    c = n_a * n_b + i_a * m_b + i_b
                    for rank, t in enumerate(np.flatnonzero(base_b[i_b, j_b])):
                        out.append((r, c, int(inverse_map[t]), 1, rank, i_b))
    else:
        for j_a in range(n_a):
            for i_b in range(m_b):
                r = j_a * m_b + i_b
                for j_b in range(n_b):
                    for rank, t in enumerate(np.flatnonzero(base_b[i_b, j_b])):
                        out.append((r, j_a * n_b + j_b, int(t), 0, rank, j_b))
                for i_a in range(m_a):
                    c = n_a * n_b + i_a * m_b + i_b
                    for rank, t in enumerate(np.flatnonzero(base_a[i_a, j_a])):
                        out.append((r, c, int(inverse_map[t]), 1, rank, i_a))
    return out


def blockwise_schedule(
    base_a: npt.NDArray[np.bool_],
    base_b: npt.NDArray[np.bool_],
    algebra: GroupAlgebra,
    check_type: CheckType,
) -> BlockSchedule:
    """
    Default block-wise schedule (`SCHEDULE_DEFAULT_BLOCKWISE`) of one check type.

    First-sector triples come first, by term rank and base index, so all check blocks
    of one base row act in parallel with the same term; second-sector triples follow.
    The sequence is packed greedily into layers.

    Args:
        base_a: bool `[m_a, n_a, |G|]`.
        base_b: bool `[m_b, n_b, |G|]`.
        algebra: Group algebra of the base matrices; only `inverse_map` is used.
        check_type: `"X"` or `"Z"`.

    """
    ordered = sorted(
        _triples(base_a, base_b, algebra.inverse_map, check_type),
        key=lambda t: (t[3], t[4], t[5], t[1], t[0]),
    )
    return _pack_layers([t[:3] for t in ordered])


def random_blockwise_schedule(
    base_a: npt.NDArray[np.bool_],
    base_b: npt.NDArray[np.bool_],
    algebra: GroupAlgebra,
    check_type: CheckType,
    seed: int,
) -> BlockSchedule:
    """
    Seeded random block-wise schedule (`SCHEDULE_RANDOM_BLOCKWISE`): the triples of
    `blockwise_schedule` in a random sequence, packed greedily. Not hook-aware.

    Args:
        base_a: bool `[m_a, n_a, |G|]`.
        base_b: bool `[m_b, n_b, |G|]`.
        algebra: Group algebra of the base matrices; only `inverse_map` is used.
        check_type: `"X"` or `"Z"`.
        seed: Seed of `numpy.random.default_rng`.

    """
    triples = [t[:3] for t in _triples(base_a, base_b, algebra.inverse_map, check_type)]
    rng = np.random.default_rng(seed)
    permutation = rng.permutation(len(triples))
    return _pack_layers([triples[int(i)] for i in permutation])


def _pack_layers(ordered: Sequence[tuple[int, int, int]]) -> BlockSchedule:
    """
    Greedy packing: each new layer takes, in sequence, every remaining triple
    whose check block and qubit block are still free in that layer.
    """
    layers: list[tuple[tuple[int, int, int], ...]] = []
    remaining = list(ordered)
    while remaining:
        used_checks: set[int] = set()
        used_data: set[int] = set()
        layer: list[tuple[int, int, int]] = []
        rest: list[tuple[int, int, int]] = []
        for r, c, t in remaining:
            if r in used_checks or c in used_data:
                rest.append((r, c, t))
                continue
            layer.append((r, c, t))
            used_checks.add(r)
            used_data.add(c)
        layers.append(tuple(layer))
        remaining = rest
    return tuple(layers)


def expand_block_schedule(
    block_schedule: BlockSchedule,
    algebra: GroupAlgebra,
    base_a: npt.NDArray[np.bool_],
    base_b: npt.NDArray[np.bool_],
    check_type: CheckType,
    relabeling: npt.ArrayLike | None,
) -> Schedule:
    """
    Expand a block schedule into the per-check `Schedule` of one check type, with slot
    `s` for layer `s`.

    Sector rule: X checks use `L` on the first sector and `R` on the second, Z checks
    the reverse. It is needed because a central `t` has `L(t) = R(inv(t))`, so a layer
    alone does not fix the representation. `L(t)` couples check element `g` to qubit
    element `inv(t) g`, and `R(t)` couples it to `g t`.

    Args:
        relabeling: int64 permutation of `range(|G|)`, entry `p` the physical position
            of GAP position `p` within every LP block; None for GAP ordering.

    Returns:
        One entry per check (`m_a * n_b * |G|` for X, `n_a * m_b * |G|` for Z), with
        checks and qubits in physical ordering.

    """
    order = algebra.order
    table = algebra.multiplication_table.astype(np.int64)
    inverse = algebra.inverse_map
    m_a, n_a, _ = base_a.shape
    m_b, n_b, _ = base_b.shape
    n_first = n_a * n_b
    n_checks = (m_a * n_b if check_type == "X" else n_a * m_b) * order
    phys = (
        np.arange(order)
        if relabeling is None
        else np.asarray(relabeling, dtype=np.int64)
    )
    g = np.arange(order)
    entries: list[list[tuple[int, int]]] = [[] for _ in range(n_checks)]
    for slot, layer in enumerate(block_schedule):
        for r, c, t in layer:
            uses_left = (c < n_first) == (check_type == "X")
            data_element = table[inverse[t], g] if uses_left else table[g, t]
            for gi in range(order):
                entries[r * order + int(phys[gi])].append(
                    (slot, c * order + int(phys[data_element[gi]]))
                )
    return tuple(tuple(e) for e in entries)


def block_schedule_from_layers(
    layers: Sequence[Sequence[tuple[int, int]]],
    algebra: GroupAlgebra,
    qubit_block: npt.ArrayLike,
    qubit_element: npt.ArrayLike,
    is_check: npt.ArrayLike,
    *,
    check_type: CheckType,
    n_first_blocks: int,
) -> BlockSchedule:
    """
    Recover a block schedule from the CX layers of a circuit, inverting
    `expand_block_schedule`. The pairs of a layer are grouped by (check block, qubit
    block), and each group must cover all `|G|` elements of its blocks through one term
    under the sector rule.

    Args:
        layers: One sequence of CX pairs per slot, in circuit qubit indices; each pair
            joins an ancilla and a data qubit, either one first.
        algebra: Group algebra of the code.
        qubit_block: int `[n_qubits]`, the LP block of each circuit qubit, with check
            blocks and qubit blocks numbered separately.
        qubit_element: int `[n_qubits]`, the GAP element position of each circuit
            qubit within its LP block.
        is_check: bool `[n_qubits]`, True where the qubit is an ancilla.
        check_type: `"X"` or `"Z"`, which selects the sector rule.
        n_first_blocks: `n_a * n_b`, the number of first-sector qubit blocks.

    Raises:
        ValueError: If a pair does not join an ancilla and a data qubit, or a layer
            is not block-wise.

    """
    table = algebra.multiplication_table.astype(np.int64)
    inverse = algebra.inverse_map
    blocks = np.asarray(qubit_block, dtype=np.int64)
    elements = np.asarray(qubit_element, dtype=np.int64)
    checks = np.asarray(is_check, dtype=bool)
    out: list[tuple[tuple[int, int, int], ...]] = []
    for layer in layers:
        groups: dict[tuple[int, int], list[tuple[int, int]]] = {}
        for a, b in layer:
            if checks[a] == checks[b]:
                raise ValueError(
                    f"CX pair ({a}, {b}) does not join an ancilla and a data qubit"
                )
            check, data = (a, b) if checks[a] else (b, a)
            key = (int(blocks[check]), int(blocks[data]))
            groups.setdefault(key, []).append(
                (int(elements[check]), int(elements[data]))
            )
        triples: list[tuple[int, int, int]] = []
        for (r, c), pairs in sorted(groups.items()):
            gc = np.array([p[0] for p in pairs])
            gd = np.array([p[1] for p in pairs])
            uses_left = (c < n_first_blocks) == (check_type == "X")
            terms = (
                set(table[gc, inverse[gd]].tolist())
                if uses_left
                else set(table[inverse[gc], gd].tolist())
            )
            if len(pairs) != algebra.order or len(terms) != 1:
                raise ValueError(
                    f"layer is not block-wise between check block {r} "
                    f"and qubit block {c}"
                )
            triples.append((r, c, int(terms.pop())))
        out.append(tuple(triples))
    return tuple(out)


def block_schedule_from_cz_layers(
    layers: CzLayers,
    algebra: GroupAlgebra,
    n_data: int,
    n_checks: int,
    *,
    check_type: CheckType,
    n_first_blocks: int,
) -> BlockSchedule:
    """
    Recover a block schedule from CZ layers of `(check_row, data_column)` pairs.

    Checks and data qubits are in GAP ordering, so check `i` and data qubit `q` lie in
    LP blocks `i // |G|` and `q // |G|`.

    Args:
        layers: CZ pairs, one layer per slot.
        algebra: Group algebra of the code.
        n_data: Number of data qubits `n`.
        n_checks: Number of checks of `check_type`.
        check_type: `"X"` or `"Z"`.
        n_first_blocks: `n_a * n_b`, the number of first-sector qubit blocks.

    Raises:
        ValueError: On an invalid argument, an out-of-range pair, or a layer that is
            not block-wise.

    """
    order = algebra.order
    if check_type not in ("X", "Z"):
        raise ValueError(f"check_type must be 'X' or 'Z', got {check_type!r}")
    if not 1 <= n_first_blocks <= n_data // order:
        raise ValueError(
            f"n_first_blocks must be between 1 and {n_data // order}, "
            f"got {n_first_blocks}"
        )
    for layer in layers:
        for check, data in layer:
            if not (0 <= check < n_checks and 0 <= data < n_data):
                raise ValueError(f"CZ pair ({check}, {data}) is out of range")
    data_idx = np.arange(n_data)
    check_idx = np.arange(n_checks)
    qubit_block = np.concatenate([data_idx // order, check_idx // order])
    qubit_element = np.concatenate([data_idx % order, check_idx % order])
    is_check = np.concatenate(
        [np.zeros(n_data, dtype=bool), np.ones(n_checks, dtype=bool)]
    )
    shifted = tuple(
        tuple((n_data + check, data) for check, data in layer) for layer in layers
    )
    return block_schedule_from_layers(
        shifted,
        algebra,
        qubit_block,
        qubit_element,
        is_check,
        check_type=check_type,
        n_first_blocks=n_first_blocks,
    )
