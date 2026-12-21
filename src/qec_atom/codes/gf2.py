"""
GF(2) linear algebra: on dense bool numpy matrices, products, row reduction, rank,
kernels, inverses, quotient bases, and the paired logical basis of a CSS code; on
sparse matrices, the parity product, the OR product and `gf2_csr`.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy.sparse import coo_matrix, csr_matrix

BoolMatrix = npt.NDArray[np.bool_]


def as_bool_matrix(a: npt.ArrayLike) -> BoolMatrix:
    """
    Copy a 2-D array-like into a new bool matrix, reducing integer entries mod 2.

    Raises:
        ValueError: If the input is not 2-D.

    """
    m = np.array(a, dtype=np.int64, copy=True) % 2
    if m.ndim != 2:
        raise ValueError(f"expected a 2-D matrix, got ndim={m.ndim}")
    return m.astype(bool)


def matmul(a: npt.ArrayLike, b: npt.ArrayLike) -> BoolMatrix:
    """
    GF(2) matrix product `a @ b`, accumulated in int64 and reduced mod 2, because
    numpy's `bool @ bool` is an OR of ANDs rather than a parity.
    """
    prod = np.asarray(a, dtype=np.int64) @ np.asarray(b, dtype=np.int64)
    return (prod & 1).astype(bool)


def rref(a: npt.ArrayLike) -> tuple[BoolMatrix, tuple[int, ...]]:
    """
    Reduced row echelon form over GF(2).

    Returns:
        The reduced matrix (a new array of the input's shape, nonzero rows first) and
        its pivot columns, ascending.

    """
    m = as_bool_matrix(a)
    rows, cols = m.shape
    pivots: list[int] = []
    r = 0
    for c in range(cols):
        if r >= rows:
            break
        hits = np.flatnonzero(m[r:, c])
        if hits.size == 0:
            continue
        p = r + int(hits[0])
        if p != r:
            m[[r, p]] = m[[p, r]]
        mask = m[:, c].copy()
        mask[r] = False
        m[mask] ^= m[r]
        pivots.append(c)
        r += 1
    return m, tuple(pivots)


def rank(a: npt.ArrayLike) -> int:
    """
    GF(2) rank of `a`.
    """
    return len(rref(a)[1])


def kernel_basis(a: npt.ArrayLike) -> BoolMatrix:
    """
    Basis of the right null space of `a` over GF(2), one vector per free column of
    the reduced form.

    Returns:
        bool `[n - rank(a), n]` with `a @ basis.T == 0`.

    """
    m = as_bool_matrix(a)
    n = m.shape[1]
    reduced, pivots = rref(m)
    free = [c for c in range(n) if c not in set(pivots)]
    basis = np.zeros((len(free), n), dtype=bool)
    for i, f in enumerate(free):
        basis[i, f] = True
        for row, p in enumerate(pivots):
            basis[i, p] = reduced[row, f]
    return basis


def inverse(a: npt.ArrayLike) -> BoolMatrix:
    """
    Inverse of a square matrix over GF(2).

    Raises:
        ValueError: If the matrix is not square or is singular over GF(2).

    """
    m = as_bool_matrix(a)
    k = m.shape[0]
    if m.shape[1] != k:
        raise ValueError(f"matrix must be square, got shape {m.shape}")
    aug = np.concatenate([m, np.eye(k, dtype=bool)], axis=1)
    reduced, pivots = rref(aug)
    if pivots[:k] != tuple(range(k)):
        raise ValueError("matrix is singular over GF(2)")
    return reduced[:, k:]


def quotient_basis(
    subspace_rows: npt.ArrayLike, space_rows: npt.ArrayLike
) -> BoolMatrix:
    """
    Basis of the span of `space_rows` modulo the span of `subspace_rows`. Rows of
    `space_rows` are visited as supplied; each is reduced against the subspace and
    the rows kept before it, and kept when a nonzero remainder is left.

    Returns:
        bool `[n_quotient, n]`, the kept remainders; `[0, n]` when `space_rows` adds
        nothing to the subspace.

    """
    sub = as_bool_matrix(subspace_rows)
    space = as_bool_matrix(space_rows)
    n = space.shape[1]
    echelon: list[tuple[int, BoolMatrix]] = []

    def reduce(v: BoolMatrix) -> BoolMatrix:
        v = v.copy()
        for pivot, row in echelon:
            if v[pivot]:
                v ^= row
        return v

    def add(v: BoolMatrix) -> bool:
        nz = np.flatnonzero(v)
        if nz.size == 0:
            return False
        echelon.append((int(nz[0]), v))
        return True

    for row in sub:
        add(reduce(row))
    out = [v for v in (reduce(row) for row in space) if add(v)]
    if not out:
        return np.zeros((0, n), dtype=bool)
    return np.array(out, dtype=bool)


def logical_basis(
    hx: npt.ArrayLike, hz: npt.ArrayLike
) -> tuple[BoolMatrix, BoolMatrix]:
    """
    Paired logical operators of the CSS code with code check matrices `hx`, `hz`.
    `lx` spans `ker(hz) / rowspace(hx)`, `lz` spans `ker(hx) / rowspace(hz)`, and `lz`
    is rebased so that `lx @ lz.T` is the identity.

    Returns:
        `(lx, lz)`, each bool `[k, n]`.

    Raises:
        ValueError: If the X and Z quotients differ in dimension or their pairing is
            singular; neither happens when `hx @ hz.T == 0`.

    """
    hx_m = as_bool_matrix(hx)
    hz_m = as_bool_matrix(hz)
    lx = quotient_basis(hx_m, kernel_basis(hz_m))
    lz = quotient_basis(hz_m, kernel_basis(hx_m))
    if lx.shape[0] != lz.shape[0]:
        raise ValueError(
            f"logical space mismatch: {lx.shape[0]} X logical operators "
            f"vs {lz.shape[0]} Z logical operators"
        )
    if lx.shape[0] == 0:
        return lx, lz
    gram = matmul(lx, lz.T)
    lz = matmul(inverse(gram).T, lz)
    return lx, lz


def parity_product(
    matrix: csr_matrix, bits: npt.NDArray[np.uint8] | npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """
    Return the GF(2) product `matrix @ bits` as bool, accumulated in int64 so that it
    does not depend on the dtype of `matrix` or `bits`.

    Args:
        matrix: Sparse `[n_rows, n]`.
        bits: uint8 or bool `[n]` or `[n, n_cols]`.

    Returns:
        bool `[n_rows]` or `[n_rows, n_cols]`.

    """
    return (np.asarray(matrix.astype(np.int64).dot(bits)) % 2).astype(bool)


def or_product(
    matrix: csr_matrix, bits: npt.NDArray[np.uint8] | npt.NDArray[np.bool_]
) -> npt.NDArray[np.bool_]:
    """
    Return `(matrix @ bits) > 0`: whether any entry a row supports is set. Accumulated
    in int64, so a row of 256 or more set entries does not wrap to 0.

    Args:
        matrix: Sparse `[n_rows, n]` with nonnegative entries.
        bits: uint8 or bool `[n]` or `[n, n_cols]`.

    Returns:
        bool `[n_rows]` or `[n_rows, n_cols]`.

    """
    return np.asarray(matrix.astype(np.int64).dot(bits)) > 0


def gf2_csr(
    rows: Sequence[int] | npt.NDArray[np.int64],
    cols: Sequence[int] | npt.NDArray[np.int64],
    shape: tuple[int, int],
) -> csr_matrix:
    """
    Build a uint8 CSR matrix from coordinate lists over GF(2): an entry listed an
    even number of times cancels, and explicit zeros are dropped.

    Args:
        rows: Row index of each entry.
        cols: Column index of each entry, as many as `rows`.
        shape: `(n_rows, n_cols)` of the result.

    """
    matrix = coo_matrix(
        (np.ones(len(rows), dtype=np.uint8), (rows, cols)), shape=shape, dtype=np.uint8
    ).tocsr()
    matrix.sum_duplicates()
    matrix.data %= 2
    matrix.eliminate_zeros()
    return matrix
