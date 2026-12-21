"""
`LiftedProductCode`, the `CSSCode` subclass for a lifted product LP(A, B) over F_2[G];
its check matrices, canonical logical basis and base-matrix recovery; and the labels
of `metadata["lp"]["logical_basis"]` and `metadata["schedule"]["kind"]`.
"""

from __future__ import annotations

import dataclasses
import pathlib
from typing import Any

import numpy as np
import numpy.typing as npt

from qec_atom.codes import gf2
from qec_atom.codes.block_schedule import (
    BlockSchedule,
    blockwise_schedule,
    expand_block_schedule,
)
from qec_atom.codes.css_code import CSSCode, load_code_arrays
from qec_atom.codes.group_algebra import BaseMatrixSpec, GroupAlgebra

BoolMatrix = npt.NDArray[np.bool_]

#: Oldest format version `LiftedProductCode.load` accepts.
LP_MIN_FORMAT_VERSION = 2

# Values of metadata["lp"]["logical_basis"]. `from_base_matrices` derives the first two;
# the others name supplied logical operators: the orbit bases, and bases that are
# minimum-weight on the Z or the X side.
LOGICAL_BASIS_CANONICAL = "canonical"
LOGICAL_BASIS_GENERIC = "generic"
LOGICAL_BASIS_CANONICAL_ORBIT = "canonical_orbit"
LOGICAL_BASIS_TRANSLATION_ORBIT = "translation_orbit"
LOGICAL_BASIS_MIN_WEIGHT_Z = "min_weight_z"
LOGICAL_BASIS_MIN_WEIGHT_X = "min_weight_x"

# Named values of metadata["schedule"]["kind"]; the set of kinds is open.
SCHEDULE_DEFAULT_BLOCKWISE = "default_blockwise"
SCHEDULE_RANDOM_BLOCKWISE = "random_blockwise"
SCHEDULE_SUPPLIED = "supplied"
SCHEDULE_YARN_HOOK_FREE = "yarn_hook_free"
SCHEDULE_TERM_INTERLEAVED = "term_interleaved"
_DERIVED_BASIS_LABELS = frozenset({LOGICAL_BASIS_CANONICAL, LOGICAL_BASIS_GENERIC})


def lifted_product_check_matrices(
    algebra: GroupAlgebra, base_a: npt.NDArray[np.bool_], base_b: npt.NDArray[np.bool_]
) -> tuple[BoolMatrix, BoolMatrix]:
    """
    Code check matrices of LP(A, B) in GAP ordering.

    X-check block `(i_a, j_b)` holds `L(A[i_a, j_a])` on first-sector qubit block
    `(j_a, j_b)` and `R(B[i_b, j_b]*)` on second-sector qubit block `(i_a, i_b)`;
    Z-check block `(j_a, i_b)` holds `R(B[i_b, j_b])` on `(j_a, j_b)` and
    `L(A[i_a, j_a]*)` on `(i_a, i_b)`. Block indices are row-major: first-sector
    `j_a * n_b + j_b`, second-sector `n_a * n_b + i_a * m_b + i_b`. Since `L` and `R`
    commute, `hx @ hz.T == 0` for every `A` and `B`.

    Args:
        algebra: Group algebra of `G`.
        base_a: bool `[m_a, n_a, |G|]`.
        base_b: bool `[m_b, n_b, |G|]`.

    Returns:
        `hx` bool `[m_a * n_b * |G|, n]` and `hz` bool `[n_a * m_b * |G|, n]`, with
        `n = (n_a * n_b + m_a * m_b) * |G|`.

    """
    order = algebra.order
    m_a, n_a, _ = base_a.shape
    m_b, n_b, _ = base_b.shape
    n_first = n_a * n_b
    n = (n_first + m_a * m_b) * order
    hx = np.zeros((m_a * n_b * order, n), dtype=bool)
    hz = np.zeros((n_a * m_b * order, n), dtype=bool)

    def block(matrix: BoolMatrix, r: int, c: int, value: BoolMatrix) -> None:
        matrix[r * order : (r + 1) * order, c * order : (c + 1) * order] = value

    left = [
        [algebra.left_regular(base_a[i, j]) for j in range(n_a)] for i in range(m_a)
    ]
    left_star = [
        [algebra.left_regular(algebra.involution(base_a[i, j])) for j in range(n_a)]
        for i in range(m_a)
    ]
    right = [
        [algebra.right_regular(base_b[i, j]) for j in range(n_b)] for i in range(m_b)
    ]
    right_star = [
        [algebra.right_regular(algebra.involution(base_b[i, j])) for j in range(n_b)]
        for i in range(m_b)
    ]
    for i_a in range(m_a):
        for j_b in range(n_b):
            r = i_a * n_b + j_b
            for j_a in range(n_a):
                block(hx, r, j_a * n_b + j_b, left[i_a][j_a])
            for i_b in range(m_b):
                block(hx, r, n_first + i_a * m_b + i_b, right_star[i_b][j_b])
    for j_a in range(n_a):
        for i_b in range(m_b):
            r = j_a * m_b + i_b
            for j_b in range(n_b):
                block(hz, r, j_a * n_b + j_b, right[i_b][j_b])
            for i_a in range(m_a):
                block(hz, r, n_first + i_a * m_b + i_b, left_star[i_a][j_a])
    return hx, hz


def canonical_logicals(
    algebra: GroupAlgebra, base_a: npt.NDArray[np.bool_], base_b: npt.NDArray[np.bool_]
) -> tuple[BoolMatrix, BoolMatrix] | None:
    """
    Thm. 1 logical basis of arXiv:2607.28795 for `A = [a_0 a_1]`, `B = [b_0 b_1]`, in
    GAP ordering.

    Needs 1-by-2 base matrices, an invertible `L(a_i)` and `R(b_j)` (index 1 tried
    first), and a nonsingular pairing; `lz` is then rebased so that `lx @ lz.T` is the
    identity. Both operators are supported on the first sector.

    Args:
        algebra: Group algebra of the base matrices.
        base_a: bool `[m_a, n_a, |G|]`, the base matrix `A`.
        base_b: bool `[m_b, n_b, |G|]`, the base matrix `B`.

    Returns:
        `(lx, lz)`, each bool `[|G|, 5 * |G|]`, or None when a condition fails.

    """
    if base_a.shape[:2] != (1, 2) or base_b.shape[:2] != (1, 2):
        return None
    order = algebra.order
    lefts = [algebra.left_regular(base_a[0, j]) for j in (0, 1)]
    rights = [algebra.right_regular(base_b[0, j]) for j in (0, 1)]
    i_a = next((i for i in (1, 0) if gf2.rank(lefts[i]) == order), None)
    j_b = next((j for j in (1, 0) if gf2.rank(rights[j]) == order), None)
    if i_a is None or j_b is None:
        return None
    v = gf2.matmul(gf2.inverse(lefts[i_a]), lefts[1 - i_a])
    u = gf2.matmul(gf2.inverse(rights[j_b]), rights[1 - j_b])
    n = 5 * order
    identity = np.eye(order, dtype=bool)
    lz = np.zeros((order, n), dtype=bool)
    lx = np.zeros((order, n), dtype=bool)

    def cols(j_a: int, j_b_: int) -> slice:
        start = (j_a * 2 + j_b_) * order
        return slice(start, start + order)

    lz[:, cols(1 - i_a, 0)] = identity
    lz[:, cols(i_a, 0)] = v.T
    lx[:, cols(0, 1 - j_b)] = identity
    lx[:, cols(0, j_b)] = u.T
    gram = gf2.matmul(lx, lz.T)
    if gf2.rank(gram) != order:
        return None
    return lx, gf2.matmul(gf2.inverse(gram).T, lz)


def base_matrices_from_check_matrices(
    algebra: GroupAlgebra,
    hx: npt.NDArray[np.bool_],
    hz: npt.NDArray[np.bool_],
    shape: tuple[int, int, int, int],
    relabeling: npt.ArrayLike | None = None,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """
    Recover the base matrices from check matrices, inverting
    `lifted_product_check_matrices`.

    `L(a)` holds the support of `a` in the identity's column and `R(b)` in the
    identity's row; the result is checked by reassembly.

    Args:
        algebra: Group algebra of `G`.
        hx: X checks in physical ordering.
        hz: Z checks in physical ordering.
        shape: `(m_a, n_a, m_b, n_b)`.
        relabeling: Physical ordering, as in `LiftedProductCode.qubit_relabeling`;
            None for GAP ordering.

    Returns:
        `(base_a, base_b)`, bool `[m_a, n_a, |G|]` and bool `[m_b, n_b, |G|]`.

    Raises:
        ValueError: If `hx`, `hz` are not the lifted product of the recovered base
            matrices.

    """
    order = algebra.order
    m_a, n_a, m_b, n_b = shape
    hx_gap = _to_gap_order(hx, relabeling, order, rows=True, cols=True)
    hz_gap = _to_gap_order(hz, relabeling, order, rows=True, cols=True)
    e = algebra.identity_index
    base_a = np.zeros((m_a, n_a, order), dtype=bool)
    base_b = np.zeros((m_b, n_b, order), dtype=bool)
    for i_a in range(m_a):
        for j_a in range(n_a):
            r, c = i_a * n_b, j_a * n_b
            base_a[i_a, j_a] = hx_gap[r * order : (r + 1) * order, c * order + e]
    for i_b in range(m_b):
        for j_b in range(n_b):
            base_b[i_b, j_b] = hz_gap[i_b * order + e, j_b * order : (j_b + 1) * order]
    rebuilt_x, rebuilt_z = lifted_product_check_matrices(algebra, base_a, base_b)
    if not (np.array_equal(rebuilt_x, hx_gap) and np.array_equal(rebuilt_z, hz_gap)):
        raise ValueError(
            "check matrices are not the lifted product of the recovered base matrices"
        )
    return base_a, base_b


@dataclasses.dataclass(frozen=True, eq=False, kw_only=True)
class LiftedProductCode(CSSCode):
    """
    A `CSSCode` that is the lifted product LP(A, B) over F_2[G].

    It also holds the group and the base matrices, so `validate` rebuilds and compares
    the check matrices. `hx`, `hz`, `lx`, `lz` and the block-wise schedules are in
    physical ordering.

    Attributes:
        group_expression: GAP source of `G`, a label saved with the code.
        base_a: bool `[m_a, n_a, |G|]`, entry `(i, j)` the coefficient vector of a ring
            element over the element ordering.
        base_b: bool `[m_b, n_b, |G|]`, likewise.
        algebra: Group algebra of `G`.
        qubit_relabeling: int64 permutation of `range(|G|)`, entry `p` the physical
            position of GAP position `p`, applied within every LP block to qubit
            columns and check rows alike; None for GAP ordering.

    """

    group_expression: str
    base_a: npt.NDArray[np.bool_]
    base_b: npt.NDArray[np.bool_]
    algebra: GroupAlgebra = dataclasses.field(compare=False, repr=False)
    qubit_relabeling: npt.NDArray[np.int64] | None = None

    def __post_init__(self) -> None:
        """
        Check the base tensors, the lifted-product shape and the relabeling on top of
        the `CSSCode` shape checks.

        Raises:
            ValueError: On a malformed base tensor, a shape that does not match the
                lifted product, or an invalid `qubit_relabeling`.

        """
        super().__post_init__()
        order = self.group_order
        for name in ("base_a", "base_b"):
            tensor = getattr(self, name)
            if (
                not isinstance(tensor, np.ndarray)
                or tensor.dtype != np.bool_
                or tensor.ndim != 3
                or tensor.shape[2] != order
            ):
                raise ValueError(
                    f"{name} must be a bool tensor of shape (m, n, {order})"
                )
        m_a, n_a = self.base_a.shape[:2]
        m_b, n_b = self.base_b.shape[:2]
        expected = (
            (n_a * n_b + m_a * m_b) * order,
            m_a * n_b * order,
            n_a * m_b * order,
        )
        if (self.n, self.mx, self.mz) != expected:
            raise ValueError(
                f"(n, mx, mz) = {(self.n, self.mx, self.mz)} does not match the "
                f"lifted-product shape {expected}"
            )
        if self.qubit_relabeling is not None:
            perm = self.qubit_relabeling
            if perm.dtype != np.int64 or sorted(perm.tolist()) != list(range(order)):
                raise ValueError(
                    f"qubit_relabeling must be an int64 permutation of range({order})"
                )

    @property
    def group_order(self) -> int:
        """
        The group order `|G|`.
        """
        return self.algebra.order

    def validate(self) -> None:
        """
        Run `CSSCode.validate`, then check that `hx`, `hz` equal LP(`base_a`,
        `base_b`) in physical ordering.

        Raises:
            ValueError: On a `CSSCode` violation or a mismatch with the lifted product.

        """
        super().validate()
        hx, hz = lifted_product_check_matrices(self.algebra, self.base_a, self.base_b)
        hx = _to_physical_order(
            hx, self.qubit_relabeling, self.group_order, rows=True, cols=True
        )
        hz = _to_physical_order(
            hz, self.qubit_relabeling, self.group_order, rows=True, cols=True
        )
        if not (np.array_equal(hx, self.hx) and np.array_equal(hz, self.hz)):
            raise ValueError(
                "check matrices do not match the lifted product of the base matrices"
            )

    @classmethod
    def from_base_matrices(
        cls,
        group: GroupAlgebra,
        base_a: BaseMatrixSpec,
        base_b: BaseMatrixSpec,
        *,
        name: str = "lifted_product",
        qubit_relabeling: npt.ArrayLike | None = None,
        x_block_schedule: BlockSchedule | None = None,
        z_block_schedule: BlockSchedule | None = None,
        lx: npt.ArrayLike | None = None,
        lz: npt.ArrayLike | None = None,
        logical_basis: str | None = None,
        interleaved: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> LiftedProductCode:
        """
        Build and validate a lifted-product code from its group and base matrices.

        Unless supplied, the logical basis is derived (`canonical` when
        `canonical_logicals` returns `k` rows, else `generic`) and the schedules
        are `blockwise_schedule`. A caller's `metadata["schedule"]` is kept only
        with supplied block schedules (`SCHEDULE_SUPPLIED` or
        `SCHEDULE_DEFAULT_BLOCKWISE` otherwise); `metadata["lp"]` is always written.

        Args:
            group: Group algebra of `G`.
            base_a, base_b: `A` and `B`, in any form `parse_base_matrix` accepts.
            name: Code name.
            qubit_relabeling: Permutation of `range(|G|)` giving the physical
                ordering; None for GAP ordering.
            x_block_schedule, z_block_schedule: The X and Z half-round block
                schedules, both or none.
            lx, lz: X and Z logical operators in physical ordering, both or none.
            logical_basis: Label of the supplied `lx`, `lz`, recorded in
                `metadata["lp"]`; not `canonical` or `generic`.
            interleaved: The supplied block schedules share one slot axis.
            metadata: Further metadata sections; `lp` is overwritten.

        Raises:
            ValueError: If the optional arguments are inconsistent or the code
                fails `validate`.

        """
        if (lx is None) != (lz is None):
            raise ValueError("supply both lx and lz or neither")
        if lx is not None and logical_basis is None:
            raise ValueError("logical_basis must label supplied lx/lz")
        if lx is None and logical_basis is not None:
            raise ValueError("logical_basis is only meaningful with lx/lz")
        if logical_basis in _DERIVED_BASIS_LABELS:
            raise ValueError(
                f"logical_basis {logical_basis!r} is reserved for derived logical "
                "operators"
            )
        algebra = group
        a = algebra.parse_base_matrix(base_a)
        b = algebra.parse_base_matrix(base_b)
        order = algebra.order
        hx_gap, hz_gap = lifted_product_check_matrices(algebra, a, b)
        relabel = (
            None
            if qubit_relabeling is None
            else np.asarray(qubit_relabeling, dtype=np.int64)
        )
        if relabel is not None and sorted(relabel.tolist()) != list(range(order)):
            raise ValueError(
                f"qubit_relabeling must be a permutation of range({order})"
            )
        hx = _to_physical_order(hx_gap, relabel, order, rows=True, cols=True)
        hz = _to_physical_order(hz_gap, relabel, order, rows=True, cols=True)
        if lx is None or lz is None:
            (lx_gap, lz_gap), basis_kind = _derived_logicals(
                algebra, a, b, hx_gap, hz_gap
            )
            lx_phys = _to_physical_order(lx_gap, relabel, order, rows=False, cols=True)
            lz_phys = _to_physical_order(lz_gap, relabel, order, rows=False, cols=True)
        else:
            lx_phys = gf2.as_bool_matrix(lx)
            lz_phys = gf2.as_bool_matrix(lz)
            basis_kind = str(logical_basis)
        m_a, n_a = a.shape[:2]
        m_b, n_b = b.shape[:2]
        n_qubit_blocks = n_a * n_b + m_a * m_b
        n_x_blocks = m_a * n_b
        n_z_blocks = n_a * m_b
        if (x_block_schedule is None) != (z_block_schedule is None):
            raise ValueError(
                "supply both x_block_schedule and z_block_schedule or neither; a "
                "half-supplied schedule would be recorded as supplied"
            )
        supplied = x_block_schedule is not None and z_block_schedule is not None
        x_blocks = (
            x_block_schedule
            if x_block_schedule is not None
            else blockwise_schedule(a, b, algebra, "X")
        )
        z_blocks = (
            z_block_schedule
            if z_block_schedule is not None
            else blockwise_schedule(a, b, algebra, "Z")
        )
        caller_schedule = (metadata or {}).get("schedule")
        if interleaved and not supplied:
            raise ValueError(
                "interleaved needs x_block_schedule and z_block_schedule on one "
                "shared slot axis"
            )
        if caller_schedule is not None and not supplied:
            raise ValueError(
                "metadata['schedule'] describes a caller-supplied CNOT schedule, but "
                "no x_block_schedule/z_block_schedule was supplied; the default "
                "block-wise schedule would be saved under a foreign label"
            )
        schedule_metadata = (
            caller_schedule
            if caller_schedule is not None
            else {
                "kind": SCHEDULE_SUPPLIED if supplied else SCHEDULE_DEFAULT_BLOCKWISE,
                "hook_aware": False,
            }
        )
        lp_metadata = {
            "group_expression": algebra.expression,
            "structure_description": algebra.structure_description,
            "order": order,
            "base_shape_a": [m_a, n_a],
            "base_shape_b": [m_b, n_b],
            "h_a": _support_lists(a),
            "h_b": _support_lists(b),
            "logical_basis": basis_kind,
        }
        code = cls(
            hx=hx,
            hz=hz,
            lx=lx_phys,
            lz=lz_phys,
            qubit_coords=_block_coords(n_qubit_blocks, order, 0.0, 0),
            x_ancilla_coords=_block_coords(n_x_blocks, order, 0.5, n_qubit_blocks),
            z_ancilla_coords=_block_coords(
                n_z_blocks, order, 0.5, n_qubit_blocks + n_x_blocks
            ),
            x_schedule=expand_block_schedule(x_blocks, algebra, a, b, "X", relabel),
            z_schedule=expand_block_schedule(z_blocks, algebra, a, b, "Z", relabel),
            interleaved=interleaved,
            name=name,
            metadata={
                **(metadata or {}),
                "schedule": schedule_metadata,
                "lp": lp_metadata,
            },
            group_expression=algebra.expression,
            base_a=a,
            base_b=b,
            algebra=algebra,
            qubit_relabeling=relabel,
        )
        code.validate()
        return code

    @classmethod
    def load(cls, path: str | pathlib.Path) -> LiftedProductCode:
        """
        Load and validate a lifted-product code file, building the group algebra from
        the saved multiplication table, so no group dump is needed.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: On another code class, a format version below
                `LP_MIN_FORMAT_VERSION`, an invalid table, or a failed check.

        """
        data = load_code_arrays(path)
        code_class = bytes(data["code_class"]).decode()
        if code_class != cls.__name__:
            raise ValueError(f"{path} holds a {code_class}, not a LiftedProductCode")
        version = int(data["format_version"])
        if version < LP_MIN_FORMAT_VERSION:
            raise ValueError(
                f"{path} has format version {version}; lifted-product files need "
                f"version {LP_MIN_FORMAT_VERSION} or later"
            )
        expression = bytes(data["lp_group_expression"]).decode()
        base_kwargs = cls._base_kwargs(data)
        lp_metadata = base_kwargs["metadata"].get("lp", {})
        algebra = GroupAlgebra(
            data["lp_multiplication_table"],
            expression,
            structure_description=str(lp_metadata.get("structure_description", "")),
        )
        relabel = (
            data["lp_qubit_relabelling"].astype(np.int64)
            if bool(data["lp_has_relabelling"])
            else None
        )
        code = cls(
            **base_kwargs,
            group_expression=expression,
            base_a=data["lp_h_a"].astype(bool),
            base_b=data["lp_h_b"].astype(bool),
            algebra=algebra,
            qubit_relabeling=relabel,
        )
        code.validate()
        return code

    def _arrays(self) -> dict[str, Any]:
        """
        The `CSSCode` arrays plus the group expression, the multiplication table, the
        base matrices and the relabeling (the identity when unset).
        """
        arrays = super()._arrays()
        relabel = self.qubit_relabeling
        # The lp_h_* and *_relabelling keys are frozen on-disk names.
        arrays.update(
            {
                "lp_group_expression": np.frombuffer(
                    self.group_expression.encode(), dtype=np.uint8
                ),
                "lp_multiplication_table": self.algebra.multiplication_table,
                "lp_h_a": self.base_a,
                "lp_h_b": self.base_b,
                "lp_has_relabelling": np.array(relabel is not None),
                "lp_qubit_relabelling": (
                    np.arange(self.group_order, dtype=np.int64)
                    if relabel is None
                    else relabel
                ),
            }
        )
        return arrays


def _derived_logicals(
    algebra: GroupAlgebra,
    base_a: BoolMatrix,
    base_b: BoolMatrix,
    hx: BoolMatrix,
    hz: BoolMatrix,
) -> tuple[tuple[BoolMatrix, BoolMatrix], str]:
    """
    The canonical logical basis when it exists and has `k` rows, else
    `gf2.logical_basis`, in GAP ordering, together with its label.
    """
    expected_k = hx.shape[1] - gf2.rank(hx) - gf2.rank(hz)
    logicals = canonical_logicals(algebra, base_a, base_b)
    if logicals is None or logicals[0].shape[0] != expected_k:
        return gf2.logical_basis(hx, hz), LOGICAL_BASIS_GENERIC
    return logicals, LOGICAL_BASIS_CANONICAL


def _physical_index(
    size: int, relabeling: npt.NDArray[np.int64], order: int
) -> npt.NDArray[np.int64]:
    """
    Physical index of every GAP index of an axis of length `size`: position `p` of LP
    block `b` goes to `b * order + relabeling[p]`.
    """
    return np.concatenate([b * order + relabeling for b in range(size // order)])


def _to_physical_order(
    matrix: BoolMatrix,
    relabeling: npt.NDArray[np.int64] | None,
    order: int,
    *,
    rows: bool,
    cols: bool,
) -> BoolMatrix:
    """
    Move the rows and/or columns of a GAP-ordered matrix to physical ordering; the
    input itself is returned when `relabeling` is None.
    """
    if relabeling is None:
        return matrix
    row_idx = (
        _physical_index(matrix.shape[0], relabeling, order)
        if rows
        else np.arange(matrix.shape[0])
    )
    col_idx = (
        _physical_index(matrix.shape[1], relabeling, order)
        if cols
        else np.arange(matrix.shape[1])
    )
    out = np.zeros_like(matrix)
    out[np.ix_(row_idx, col_idx)] = matrix
    return out


def _to_gap_order(
    matrix: npt.NDArray[np.bool_],
    relabeling: npt.ArrayLike | None,
    order: int,
    *,
    rows: bool,
    cols: bool,
) -> BoolMatrix:
    """
    Inverse of `_to_physical_order`: gather the rows and/or columns of a physically
    ordered matrix back into GAP ordering.
    """
    m = np.asarray(matrix, dtype=bool)
    if relabeling is None:
        return m
    perm = np.asarray(relabeling, dtype=np.int64)
    row_idx = (
        _physical_index(m.shape[0], perm, order) if rows else np.arange(m.shape[0])
    )
    col_idx = (
        _physical_index(m.shape[1], perm, order) if cols else np.arange(m.shape[1])
    )
    return m[np.ix_(row_idx, col_idx)]


def _block_coords(
    n_blocks: int, order: int, x_offset: float, y_offset: int
) -> npt.NDArray[np.float64]:
    """
    Coordinates of `n_blocks` LP blocks: position `p` of block `b` at
    `(p + x_offset, y_offset + b)`.
    """
    positions = np.arange(order, dtype=np.float64) + x_offset
    return np.array(
        [(p, float(y_offset + b)) for b in range(n_blocks) for p in positions],
        dtype=np.float64,
    ).reshape(n_blocks * order, 2)


def _support_lists(tensor: npt.NDArray[np.bool_]) -> list[list[list[int]]]:
    """
    Element positions of every entry of a base tensor, the form of the `lp.h_a` and
    `lp.h_b` metadata keys.
    """
    return [
        [[int(t) for t in np.flatnonzero(tensor[i, j])] for j in range(tensor.shape[1])]
        for i in range(tensor.shape[0])
    ]
