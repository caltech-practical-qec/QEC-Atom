"""
`GroupAlgebra`: a finite group given by its multiplication table in a fixed element
ordering, F_2[G] arithmetic as numpy gathers, and the group dump `.npz` it is saved to
and loaded from. `scripts/group_dump.g` and `scripts/pack_group_dump.py` build a dump
from GAP for any finite group; nothing here runs GAP.
"""

from __future__ import annotations

import pathlib
import re
from collections.abc import Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from qec_atom.codes.gf2 import BoolMatrix

#: The checkout's group dumps, `data/groups/` at the repository root. The wheel holds
#: none; with another install, pass a directory to `from_expression`, `from_table`.
GROUP_DUMP_DIR = pathlib.Path(__file__).resolve().parents[3] / "data" / "groups"
#: Format version of the group dumps `GroupAlgebra.save` writes and `load` reads.
GROUP_DUMP_FORMAT_VERSION = 1
#: Element ordering of GAP's `AsSSortedList(G)`, the one code files store.
ORDERING_SORTED = "sorted"
#: Element ordering `x^i y^j -> i * m + j` of a direct product of two cyclic groups
#: with generators `x`, `y` of orders `l`, `m`; the physical ordering of bivariate
#: bicycle codes.
ORDERING_MONOMIAL = "monomial"
ORDERINGS = (ORDERING_SORTED, ORDERING_MONOMIAL)

#: A base matrix: a bool `[m, n, |G|]` coefficient tensor, or nested lists in which
#: entry `(i, j)` lists the element positions of its terms.
BaseMatrixSpec = npt.NDArray[np.bool_] | Sequence[Sequence[Sequence[int]]]

_NON_ALPHANUMERIC = re.compile(r"[^a-z0-9]+")


def group_dump_name(expression: str, ordering: str) -> str:
    """
    File name `<slug>__<ordering>.npz` of a group dump, the slug being the lowercased
    expression with each run of non-alphanumerics replaced by `_`, ends stripped.
    """
    slug = _NON_ALPHANUMERIC.sub("_", expression.lower()).strip("_")
    return f"{slug}__{ordering}.npz"


class GroupAlgebra:
    """
    A finite group indexed by element position in one fixed ordering, with F_2[G]
    arithmetic on bool `[|G|]` coefficient vectors.

    The ordering fixes every qubit index of a lifted product, so a code file saves
    the multiplication table.

    Attributes:
        expression: GAP source of the group, a label only; nothing evaluates it.
        structure_description: GAP's `StructureDescription` (`"C12 x C6"`), or "".
        ordering: `ORDERING_SORTED` or `ORDERING_MONOMIAL`, of every array here.
        order: The group order `|G|`.
        multiplication_table: uint32 `[|G|, |G|]`, `(g, h)` -> position of `g h`.
        identity_index: Position of the identity.
        inverse_map: int64 `[|G|]`, `g` -> position of the inverse of `g`.
        generators: int64 generator positions (a direct product's: each factor's
            first; else GAP's `GeneratorsOfGroup`); empty when unknown.
        irreps: complex128 `[|G|, d, d]` per irrep, in GAP's order, not unitarized
            for `d > 1`; None when unknown.
        minimal_generating_set: int64 positions of GAP's `MinimalGeneratingSet`;
            None when unknown (GAP computes it for solvable groups only).

    """

    def __init__(
        self,
        multiplication_table: npt.ArrayLike,
        expression: str,
        *,
        structure_description: str = "",
        generators: npt.ArrayLike = (),
        irreps: Sequence[npt.ArrayLike] | None = None,
        minimal_generating_set: npt.ArrayLike | None = None,
        ordering: str = ORDERING_SORTED,
    ) -> None:
        """
        Validate the table and the optional arrays and derive the identity and the
        inverses.

        Raises:
            ValueError: If the table is not that of a group, an optional array does
                not fit it, or `ordering` is not in `ORDERINGS`.

        """
        table = _checked_table(multiplication_table)
        self.order: int = int(table.shape[0])
        self.expression = expression
        self.structure_description = structure_description
        if ordering not in ORDERINGS:
            raise ValueError(f"ordering must be one of {ORDERINGS}, got {ordering!r}")
        self.ordering = ordering
        self.multiplication_table: npt.NDArray[np.uint32] = table.astype(np.uint32)
        self.identity_index: int = _identity(table)
        self.inverse_map: npt.NDArray[np.int64] = np.argmax(
            table == self.identity_index, axis=1
        ).astype(np.int64)
        self.generators = self._positions(generators, "generators")
        self.minimal_generating_set = (
            None
            if minimal_generating_set is None
            else self._positions(minimal_generating_set, "minimal_generating_set")
        )
        self.irreps: tuple[npt.NDArray[np.complex128], ...] | None = (
            None if irreps is None else self._checked_irreps(irreps)
        )

    @property
    def is_abelian(self) -> bool:
        """
        Whether the group is abelian: the multiplication table equals its transpose.
        """
        table = self.multiplication_table
        return bool(np.array_equal(table, table.T))

    @classmethod
    def load(cls, path: str | pathlib.Path) -> GroupAlgebra:
        """
        Load a group dump.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: On another format version, inconsistent `irrep_dims` and
                `irreps`, or arrays the constructor rejects.

        """
        with np.load(path, allow_pickle=False) as data:
            version = int(data["format_version"])
            if version != GROUP_DUMP_FORMAT_VERSION:
                raise ValueError(
                    f"{path} has group dump format version {version}; expected "
                    f"{GROUP_DUMP_FORMAT_VERSION}"
                )
            return cls(
                data["multiplication_table"],
                _decode(data["expression"]),
                structure_description=_decode(data["structure_description"]),
                generators=data["generators"],
                irreps=_unstacked_irreps(data, path),
                minimal_generating_set=(
                    data["minimal_generating_set"]
                    if "minimal_generating_set" in data
                    else None
                ),
                ordering=_decode(data["ordering"]),
            )

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        """
        Save this algebra as a group dump; strings become uint8 byte arrays.

        The irreps are saved as `irrep_dims`, int64 `[n_irreps]`, and `irreps`,
        complex128 `[sum_k d_k^2, |G|]` whose rows for irrep `k` are its matrix
        entries in row-major order. Keys whose value is None are left out.

        Returns:
            The path written.

        """
        target = pathlib.Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        # Any: numpy's stub checks every ** keyword against `allow_pickle: bool`.
        arrays: dict[str, Any] = {
            "format_version": np.array(GROUP_DUMP_FORMAT_VERSION, dtype=np.int64),
            "expression": _encode(self.expression),
            "ordering": _encode(self.ordering),
            "structure_description": _encode(self.structure_description),
            "multiplication_table": self.multiplication_table,
            "generators": self.generators,
        }
        if self.irreps is not None:
            arrays["irrep_dims"] = np.array(
                [rho.shape[1] for rho in self.irreps], dtype=np.int64
            )
            arrays["irreps"] = np.concatenate(
                [rho.reshape(self.order, -1).T for rho in self.irreps]
            )
        if self.minimal_generating_set is not None:
            arrays["minimal_generating_set"] = self.minimal_generating_set
        with target.open("wb") as handle:
            np.savez_compressed(handle, **arrays)
        return target

    @classmethod
    def from_expression(
        cls,
        expression: str,
        ordering: str = ORDERING_SORTED,
        directory: str | pathlib.Path = GROUP_DUMP_DIR,
    ) -> GroupAlgebra:
        """
        Load the group dump `group_dump_name(expression, ordering)` from `directory`.

        Args:
            expression: GAP source of the group, as the dump records it.
            ordering: Element ordering, one of `ORDERINGS`.
            directory: Directory to search.

        Raises:
            ValueError: If `ordering` is unknown or the dump is missing.

        """
        if ordering not in ORDERINGS:
            raise ValueError(f"ordering must be one of {ORDERINGS}, got {ordering!r}")
        path = pathlib.Path(directory) / group_dump_name(expression, ordering)
        if not path.exists():
            raise ValueError(
                f"no group dump of {expression} in the {ordering} ordering in "
                f"{directory}; build one with scripts/group_dump.g and "
                "scripts/pack_group_dump.py"
            )
        return cls.load(path)

    @classmethod
    def from_table(
        cls, table: npt.ArrayLike, directory: str | pathlib.Path = GROUP_DUMP_DIR
    ) -> GroupAlgebra:
        """
        Load the group dump in `directory` whose multiplication table equals
        `table`, in any element ordering.

        Args:
            table: The multiplication table to look up.
            directory: Directory to search.

        Raises:
            ValueError: If no group dump in `directory` has this table.

        """
        target = np.asarray(table)
        for path in sorted(pathlib.Path(directory).glob("*.npz")):
            with np.load(path, allow_pickle=False) as data:
                candidate = data["multiplication_table"]
            if np.array_equal(candidate, target):
                return cls.load(path)
        raise ValueError(
            f"no group dump in {directory} has this multiplication table (|G| = "
            f"{target.shape[0] if target.ndim else 0}); build one with "
            "scripts/group_dump.g and scripts/pack_group_dump.py"
        )

    def left_regular(self, a: npt.ArrayLike) -> BoolMatrix:
        """
        Left regular representation `L(a)`, the matrix of `k -> a k` on F_2[G].

        Args:
            a: bool `[|G|]` coefficient vector of a ring element.

        Returns:
            bool `[|G|, |G|]`, column `h` the coefficient vector of `a h`.

        """
        coeffs = self._coefficients(a)
        cols = np.arange(self.order)
        out = np.zeros((self.order, self.order), dtype=bool)
        for g in np.flatnonzero(coeffs):
            out[self.multiplication_table[g], cols] ^= True
        return out

    def right_regular(self, a: npt.ArrayLike) -> BoolMatrix:
        """
        Right regular representation `R(a)`, the matrix of `k -> k a*` on F_2[G] with
        `a*` the involution of `a`; a single element `g` maps `k` to `k inv(g)`. With
        this convention `R` is a homomorphism and `R(a*) = R(a).T`.

        Args:
            a: bool `[|G|]` coefficient vector of a ring element.

        Returns:
            bool `[|G|, |G|]`, column `h` the coefficient vector of `h a*`.

        """
        coeffs = self._coefficients(a)
        cols = np.arange(self.order)
        out = np.zeros((self.order, self.order), dtype=bool)
        for g in np.flatnonzero(coeffs):
            out[self.multiplication_table[:, self.inverse_map[g]], cols] ^= True
        return out

    def involution(self, a: npt.ArrayLike) -> npt.NDArray[np.bool_]:
        """
        Involution `a*`, whose coefficient of `g` is the coefficient of `inv(g)` in
        `a`; `L(a*) = L(a).T` and `R(a*) = R(a).T`.
        """
        return self._coefficients(a)[self.inverse_map]

    def parse_base_matrix(self, spec: BaseMatrixSpec) -> npt.NDArray[np.bool_]:
        """
        Coerce a base matrix to a bool `[m, n, |G|]` coefficient tensor. A bool
        ndarray of that shape is copied; otherwise `spec[i][j]` lists the terms of
        entry `(i, j)`, each an element position in `[0, |G|)`, and repeated terms
        cancel.

        Raises:
            ValueError: On a malformed tensor, ragged rows, or an invalid term.

        """
        if isinstance(spec, np.ndarray):
            if spec.ndim != 3 or spec.shape[2] != self.order or spec.dtype != np.bool_:
                raise ValueError(
                    "base matrix tensor must be bool with trailing dimension equal "
                    f"to the group order {self.order}, got {spec.dtype} {spec.shape}"
                )
            return spec.copy()
        n = len(spec[0]) if spec else 0
        out = np.zeros((len(spec), n, self.order), dtype=bool)
        for i, row in enumerate(spec):
            if len(row) != n:
                raise ValueError("base matrix rows must have equal length")
            for j, entry in enumerate(row):
                for term in entry:
                    out[i, j, self._position(term)] ^= True
        return out

    def validate_table(self, table: npt.ArrayLike) -> None:
        """
        Raise unless `table` equals this group's multiplication table.

        Raises:
            ValueError: If the tables differ.

        """
        if not np.array_equal(np.asarray(table), self.multiplication_table):
            raise ValueError(
                f"saved multiplication table does not match {self.expression} in "
                f"the {self.ordering} ordering"
            )

    def _positions(self, values: npt.ArrayLike, name: str) -> npt.NDArray[np.int64]:
        """
        `values` as an int64 vector of element positions; raises `ValueError` on a
        position outside `[0, |G|)`.
        """
        positions = np.array(values, dtype=np.int64).reshape(-1)
        if ((positions < 0) | (positions >= self.order)).any():
            raise ValueError(
                f"{name} holds a position outside [0, {self.order}): "
                f"{positions.tolist()}"
            )
        return positions

    def _checked_irreps(
        self, irreps: Sequence[npt.ArrayLike]
    ) -> tuple[npt.NDArray[np.complex128], ...]:
        """
        `irreps` as complex128 arrays; raises `ValueError` when there is none or one
        is not `[|G|, d, d]` with `d >= 1`.
        """
        if len(irreps) == 0:
            raise ValueError("irreps must hold at least one irrep")
        out = []
        for k, rho in enumerate(irreps):
            matrices = np.array(rho, dtype=np.complex128)
            shape = matrices.shape
            if (
                len(shape) != 3
                or shape[0] != self.order
                or shape[1] != shape[2]
                or shape[1] == 0
            ):
                raise ValueError(
                    f"irrep {k} must have shape ({self.order}, d, d) with d >= 1, got "
                    f"{shape}"
                )
            out.append(matrices)
        return tuple(out)

    def _position(self, term: object) -> int:
        """
        Element position of a base-matrix term; raises `ValueError` unless it is an
        integer in `[0, |G|)`.
        """
        if not isinstance(term, (int, np.integer)) or isinstance(term, bool):
            raise ValueError(f"base matrix term {term!r} is not an integer position")
        if not 0 <= int(term) < self.order:
            raise ValueError(
                f"element position {term} out of range for group order {self.order}"
            )
        return int(term)

    def _coefficients(self, a: npt.ArrayLike) -> npt.NDArray[np.bool_]:
        """
        `a` as a bool `[|G|]` coefficient vector; raises `ValueError` on another shape.
        """
        coeffs = np.asarray(a, dtype=bool)
        if coeffs.shape != (self.order,):
            raise ValueError(
                f"ring element must have shape ({self.order},), got {coeffs.shape}"
            )
        return coeffs


def _checked_table(multiplication_table: npt.ArrayLike) -> npt.NDArray[np.int64]:
    """
    The table as int64 after checking that it is the multiplication table of a group;
    raises `ValueError` otherwise. Associativity is checked one left factor at a time,
    so memory stays `O(|G|^2)`.
    """
    raw = np.asarray(multiplication_table)
    if raw.ndim != 2 or raw.shape[0] != raw.shape[1] or raw.shape[0] == 0:
        raise ValueError(
            f"multiplication table must be square and non-empty, got {raw.shape}"
        )
    if not np.issubdtype(raw.dtype, np.integer):
        raise ValueError(f"multiplication table must be integer, got {raw.dtype}")
    table = raw.astype(np.int64)
    n = table.shape[0]
    if table.min() < 0 or table.max() >= n:
        raise ValueError(f"multiplication table entries must be in range [0, {n})")
    expected = np.arange(n)
    if not (np.sort(table, axis=1) == expected).all():
        raise ValueError("a row of the multiplication table is not a permutation")
    if not (np.sort(table, axis=0) == expected[:, None]).all():
        raise ValueError("a column of the multiplication table is not a permutation")
    _identity(table)
    for a in range(n):
        # (a b) c == a (b c) for every b, c.
        if not np.array_equal(table[table[a]], table[a][table]):
            raise ValueError("the multiplication table is not associative")
    return table


def _identity(table: npt.NDArray[np.int64]) -> int:
    """
    Position of the identity of a table whose rows and columns are permutations;
    raises `ValueError` when there is none.
    """
    expected = np.arange(table.shape[0])
    rows = np.flatnonzero((table == expected).all(axis=1))
    cols = np.flatnonzero((table == expected[:, None]).all(axis=0))
    common = np.intersect1d(rows, cols)
    if common.size == 0:
        raise ValueError("the multiplication table has no identity")
    return int(common[0])


def _unstacked_irreps(
    data: np.lib.npyio.NpzFile, path: str | pathlib.Path
) -> list[npt.NDArray[np.complex128]] | None:
    """
    The irreps of an open group dump as `[|G|, d, d]` arrays, rebuilt from
    `irrep_dims` and the stacked `irreps`, or None when the dump holds neither;
    raises `ValueError` when the two disagree.
    """
    if "irrep_dims" not in data and "irreps" not in data:
        return None
    if "irrep_dims" not in data or "irreps" not in data:
        raise ValueError(f"{path} holds only one of irrep_dims and irreps")
    dims, stacked = data["irrep_dims"], data["irreps"]
    if (
        dims.ndim != 1
        or not np.issubdtype(dims.dtype, np.integer)
        or (dims < 1).any()
        or stacked.ndim != 2
        or int((dims.astype(np.int64) ** 2).sum()) != stacked.shape[0]
    ):
        raise ValueError(
            f"{path}: irrep_dims {dims.tolist()} do not fit irreps of shape "
            f"{stacked.shape}"
        )
    out = []
    start = 0
    for d in dims.tolist():
        rows = stacked[start : start + d * d]
        out.append(rows.T.reshape(stacked.shape[1], d, d))
        start += d * d
    return out


def _encode(text: str) -> npt.NDArray[np.uint8]:
    """
    A string as a uint8 byte array, the way code files store strings.
    """
    return np.frombuffer(text.encode(), dtype=np.uint8)


def _decode(array: npt.NDArray[np.uint8]) -> str:
    """
    Inverse of `_encode`.
    """
    return bytes(array).decode()
