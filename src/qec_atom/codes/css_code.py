"""
`CSSCode`: a frozen CSS code with check matrices, paired logical operators,
coordinates and CNOT schedules, its validation, and its `.npz` save and load.
"""

from __future__ import annotations

import dataclasses
import json
import logging
import pathlib
from functools import cached_property
from typing import Any

import numpy as np
import numpy.typing as npt

from qec_atom.codes import gf2
from qec_atom.codes.schedules import (
    Schedule,
    edges_to_schedule,
    greedy_edge_coloring,
    schedule_to_edges,
)

logger = logging.getLogger(__name__)

#: File format version written by `CSSCode.save`.
FORMAT_VERSION = 2
_MATRIX_FIELDS = ("hx", "hz", "lx", "lz")
_COORD_FIELDS = ("qubit_coords", "x_ancilla_coords", "z_ancilla_coords")
#: Field name to `.npz` key; the ancilla keys keep their frozen on-disk names.
_COORD_KEYS = {
    "qubit_coords": "qubit_coords",
    "x_ancilla_coords": "x_stab_coords",
    "z_ancilla_coords": "z_stab_coords",
}


@dataclasses.dataclass(frozen=True, eq=False)
class CSSCode:
    """
    A CSS code: check matrices, a paired logical basis, coordinates, and one CNOT
    schedule per check type.

    `__post_init__` checks only dtypes and shapes; `validate` checks the algebra and
    the schedules, and every public constructor calls it. Instances compare by
    identity (`eq=False`), since array fields have no scalar equality.

    Attributes:
        hx: bool `[mx, n]`, one row per X check.
        hz: bool `[mz, n]`, one row per Z check.
        lx: bool `[k, n]`, X logical operators; row `i` pairs with row `i` of `lz`.
        lz: bool `[k, n]`, Z logical operators, with `lx @ lz.T` the identity.
        qubit_coords: float64 `[n, 2]`, data-qubit coordinates.
        x_ancilla_coords: float64 `[mx, 2]`, X ancilla coordinates.
        z_ancilla_coords: float64 `[mz, 2]`, Z ancilla coordinates.
        x_schedule: CNOT schedule of the X half-round, entry `j` for X check `j`.
        z_schedule: CNOT schedule of the Z half-round, entry `j` for Z check `j`.
        interleaved: True when the X and Z half-rounds share slots, False when all X
            slots run before all Z slots. The teleportation gadgets of the memory
            circuits are oriented for X checks first ("Gadget orientation" in
            `src/qec_atom/experiment/README.md`).
        name: Name of the code, saved with it.
        metadata: JSON-serializable sections saved with the code.

    """

    hx: npt.NDArray[np.bool_]
    hz: npt.NDArray[np.bool_]
    lx: npt.NDArray[np.bool_]
    lz: npt.NDArray[np.bool_]
    qubit_coords: npt.NDArray[np.float64]
    x_ancilla_coords: npt.NDArray[np.float64]
    z_ancilla_coords: npt.NDArray[np.float64]
    x_schedule: Schedule
    z_schedule: Schedule
    interleaved: bool = False
    name: str = "css"
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __post_init__(self) -> None:
        """
        Check dtypes and shapes against `n`, `mx` and `mz`.

        Raises:
            ValueError: On a wrong dtype, shape, or schedule length.

        """
        for field in _MATRIX_FIELDS:
            m = getattr(self, field)
            if not isinstance(m, np.ndarray) or m.dtype != np.bool_ or m.ndim != 2:
                raise ValueError(f"{field} must be a 2-D bool ndarray")
        n = self.n
        for field in _MATRIX_FIELDS:
            if getattr(self, field).shape[1] != n:
                raise ValueError(
                    f"{field} has {getattr(self, field).shape[1]} columns, expected {n}"
                )
        if self.lx.shape[0] != self.lz.shape[0]:
            raise ValueError("lx and lz must have the same number of rows")
        for field, rows in zip(_COORD_FIELDS, (n, self.mx, self.mz)):
            c = getattr(self, field)
            if (
                not isinstance(c, np.ndarray)
                or c.dtype != np.float64
                or c.shape != (rows, 2)
            ):
                raise ValueError(
                    f"{field} must be a float64 ndarray of shape ({rows}, 2)"
                )
        if len(self.x_schedule) != self.mx:
            raise ValueError(
                f"x_schedule has {len(self.x_schedule)} entries, expected {self.mx}"
            )
        if len(self.z_schedule) != self.mz:
            raise ValueError(
                f"z_schedule has {len(self.z_schedule)} entries, expected {self.mz}"
            )

    @property
    def n(self) -> int:
        """
        Number of data qubits, read from `hz` when there are no X checks.
        """
        return int(self.hx.shape[1]) if self.hx.shape[0] else int(self.hz.shape[1])

    @property
    def k(self) -> int:
        """
        Number of logical qubits, the row count of `lx`.
        """
        return int(self.lx.shape[0])

    @property
    def mx(self) -> int:
        """
        Number of X checks.
        """
        return int(self.hx.shape[0])

    @property
    def mz(self) -> int:
        """
        Number of Z checks.
        """
        return int(self.hz.shape[0])

    @cached_property
    def x_supports(self) -> tuple[tuple[int, ...], ...]:
        """
        Data qubits of every X check, sorted ascending (cached).
        """
        return _supports(self.hx)

    @cached_property
    def z_supports(self) -> tuple[tuple[int, ...], ...]:
        """
        Data qubits of every Z check, sorted ascending (cached).
        """
        return _supports(self.hz)

    @cached_property
    def lx_supports(self) -> tuple[tuple[int, ...], ...]:
        """
        Data qubits of every X logical operator, sorted ascending (cached).
        """
        return _supports(self.lx)

    @cached_property
    def lz_supports(self) -> tuple[tuple[int, ...], ...]:
        """
        Data qubits of every Z logical operator, sorted ascending (cached).
        """
        return _supports(self.lz)

    def x_support(self, j: int) -> tuple[int, ...]:
        """
        Data qubits of X check `j`.
        """
        return self.x_supports[j]

    def z_support(self, j: int) -> tuple[int, ...]:
        """
        Data qubits of Z check `j`.
        """
        return self.z_supports[j]

    def lx_support(self, ell: int = 0) -> tuple[int, ...]:
        """
        Data qubits of X logical operator `ell`.
        """
        return self.lx_supports[ell]

    def lz_support(self, ell: int = 0) -> tuple[int, ...]:
        """
        Data qubits of Z logical operator `ell`.
        """
        return self.lz_supports[ell]

    def validate(self) -> None:
        """
        Check the CSS algebra, the coordinates and the CNOT schedules.

        Requires `hx @ hz.T == 0`, `k = n - rank(hx) - rank(hz)`, `hz @ lx.T == 0`,
        `hx @ lz.T == 0`, `lx @ lz.T == I_k`, finite coordinates, and schedules whose
        entry `j` holds exactly the support of check `j` in distinct slots, with no
        data qubit in two CNOTs of one slot. When `interleaved`, the slot rule spans
        both types, and every X and Z check pair must have an even number of shared
        qubits whose X CNOT comes first.

        Raises:
            ValueError: On the first violated condition.

        """
        if gf2.matmul(self.hx, self.hz.T).any():
            raise ValueError("CSS condition violated: hx @ hz.T != 0")
        expected_k = self.n - gf2.rank(self.hx) - gf2.rank(self.hz)
        if self.k != expected_k:
            raise ValueError(
                f"lx/lz have {self.k} rows but n - rank(hx) - rank(hz) = {expected_k}"
            )
        if gf2.matmul(self.hz, self.lx.T).any():
            raise ValueError("lx does not commute with hz")
        if gf2.matmul(self.hx, self.lz.T).any():
            raise ValueError("lz does not commute with hx")
        if not np.array_equal(
            gf2.matmul(self.lx, self.lz.T), np.eye(self.k, dtype=bool)
        ):
            raise ValueError("lx @ lz.T is not the identity")
        if not np.all(
            np.isfinite(np.concatenate([getattr(self, f) for f in _COORD_FIELDS]))
        ):
            raise ValueError("coordinates must be finite")
        _check_schedule(self.hx, self.x_schedule, "x_schedule")
        _check_schedule(self.hz, self.z_schedule, "z_schedule")
        _check_slots(self.x_schedule, "x_schedule")
        _check_slots(self.z_schedule, "z_schedule")
        if self.interleaved:
            _check_slots(self.x_schedule + self.z_schedule, "interleaved x/z schedule")
            _check_interleaved_commutation(self.x_schedule, self.z_schedule)

    @classmethod
    def from_check_matrices(
        cls,
        hx: npt.ArrayLike,
        hz: npt.ArrayLike,
        *,
        name: str = "css",
        lx: npt.ArrayLike | None = None,
        lz: npt.ArrayLike | None = None,
        qubit_coords: npt.ArrayLike | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> CSSCode:
        """
        Build and validate a code from its check matrices, with serial
        `greedy_edge_coloring` schedules.

        Data qubit `q` sits at `(q, 0)`, X ancilla `j` at `(n + j, 2)` and Z ancilla
        `j` at `(n + j, -2)` unless `qubit_coords` is given.

        Args:
            hx: X checks as a 2-D 0/1 array-like, reduced mod 2; an empty `hx` may
                have any column count.
            hz: Z checks, likewise.
            name: Code name.
            lx: X logical operators; when `lx` and `lz` are both None they are
                derived with `gf2.logical_basis`.
            lz: Z logical operators, supplied together with `lx`.
            qubit_coords: `[n, 2]` data-qubit coordinates.
            metadata: Copied into the code.

        Raises:
            ValueError: If the inputs are inconsistent or the code fails `validate`.

        """
        hx_m = _to_bool_matrix(hx)
        hz_m = _to_bool_matrix(hz)
        n = hx_m.shape[1] if hx_m.shape[0] else hz_m.shape[1]
        hx_m = hx_m.reshape(-1, n) if hx_m.size == 0 else hx_m
        hz_m = hz_m.reshape(-1, n) if hz_m.size == 0 else hz_m
        if hx_m.shape[1] != hz_m.shape[1]:
            raise ValueError(
                "hx and hz disagree on the number of columns: "
                f"{hx_m.shape[1]} vs {hz_m.shape[1]}"
            )
        if gf2.matmul(hx_m, hz_m.T).any():
            raise ValueError("CSS condition violated: hx @ hz.T != 0")
        if (lx is None) != (lz is None):
            raise ValueError("supply both lx and lz or neither")
        if lx is None or lz is None:
            lx_m, lz_m = gf2.logical_basis(hx_m, hz_m)
        else:
            lx_m, lz_m = _to_bool_matrix(lx), _to_bool_matrix(lz)
        coords = (
            np.stack([np.arange(n, dtype=np.float64), np.zeros(n)], axis=1)
            if qubit_coords is None
            else np.asarray(qubit_coords, dtype=np.float64)
        )
        mx, mz = hx_m.shape[0], hz_m.shape[0]
        x_coords = np.stack(
            [n + np.arange(mx, dtype=np.float64), np.full(mx, 2.0)], axis=1
        )
        z_coords = np.stack(
            [n + np.arange(mz, dtype=np.float64), np.full(mz, -2.0)], axis=1
        )
        code = cls(
            hx=hx_m,
            hz=hz_m,
            lx=lx_m,
            lz=lz_m,
            qubit_coords=coords,
            x_ancilla_coords=x_coords,
            z_ancilla_coords=z_coords,
            x_schedule=greedy_edge_coloring(hx_m),
            z_schedule=greedy_edge_coloring(hz_m),
            name=name,
            metadata=dict(metadata or {}),
        )
        code.validate()
        return code

    def save(self, path: str | pathlib.Path) -> pathlib.Path:
        """
        Save the code as one `.npz` file, appending `.npz` to `path` when missing.

        Returns:
            The path written.

        Raises:
            TypeError: If `metadata` is not JSON-serializable.

        """
        target = _with_suffix(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, **self._arrays())
        return target

    @classmethod
    def load(cls, path: str | pathlib.Path) -> CSSCode:
        """
        Load and validate a code file as a plain `CSSCode`; the extra keys of a
        `LiftedProductCode` file are ignored and `format_version` is not checked.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If the arrays fail the shape checks or `validate`.

        """
        data = load_code_arrays(path)
        code_class = bytes(data["code_class"]).decode()
        if code_class != cls.__name__:
            logger.info(
                "Loading %s file as %s; extra structure is ignored",
                code_class,
                cls.__name__,
            )
        code = cls(**cls._base_kwargs(data))
        code.validate()
        return code

    def _arrays(self) -> dict[str, Any]:
        """
        The `.npz` arrays of this code; strings and the JSON metadata become uint8
        byte arrays.
        """
        return {
            "code_class": np.frombuffer(type(self).__name__.encode(), dtype=np.uint8),
            "format_version": np.array(FORMAT_VERSION, dtype=np.int64),
            **{f: getattr(self, f) for f in _MATRIX_FIELDS},
            **{_COORD_KEYS[f]: getattr(self, f) for f in _COORD_FIELDS},
            "x_schedule_edges": schedule_to_edges(self.x_schedule),
            "z_schedule_edges": schedule_to_edges(self.z_schedule),
            "interleaved": np.array(self.interleaved),
            "name": np.frombuffer(self.name.encode(), dtype=np.uint8),
            "metadata": np.frombuffer(
                json.dumps(self.metadata).encode(), dtype=np.uint8
            ),
        }

    @staticmethod
    def _base_kwargs(data: Any) -> dict[str, Any]:
        """
        Keyword arguments of the `CSSCode` fields, read from an opened code file.
        """
        kwargs: dict[str, Any] = {f: data[f].astype(bool) for f in _MATRIX_FIELDS}
        kwargs.update(
            {f: data[_COORD_KEYS[f]].astype(np.float64) for f in _COORD_FIELDS}
        )
        kwargs["x_schedule"] = edges_to_schedule(
            data["x_schedule_edges"], kwargs["hx"].shape[0]
        )
        kwargs["z_schedule"] = edges_to_schedule(
            data["z_schedule_edges"], kwargs["hz"].shape[0]
        )
        kwargs["interleaved"] = bool(data["interleaved"])
        kwargs["name"] = bytes(data["name"]).decode()
        kwargs["metadata"] = json.loads(bytes(data["metadata"]).decode())
        return kwargs


def _supports(m: npt.NDArray[np.bool_]) -> tuple[tuple[int, ...], ...]:
    return tuple(tuple(int(q) for q in np.flatnonzero(row)) for row in m)


def _to_bool_matrix(a: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    return gf2.as_bool_matrix(a)


def _check_schedule(h: npt.NDArray[np.bool_], schedule: Schedule, label: str) -> None:
    """
    Raise `ValueError` unless entry `j` of `schedule` holds each qubit of row `j` of
    `h` once, and no other qubit, and uses each slot once.
    """
    for j, entries in enumerate(schedule):
        qubits = sorted(q for _, q in entries)
        if qubits != [int(q) for q in np.flatnonzero(h[j])]:
            raise ValueError(
                f"{label}[{j}] does not hold each qubit of the check support once "
                "and no other qubit"
            )
        slots = [slot for slot, _ in entries]
        if len(slots) != len(set(slots)):
            raise ValueError(f"{label}[{j}] uses a slot twice")


def _check_slots(schedule: Schedule, label: str) -> None:
    """
    Raise `ValueError` if a data qubit takes part in two CNOTs of one slot across the
    entries of `schedule`.
    """
    busy: dict[int, set[int]] = {}
    for entries in schedule:
        for slot, q in entries:
            if q in busy.setdefault(slot, set()):
                raise ValueError(
                    f"{label}: qubit {q} takes part in two CNOTs in slot {slot}"
                )
            busy[slot].add(q)


def _check_interleaved_commutation(x_schedule: Schedule, z_schedule: Schedule) -> None:
    """
    Raise `ValueError` if an X and a Z ancilla measurement anticommute when the two
    half-rounds share slots.

    Back-propagating X check `a` picks up an X on Z ancilla `b` for every shared qubit
    whose Z CNOT comes first. The shared count is even (`hx @ hz.T == 0`), so the
    parity of qubits whose X CNOT comes first decides commutation.
    """
    z_slots = [{q: slot for slot, q in entries} for entries in z_schedule]
    for a, entries in enumerate(x_schedule):
        x_slots = {q: slot for slot, q in entries}
        for b, slots_b in enumerate(z_slots):
            shared = x_slots.keys() & slots_b.keys()
            x_first = sum(x_slots[q] < slots_b[q] for q in shared)
            if x_first % 2:
                raise ValueError(
                    f"interleaved x/z schedule: X check {a} and Z check {b} share "
                    f"{len(shared)} qubits and the X CNOTs precede the Z CNOTs on "
                    f"{x_first} of them; an odd count makes the two measurements "
                    "anticommute, so the detectors would not be deterministic"
                )


def _with_suffix(path: str | pathlib.Path) -> pathlib.Path:
    """
    `path` with `.npz` appended, unless it already ends in `.npz`.
    """
    p = pathlib.Path(path)
    return p if p.suffix == ".npz" else p.with_name(p.name + ".npz")


def load_code_arrays(path: str | pathlib.Path) -> Any:
    """
    Open a code file with `allow_pickle=False` and return its `NpzFile`; `.npz` is
    appended to `path` when missing.

    Raises:
        FileNotFoundError: If the file does not exist.

    """
    target = _with_suffix(path)
    if not target.exists():
        raise FileNotFoundError(f"code file not found: {target}")
    return np.load(target, allow_pickle=False)
