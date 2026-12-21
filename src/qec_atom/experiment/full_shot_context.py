"""
`FullShotContext`: one memory experiment as the full-shot samplers run it, with the
role of each qubit, detector, ancilla measurement and readout. `from_circuit` builds
the context of a circuit the builder did not emit.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Literal

import numpy as np
import numpy.typing as npt
import stim
from scipy.sparse import csr_matrix

from qec_atom.circuit_maps import (
    build_m2d_matrix,
    build_obs_supp_matrix,
    detector_coordinates,
    position_rounds,
)
from qec_atom.codes.css_code import CSSCode
from qec_atom.experiment.circuit_builder import Basis
from qec_atom.experiment.circuit_params import MemoryCircuitParams

#: Type of a check: a row of `hx` ("X") or of `hz` ("Z").
CheckType = Literal["X", "Z"]
#: Role of a readout: the live block's teleportation readout ("teleport"), spare 1's in
#: the Knill gadget ("partner"), or the final data readout ("final").
ReadoutRole = Literal["teleport", "partner", "final"]
#: Kind of a qubit: a data qubit of a code instance, an ancilla of an X or a Z check,
#: or a qubit outside the code (a flag, a spare).
QubitKind = Literal["data", "x_ancilla", "z_ancilla", "other"]
#: `check` of a detector or an ancilla measurement that compares no check of the code.
NO_CHECK = -1
#: `code_index` of a qubit in no code instance: an ancilla, or a qubit outside the code.
NO_CODE = -1
#: Check type of each detector coordinate `type`.
_CHECK_TYPE: dict[float, CheckType] = {0.0: "X", 1.0: "Z"}
_CONTEXT_FILE = "context.json"
_CIRCUIT_FILE = "circuit.stim"
_CODE_FILE = "code.npz"


@dataclasses.dataclass(frozen=True)
class DetectorInfo:
    """
    One `DETECTOR` of a memory-experiment circuit, in circuit order.

    Attributes:
        round: Round of the detector, from 1 to `R`, or the readout round `R + 1`.
        check_type: Type of the check the detector compares.
        check: Index of the check within its type, a row of `hx` or `hz`; `NO_CHECK`
            for a detector that compares no check of the code.
        meas: The measurements whose parity the detector is, sorted.

    """

    round: int
    check_type: CheckType
    check: int
    meas: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class AncillaInfo:
    """
    One ancilla measurement of a memory-experiment circuit, in measurement order.

    Attributes:
        meas: Absolute measurement index (0-based, in stim order).
        round: Round of the measurement, from 1 to `R`.
        check_type: Type of the measured check.
        check: Index of the check within its type, a row of `hx` or `hz`.

    """

    meas: int
    round: int
    check_type: CheckType
    check: int


@dataclasses.dataclass(frozen=True)
class ReadoutInfo:
    """
    One transversal readout of a whole code instance: a teleportation readout or the
    final data readout.

    Attributes:
        role: Which readout this is.
        round: Round of the readout: the teleportation round for a teleportation
            readout, the readout round `R + 1` for the final data readout.
        basis: Basis the readout measures, which a gate name no longer shows when the
            readout is realized as `H`, `TICK`, `M` in a non-native basis.
        qubits: Stim qubit indices of the code instance, parallel to `meas`.
        meas: Absolute measurement index of each qubit in `qubits`.

    """

    role: ReadoutRole
    round: int
    basis: Basis
    qubits: tuple[int, ...]
    meas: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class QubitRole:
    """
    The role of one stim qubit.

    Attributes:
        kind: Data qubit, X or Z ancilla, or a qubit outside the code.
        index: Position within its kind: the data qubit's column of the code, or the
            ancilla's check; -1 for a qubit outside the code.
        code_index: Code instance of a data qubit (0 the live block, 1 and 2 the
            spares); `NO_CODE` for an ancilla or a qubit outside the code.

    """

    kind: QubitKind
    index: int
    code_index: int


@dataclasses.dataclass(frozen=True)
class FullShotContext:
    """
    One memory experiment as the full-shot samplers run it. A context holds no unit
    structure; units exist only for windows.

    Attributes:
        code: The code.
        params: The experiment.
        circuit: The noisy circuit the samplers run, lossy or lossless.
        qubit_roles: One `QubitRole` per stim qubit.
        detectors: One `DetectorInfo` per `DETECTOR`, in circuit order.
        ancillas: One `AncillaInfo` per ancilla measurement, in measurement order.
        readouts: One `ReadoutInfo` per readout, in circuit order; the final data
            readout is last.
        observables: Per observable, the sorted measurements whose XOR is its
            `OBSERVABLE_INCLUDE`, the Pauli frame included.

    """

    code: CSSCode
    params: MemoryCircuitParams
    circuit: stim.Circuit
    qubit_roles: tuple[QubitRole, ...]
    detectors: tuple[DetectorInfo, ...]
    ancillas: tuple[AncillaInfo, ...]
    readouts: tuple[ReadoutInfo, ...]
    observables: tuple[tuple[int, ...], ...]

    def validate(self) -> None:
        """
        Check the tables against the circuit.

        Raises:
            ValueError: When a table disagrees with the circuit or with
                `params.num_rounds`, detector coordinates are not exactly
                `(x, y, round, type)`, or a measurement is claimed twice.

        """
        circuit = self.circuit
        coords = detector_coordinates(circuit)
        self._check_detectors(coords, build_m2d_matrix(circuit).tocsr())
        self._check_observables(build_obs_supp_matrix(circuit).tocsr())
        if circuit.num_detectors:
            rounds = coords[:, 2].astype(np.int64)
            position_rounds(circuit, rounds)
            self._check_rounds(int(rounds.min()), int(rounds.max()))
        self._check_measurements(circuit.num_measurements)
        if len(self.qubit_roles) != circuit.num_qubits:
            raise ValueError(
                f"qubit_roles cover {len(self.qubit_roles)} qubits but the circuit "
                f"has {circuit.num_qubits}."
            )

    def _check_detectors(
        self, coords: npt.NDArray[np.float64], m2d: csr_matrix
    ) -> None:
        """Check every `DetectorInfo` against the circuit's detector of its index."""
        if len(self.detectors) != coords.shape[0]:
            raise ValueError(
                f"the context holds {len(self.detectors)} detectors but the circuit "
                f"declares {coords.shape[0]}."
            )
        for index, detector in enumerate(self.detectors):
            round_, check_type = int(coords[index, 2]), _CHECK_TYPE[coords[index, 3]]
            if (detector.round, detector.check_type) != (round_, check_type):
                raise ValueError(
                    f"detector {index} is listed in round {detector.round} of type "
                    f"{detector.check_type}, but the circuit's detector {index} is in "
                    f"round {round_} of type {check_type}."
                )
            row = _row(m2d, index)
            if detector.meas != row:
                raise ValueError(
                    f"detector {index} lists the measurements {detector.meas}, but "
                    f"the circuit's detector {index} depends on {row}."
                )

    def _check_rounds(self, first: int, last: int) -> None:
        """
        Check that the detector rounds fit `params.num_rounds`: every round lies in
        `[1, num_rounds + 1]`, and the last is at least `num_rounds`, since a memory
        whose readout measures no check (a repetition code in X) has no detector in
        the readout round.
        """
        num_rounds = self.params.num_rounds
        if first < 1 or last > num_rounds + 1 or last < num_rounds:
            raise ValueError(
                f"params.num_rounds={num_rounds}, but the detector rounds run from "
                f"{first} to {last}; they must lie in [1, num_rounds + 1] and reach "
                "num_rounds."
            )

    def _check_observables(self, obs_supp: csr_matrix) -> None:
        """Check every observable against its row of the observable support."""
        if len(self.observables) != obs_supp.shape[0]:
            raise ValueError(
                f"the context holds {len(self.observables)} observables but the "
                f"circuit declares {obs_supp.shape[0]}."
            )
        for index, observable in enumerate(self.observables):
            row = _row(obs_supp, index)
            if tuple(observable) != row:
                raise ValueError(
                    f"observable {index} lists the measurements {observable}, but "
                    f"the circuit's observable {index} includes {row}."
                )

    def _check_measurements(self, num_measurements: int) -> None:
        """Check that ancillas and readouts claim distinct, existing measurements."""
        claimed = [ancilla.meas for ancilla in self.ancillas]
        claimed += [meas for readout in self.readouts for meas in readout.meas]
        seen: set[int] = set()
        for meas in claimed:
            if not 0 <= meas < num_measurements:
                raise ValueError(
                    f"measurement {meas} is out of range: the circuit has "
                    f"{num_measurements} measurements."
                )
            if meas in seen:
                raise ValueError(
                    f"measurement {meas} is claimed more than once by the ancillas "
                    "and readouts."
                )
            seen.add(meas)

    @classmethod
    def from_circuit(
        cls,
        circuit: stim.Circuit,
        code: CSSCode,
        params: MemoryCircuitParams,
        *,
        qubit_roles: Sequence[QubitRole],
        ancillas: Sequence[AncillaInfo] = (),
        readouts: Sequence[ReadoutInfo] = (),
    ) -> FullShotContext:
        """
        Build the context of a circuit the builder did not emit. A detector's round
        and type come from its coordinates, its check from the code's ancilla
        coordinates of that type (`NO_CHECK` when none matches), and its measurements
        from `build_m2d_matrix`.

        Args:
            circuit: The circuit, noise included, with `(x, y, round, type)` detector
                coordinates.
            code: The code the circuit measures.
            params: Memory basis, round count and circuit type of the circuit.
            qubit_roles: The role of every qubit of the circuit, by qubit index.
            ancillas: The ancilla measurements, when the caller knows them.
            readouts: The readouts, when the caller knows them.

        Returns:
            The validated context.

        Raises:
            TypeError: When `circuit` is not a `stim.Circuit`.
            ValueError: When two checks of one type share coordinates, or as
                `validate`.

        """
        if not isinstance(circuit, stim.Circuit):
            raise TypeError(f"expected a stim.Circuit, got {type(circuit).__name__}")
        coords = detector_coordinates(circuit)
        m2d = build_m2d_matrix(circuit).tocsr()
        checks = {
            "X": _check_of_coordinates(code.x_ancilla_coords, "X"),
            "Z": _check_of_coordinates(code.z_ancilla_coords, "Z"),
        }
        detectors = []
        for index, (x, y, round_, kind) in enumerate(coords):
            check_type = _CHECK_TYPE[float(kind)]
            detectors.append(
                DetectorInfo(
                    round=int(round_),
                    check_type=check_type,
                    check=checks[check_type].get((float(x), float(y)), NO_CHECK),
                    meas=_row(m2d, index),
                )
            )
        obs_supp = build_obs_supp_matrix(circuit).tocsr()
        context = cls(
            code=code,
            params=params,
            circuit=circuit,
            qubit_roles=tuple(qubit_roles),
            detectors=tuple(detectors),
            ancillas=tuple(ancillas),
            readouts=tuple(readouts),
            observables=tuple(_row(obs_supp, k) for k in range(obs_supp.shape[0])),
        )
        context.validate()
        return context

    def to_json(self, directory: str | Path) -> None:
        """
        Save the context in `directory`: `context.json` (every field but the code,
        with the circuit as full-precision stim lines), `circuit.stim` and `code.npz`.
        stim's own text keeps six significant digits, so `circuit.stim` is for
        reading by hand and `from_json` reads `context.json`.

        Args:
            directory: Directory the three files are written to; created with its
                parents when missing.

        """
        target = Path(directory)
        target.mkdir(parents=True, exist_ok=True)
        self.code.save(target / _CODE_FILE)
        self.circuit.to_file(target / _CIRCUIT_FILE)
        payload = {
            "circuit": _exact_lines(self.circuit),
            "params": dataclasses.asdict(self.params),
            "qubit_roles": [dataclasses.asdict(role) for role in self.qubit_roles],
            "detectors": [dataclasses.asdict(d) for d in self.detectors],
            "ancillas": [dataclasses.asdict(a) for a in self.ancillas],
            "readouts": [dataclasses.asdict(r) for r in self.readouts],
            "observables": [list(observable) for observable in self.observables],
        }
        (target / _CONTEXT_FILE).write_text(json.dumps(payload, indent=1))

    @classmethod
    def from_json(cls, directory: str | Path) -> FullShotContext:
        """
        Load a context `to_json` saved and validate it. The circuit comes from the
        full-precision lines of `context.json`; `circuit.stim` is not read.

        Args:
            directory: Directory `to_json` wrote.

        Returns:
            The validated context.

        Raises:
            FileNotFoundError: When `context.json` or `code.npz` is missing.
            ValueError: As `validate`, or as `MemoryCircuitParams`.

        """
        source = Path(directory)
        payload = json.loads((source / _CONTEXT_FILE).read_text())
        context = cls(
            code=CSSCode.load(source / _CODE_FILE),
            params=MemoryCircuitParams(**payload["params"]),
            circuit=stim.Circuit("\n".join(payload["circuit"])),
            qubit_roles=tuple(QubitRole(**role) for role in payload["qubit_roles"]),
            detectors=tuple(
                DetectorInfo(**{**d, "meas": tuple(d["meas"])})
                for d in payload["detectors"]
            ),
            ancillas=tuple(AncillaInfo(**a) for a in payload["ancillas"]),
            readouts=tuple(
                ReadoutInfo(
                    **{**r, "qubits": tuple(r["qubits"]), "meas": tuple(r["meas"])}
                )
                for r in payload["readouts"]
            ),
            observables=tuple(tuple(o) for o in payload["observables"]),
        )
        context.validate()
        return context


def _exact_lines(circuit: stim.Circuit) -> list[str]:
    """
    Return the circuit as stim text lines with every argument written in full
    (`repr`), so joining the lines with newlines and parsing them with `stim.Circuit`
    rebuilds an equal circuit, instruction tags included. Tags and targets are taken
    from stim's own text, which writes them in full.
    """
    lines: list[str] = []
    for inst in circuit:
        tag = _tag_text(inst.tag)
        if isinstance(inst, stim.CircuitRepeatBlock):
            lines.append(f"REPEAT{tag} {inst.repeat_count} {{")
            lines += ["    " + line for line in _exact_lines(inst.body_copy())]
            lines.append("}")
            continue
        args = inst.gate_args_copy()
        targets = str(inst)[len(inst.name) + len(tag) :]
        head = inst.name + tag
        if args:
            targets = targets[targets.index(")") + 1 :]
            head += f"({', '.join(repr(a) for a in args)})"
        lines.append(f"{head} {targets.strip()}".rstrip())
    return lines


def _tag_text(tag: str) -> str:
    """
    Return an instruction tag as stim writes it after the instruction name: the
    escaped tag in brackets, or the empty string for an empty tag.
    """
    return str(stim.CircuitInstruction("TICK", [], [], tag=tag))[len("TICK") :]


def _row(matrix: csr_matrix, index: int) -> tuple[int, ...]:
    """Return the sorted column indices of row `index` of a CSR matrix."""
    return tuple(
        sorted(
            int(c)
            for c in matrix.indices[matrix.indptr[index] : matrix.indptr[index + 1]]
        )
    )


def _check_of_coordinates(
    coords: npt.NDArray[np.float64], check_type: CheckType
) -> dict[tuple[float, float], int]:
    """
    Map each check's ancilla coordinates `(x, y)` to its index.

    Raises:
        ValueError: When two checks of `check_type` share coordinates, so a detector
            at them names no single check.

    """
    out: dict[tuple[float, float], int] = {}
    for check, (x, y) in enumerate(coords):
        key = (float(x), float(y))
        if key in out:
            raise ValueError(
                f"{check_type} checks {out[key]} and {check} share the ancilla "
                f"coordinates {key}, so a detector at them names no single check."
            )
        out[key] = check
    return out
