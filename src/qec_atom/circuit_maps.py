"""
Measurement-level maps of a stim circuit: the measurement-to-detector matrix `D`, the
observable support matrix `O` and their reference baseline, the round of each detector
and instruction position, loss-instruction detection and removal, and `SWAP`
relabeling.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import stim
from scipy.sparse import csr_matrix

from qec_atom.codes.gf2 import parity_product

#: The stim instructions that place atom-loss sites.
LOSS_INSTRUCTIONS = frozenset({"I_ERROR", "II_ERROR"})

LongArray = npt.NDArray[np.int64]


def _meas_supp_matrix(
    circuit: stim.Circuit, instruction: str, num_rows: int
) -> csr_matrix:
    """
    Build the map from measurements to the rows of one annotation instruction.

    `DETECTOR` rows are numbered in instruction order, `OBSERVABLE_INCLUDE` rows by
    observable index; a measurement listed twice in one row cancels.

    Args:
        circuit: The circuit, flattened here.
        instruction: `"DETECTOR"` or `"OBSERVABLE_INCLUDE"`.
        num_rows: Number of rows of the result.

    Returns:
        uint8 CSR `[num_rows, num_measurements]`.

    Raises:
        ValueError: On a target that is not a measurement record target.

    """
    flat = circuit.flattened()
    num_measurements = circuit.num_measurements
    meas_count = 0
    det_idx = 0
    rows: list[int] = []
    cols: list[int] = []
    for inst in flat:
        if stim.gate_data(inst.name).produces_measurements:
            meas_count += inst.num_measurements
        elif inst.name == instruction:
            row = (
                det_idx if instruction == "DETECTOR" else int(inst.gate_args_copy()[0])
            )
            det_idx += 1
            for t in inst.targets_copy():
                if not t.is_measurement_record_target:
                    raise ValueError(
                        f"{instruction} has a non-record target {t}; only "
                        "measurement record targets map to measurements."
                    )
                rows.append(row)
                # A record target is a negative offset from the measurements so far.
                cols.append(meas_count + t.value)
    data = np.ones(len(rows), dtype=np.uint8)
    matrix = csr_matrix(
        (data, (rows, cols)), shape=(num_rows, num_measurements), dtype=np.uint8
    )
    matrix.data %= 2
    matrix.eliminate_zeros()
    return matrix


def build_m2d_matrix(circuit: stim.Circuit) -> csr_matrix:
    """
    Build the measurement-to-detector matrix `D` of a circuit.

    `D @ M` is the RAW detector values of a measurement record `M`, as stim's
    `compile_m2d_converter(skip_reference_sample=True)` computes them.

    Args:
        circuit: The circuit; `REPEAT` blocks are flattened.

    Returns:
        uint8 CSR `[num_detectors, num_measurements]`, rows in detector order.

    Raises:
        ValueError: On a `DETECTOR` target that is not a measurement record target.

    """
    return _meas_supp_matrix(circuit, "DETECTOR", circuit.num_detectors)


def build_obs_supp_matrix(circuit: stim.Circuit) -> csr_matrix:
    """
    Build the observable support matrix `O`, so that `O @ M` is the RAW observable
    values of a measurement record `M`.

    Args:
        circuit: The circuit; `REPEAT` blocks are flattened.

    Returns:
        uint8 CSR `[num_observables, num_measurements]`, row `k` for observable `k`.

    Raises:
        ValueError: On a Pauli target, or an observable with empty support (which
            includes a gap in the observable indices).

    """
    matrix = _meas_supp_matrix(circuit, "OBSERVABLE_INCLUDE", circuit.num_observables)
    empty = np.flatnonzero(np.diff(matrix.indptr) == 0)
    if empty.size:
        raise ValueError(
            f"Observables {empty.tolist()} have empty support; observable indices "
            "must be contiguous and each observable must include at least one "
            "measurement."
        )
    return matrix


def _relabeled(target: stim.GateTarget, label: list[int]) -> stim.GateTarget | int:
    """
    Return a qubit or Pauli target with its qubit replaced by `label[qubit]`,
    keeping inversion; other targets (record, sweep bit, combiner) are unchanged.
    """
    inverted = target.is_inverted_result_target
    if target.is_qubit_target:
        qubit = label[target.value]
        return stim.target_inv(qubit) if inverted else qubit
    if target.is_x_target:
        return stim.target_x(label[target.value], inverted)
    if target.is_y_target:
        return stim.target_y(label[target.value], inverted)
    if target.is_z_target:
        return stim.target_z(label[target.value], inverted)
    return target


def relabel_swaps(circuit: stim.Circuit) -> stim.Circuit:
    """
    Apply every `SWAP` as a relabeling of the later instructions and replace it by a
    `TICK`.

    Each qubit index then names one atom, by its position at the start of the
    circuit; flat instruction positions and the measurement record are unchanged.

    Args:
        circuit: The circuit; `REPEAT` blocks are flattened.

    Returns:
        A flat circuit without `SWAP`, with as many instructions as
        `circuit.flattened()`.

    """
    flat = circuit.flattened()
    label = list(range(flat.num_qubits))
    out = stim.Circuit()
    for inst in flat:
        if inst.name == "SWAP":
            values = [t.value for t in inst.targets_copy()]
            for a, b in zip(values[::2], values[1::2], strict=True):
                label[a], label[b] = label[b], label[a]
            out.append("TICK")
            continue
        out.append(
            stim.CircuitInstruction(
                inst.name,
                [_relabeled(t, label) for t in inst.targets_copy()],
                inst.gate_args_copy(),
                tag=inst.tag,
            )
        )
    if len(out) != len(flat):
        raise AssertionError(
            f"relabel_swaps changed the instruction count ({len(flat)} -> {len(out)}); "
            "flat positions would no longer line up."
        )
    return out


def has_loss_instructions(circuit: stim.Circuit) -> bool:
    """
    Return whether `I_ERROR` or `II_ERROR` appears anywhere, `REPEAT` bodies included.
    """
    return any(inst.name in LOSS_INSTRUCTIONS for inst in circuit.flattened())


def strip_loss_instructions(circuit: stim.Circuit) -> stim.Circuit:
    """
    Return the flattened circuit with every `I_ERROR` and `II_ERROR` removed and the
    other instructions in order.
    """
    out = stim.Circuit()
    for inst in circuit.flattened():
        if inst.name not in LOSS_INSTRUCTIONS:
            out.append(inst)
    return out


#: Detector coordinate `type`: 0 for an X check, 1 for a Z check.
DETECTOR_TYPES = (0.0, 1.0)


def detector_coordinates(circuit: stim.Circuit) -> npt.NDArray[np.float64]:
    """
    Return the coordinates of every detector, which must be exactly
    `(x, y, round, type)` with an integer round and a type in `DETECTOR_TYPES`.

    Args:
        circuit: The circuit; `REPEAT` blocks are flattened.

    Returns:
        float64 `[num_detectors, 4]`.

    Raises:
        ValueError: On a detector whose coordinates are not of that form.

    """
    coords = circuit.get_detector_coordinates()
    out = np.zeros((circuit.num_detectors, 4), dtype=np.float64)
    for detector in range(circuit.num_detectors):
        entries = [float(value) for value in coords.get(detector, [])]
        if len(entries) != 4:
            raise ValueError(
                f"detector {detector} has coordinates {entries}; QEC-Atom detectors "
                "have exactly the coordinates (x, y, round, type)."
            )
        if entries[2] != int(entries[2]):
            raise ValueError(
                f"detector {detector} has the round coordinate {entries[2]}, which "
                "is not an integer."
            )
        if entries[3] not in DETECTOR_TYPES:
            raise ValueError(
                f"detector {detector} has the type coordinate {entries[3]}; the type "
                "is 0 for an X check and 1 for a Z check."
            )
        out[detector] = entries
    return out


def detector_rounds(circuit: stim.Circuit) -> LongArray:
    """
    Return the round of each detector, int64 `[num_detectors]`.

    Raises:
        ValueError: When `detector_coordinates` raises it.

    """
    return detector_coordinates(circuit)[:, 2].astype(np.int64)


def position_rounds(circuit: stim.Circuit, det_round: LongArray) -> LongArray:
    """
    Return the round of every flat instruction position: the round of the first
    `DETECTOR` at or after it.

    Args:
        circuit: The circuit, flattened here.
        det_round: int64 `[num_detectors]`, the round of each detector, as
            `detector_rounds` returns it.

    Returns:
        int64 `[len(circuit.flattened()) + 1]`. Positions after the last `DETECTOR`,
        and the final entry one past the last instruction, get
        `det_round.max() + 1`.

    Raises:
        ValueError: When the rounds decrease along the instruction stream.

    """
    flat = circuit.flattened()
    beyond = int(det_round.max()) + 1
    out = np.full(len(flat) + 1, beyond, dtype=np.int64)
    detector = circuit.num_detectors - 1
    current = beyond
    for position in range(len(flat) - 1, -1, -1):
        if flat[position].name == "DETECTOR":
            current = int(det_round[detector])
            detector -= 1
        out[position] = current
    if np.any(np.diff(out) < 0):
        raise ValueError(
            "the circuit's detector rounds do not increase monotonically along "
            "the instruction stream, so a position has no single round."
        )
    return out


def baseline_parities(
    circuit: stim.Circuit,
) -> tuple[npt.NDArray[np.bool_], npt.NDArray[np.bool_]]:
    """
    Return the baseline `(D @ M_0, O @ M_0)` of a circuit, with `M_0` its noiseless
    reference record (stim `reference_sample()`).

    Returns:
        `(det_baseline, obs_baseline)`: bool `[num_detectors]` and bool
        `[num_observables]`.

    Raises:
        ValueError: When `build_m2d_matrix` or `build_obs_supp_matrix` raises it.

    """
    reference = np.asarray(circuit.reference_sample(), dtype=np.uint8)
    det = parity_product(build_m2d_matrix(circuit), reference)
    obs = parity_product(build_obs_supp_matrix(circuit), reference)
    return det, obs
