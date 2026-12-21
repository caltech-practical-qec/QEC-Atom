# distutils: language = c++
# distutils: extra_compile_args = -std=c++17 -O3
# cython: language_level = 3, boundscheck=False, wraparound=False
"""
The loss writer: Python classifies a circuit once into a `ParsedCircuit`, and the C++
core writes each shot's loss-applied circuit as stim text. `SegmentWriter` writes a
circuit split into consecutive segments, threading the per-atom loss state.
"""

from libcpp.vector cimport vector
from libcpp cimport bool as cbool
from libc.stdint cimport uint8_t, uint32_t, uint64_t

import stim
import numpy as np
cimport numpy as np

np.import_array()


cdef extern from "loss_writer_core.h" namespace "qec":
    WrittenSegment _write_segment_core "qec::write_segment"(
        const ParsedCircuit& pc,
        mt19937_64& rng,
        vector[uint8_t] atom_lost,
        cbool loss_cancel_pauli,
    ) except +


def _classify_gate(inst_name: str) -> InstructionType:
    """
    Map a stim instruction name to the `InstructionType` the loss writer switches on.

    Args:
        inst_name: Stim gate name, as in `stim.CircuitInstruction.name`.

    Returns:
        The instruction class; `InstructionType.OTHER` for annotations such as
        `DETECTOR`, `OBSERVABLE_INCLUDE` and `TICK`, which the loss writer never emits.

    Raises:
        NotImplementedError: For a measurement other than `M`, `MZ`, `MR`, `MRZ`,
            `MX`, `MRX`, for `SPP`, `SPP_DAG`, and for Pauli-target error channels.
        ValueError: If stim does not know `inst_name`.

    """
    if inst_name == "I_ERROR":
        return InstructionType.LOSS_SINGLE
    if inst_name == "II_ERROR":
        return InstructionType.LOSS_TWO

    if inst_name in ("MXX", "MYY", "MZZ"):
        raise NotImplementedError(
            f"{inst_name} (Pair Measurement Gate) is not supported")
    if inst_name in ("MPP", "SPP", "SPP_DAG"):
        raise NotImplementedError(
            f"{inst_name} (Generalized Pauli Product Gate) is not supported")

    try:
        d = stim.gate_data(inst_name)
    except KeyError as exc:
        raise ValueError(f"Unknown instruction '{inst_name}'") from exc

    if d.produces_measurements:
        if inst_name in ("MX", "MRX"):
            return InstructionType.MEASUREMENT_MX
        if inst_name in ("MY", "MRY"):
            raise NotImplementedError(
                f"{inst_name} (Y-basis measurement) is not supported; "
                "the orthogonal reset before a lost Y-basis measurement is "
                "ambiguous.")
        if inst_name in ("M", "MZ", "MR", "MRZ"):
            return InstructionType.MEASUREMENT_M
        raise NotImplementedError(
            f"{inst_name} (measurement-producing instruction) is not "
            "supported; the only supported measurements are M, MZ, MR, MRZ, "
            "MX and MRX.")
    if d.is_reset:
        return InstructionType.RESET
    if inst_name == "SWAP":
        return InstructionType.SWAP
    if d.is_two_qubit_gate:
        if d.is_noisy_gate:
            return InstructionType.ERROR_TWO
        return InstructionType.GATE_TWO
    if d.is_single_qubit_gate:
        if d.is_noisy_gate:
            return InstructionType.ERROR_SINGLE
        return InstructionType.GATE_SINGLE
    if d.is_noisy_gate:
        raise NotImplementedError(
            f"{inst_name} (error channel with Pauli targets) is not "
            "supported; the loss writer handles only single- and two-qubit "
            "error channels.")

    return InstructionType.OTHER


def _require_plain_qubit_target(inst_name: str, target) -> int:
    """
    Return the qubit index of `target`, a `stim.GateTarget` of `inst_name`.

    Raises:
        NotImplementedError: If `target` is a `rec[-k]`, sweep bit, Pauli or
            inverted `!q` target, which would vanish from the loss-applied text.

    """
    if not target.is_qubit_target or target.is_inverted_result_target:
        raise NotImplementedError(
            f"Instruction '{inst_name}' has unsupported target {target}; "
            "TableauSampler supports only plain qubit targets "
            "(measurement-record, sweep, Pauli, and inverted targets are "
            "not supported)."
        )
    return target.value


cdef class ParsedCircuitCache:
    """
    Python-owned holder of one C++ `ParsedCircuit`, so it can sit in a list.
    """


cdef ParsedCircuitCache _parse_circuit(flat_circuit, uint32_t num_qubits):
    """
    Classify a flattened circuit into the `ParsedCircuit` the loss writer reads.

    Annotations and all-zero error channels are dropped. Error-channel prefixes
    `"NAME(args)"` and noisy measurement names `"M(p)"` are formatted here and loss
    probabilities clamped to [0, 1], so the per-shot loop only appends targets.

    Args:
        flat_circuit: `stim.Circuit` without `REPEAT` blocks.
        num_qubits: Length of the per-atom loss state; at least the circuit's
            qubit count.

    Returns:
        The parsed circuit.

    Raises:
        NotImplementedError: For an instruction or target the loss writer cannot
            represent.
        ValueError: For an unknown instruction, or a structural gate with
            parenthesized arguments.

    """
    cdef ParsedInstruction c_inst
    cdef string c_name
    cdef uint32_t num_measurements = 0

    max_tgt = 0

    wrapper = ParsedCircuitCache()

    for inst in flat_circuit:
        inst_name = inst.name
        inst_type = _classify_gate(inst_name)

        if inst_type == InstructionType.OTHER:
            continue

        c_name = inst_name.encode("utf-8")
        c_inst.type = inst_type
        c_inst.name = c_name
        c_inst.targets.clear()
        c_inst.loss_prob = 0.0
        c_inst.resets_qubits = False

        args_list = inst.gate_args_copy()
        n_tgt = 0
        is_meas = (
            inst_type == InstructionType.MEASUREMENT_M
            or inst_type == InstructionType.MEASUREMENT_MX
        )

        if is_meas:
            noise_p = args_list[0] if args_list else 0.0
            if noise_p > 0.0:
                c_inst.name = f"{inst_name}({noise_p:.15g})".encode("utf-8")
            c_inst.resets_qubits = stim.gate_data(inst_name).is_reset
            for t in inst.targets_copy():
                q = _require_plain_qubit_target(inst_name, t)
                c_inst.targets.push_back(<uint32_t>q)
                n_tgt += 1
        else:
            if args_list and inst_type not in (
                InstructionType.ERROR_SINGLE, InstructionType.ERROR_TWO,
                InstructionType.LOSS_SINGLE, InstructionType.LOSS_TWO,
            ):
                raise ValueError(
                    f"Gate '{inst_name}' has parenthesized arguments "
                    f"{args_list}, but only error and loss channels take "
                    "probabilities."
                )
            if inst_type in (InstructionType.ERROR_SINGLE, InstructionType.ERROR_TWO):
                if not args_list or all(a <= 0.0 for a in args_list):
                    continue
                inner = ",".join(f"{a:.15g}" for a in args_list)
                c_inst.prefix = f"{inst_name}({inner})".encode("utf-8")
            elif args_list:
                c_inst.loss_prob = min(max(args_list[0], 0.0), 1.0)
            for t in inst.targets_copy():
                q = _require_plain_qubit_target(inst_name, t)
                c_inst.targets.push_back(<uint32_t>q)
                n_tgt += 1

        if is_meas:
            num_measurements += n_tgt

        if n_tgt > max_tgt:
            max_tgt = n_tgt

        wrapper.c_data.instructions.push_back(c_inst)

    wrapper.c_data.num_qubits = num_qubits
    wrapper.c_data.num_measurements = num_measurements
    # A capacity hint only: the output string grows past it when needed.
    wrapper.c_data.buf_reserve = <uint32_t>(
        2 * len(str(flat_circuit).encode("utf-8"))
    )
    wrapper.c_data.max_targets = <uint32_t>max_tgt
    return wrapper


cdef WrittenSegment write_segment(
    ParsedCircuitCache cache,
    mt19937_64& rng,
    vector[uint8_t]& atom_lost,
    bint loss_cancel_pauli,
) except *:
    """
    Write one shot of the segment in `cache` from the incoming loss state `atom_lost`.

    Wraps the C++ `qec::write_segment` so other extensions can cimport it without
    compiling the C++ core again. Every loss event is drawn from `rng`.

    Returns:
        The loss-applied text, `meas_lost` and the outgoing loss state.

    """
    return _write_segment_core(cache.c_data, rng, atom_lost, loss_cancel_pauli)


cdef object _as_uint8(vector[uint8_t]& values, int expected):
    """
    Copy a C++ byte vector into a new numpy uint8 `[expected]` array.

    Raises:
        RuntimeError: If the vector does not hold `expected` entries.

    """
    cdef size_t size = values.size()
    if size != <size_t>expected:
        raise RuntimeError(
            f"the loss writer returned {size} entries, expected {expected}")
    out = np.zeros(expected, dtype=np.uint8)
    if expected > 0:
        out[:] = np.array(<uint8_t[:expected]>&values[0], dtype=np.uint8)
    return out


cdef class SegmentWriter:
    """
    Loss writer over a circuit split into consecutive segments.

    Writing a shot's segments in order, with the per-atom loss state threaded
    through, emits the same text and `meas_lost` as one pass over the concatenated
    circuit and consumes the generator identically. Segments may be written any
    number of times in any order.

    Args:
        segments: The distinct segment circuits, each a `stim.Circuit`.
        num_qubits: Length of the loss state, shared by all segments; at least the
            qubit count of every segment.
        seed: Seed of the `mt19937_64`; None draws a nondeterministic seed.
        loss_cancel_pauli: Cancel a two-qubit error channel on a pair with one lost
            atom, instead of emitting it whole.

    Raises:
        TypeError: If a segment is not a `stim.Circuit`.
        ValueError: If a segment uses more than `num_qubits` qubits, for an unknown
            instruction, or a structural gate with parenthesized arguments.
        NotImplementedError: For an instruction or target the loss writer cannot
            represent.

    """

    cdef list _parsed
    cdef list _num_measurements
    cdef uint32_t _num_qubits
    cdef bint _loss_cancel_pauli
    cdef mt19937_64 _rng

    def __init__(self, segments, int num_qubits, *, seed=None,
                 bint loss_cancel_pauli=False):
        cdef uint64_t c_seed = (
            <uint64_t>seed if seed is not None
            else np.random.default_rng().integers(0, 2**63))
        self._rng = mt19937_64(c_seed)
        self._num_qubits = <uint32_t>num_qubits
        self._loss_cancel_pauli = loss_cancel_pauli
        self._parsed = []
        self._num_measurements = []
        for index, segment in enumerate(segments):
            if not isinstance(segment, stim.Circuit):
                raise TypeError(
                    f"segment {index} must be a stim.Circuit, got "
                    f"{type(segment).__name__}")
            if segment.num_qubits > num_qubits:
                raise ValueError(
                    f"segment {index} uses {segment.num_qubits} qubits but the "
                    f"writer holds the loss state of {num_qubits} atoms")
            self._parsed.append(_parse_circuit(segment.flattened(), num_qubits))
            self._num_measurements.append(segment.num_measurements)

    @property
    def num_segments(self):
        """
        Number of segments.
        """
        return len(self._parsed)

    @property
    def num_qubits(self):
        """
        Length of the per-atom loss state.
        """
        return int(self._num_qubits)

    def num_measurements(self, int index):
        """
        Number of measurements of segment `index`.

        Raises:
            IndexError: If `index` is not a segment index.

        """
        self._check_index(index)
        return self._num_measurements[index]

    def _check_index(self, int index):
        if not 0 <= index < len(self._parsed):
            raise IndexError(
                f"segment index must lie in [0, {len(self._parsed)}), got {index}")

    def write(self, int index, atom_lost):
        """
        Write one loss-applied copy of segment `index`.

        Args:
            index: Segment index into `segments`.
            atom_lost: bool or uint8 `[num_qubits]`, nonzero where the atom
                arrives lost. Not modified.

        Returns:
            `(text, meas_lost, atom_lost)`: the stim text, uint8 `[n_meas]` with 1
            where the segment's measurement is of a lost atom, and uint8
            `[num_qubits]`, the loss state the atoms leave with.

        Raises:
            IndexError: If `index` is not a segment index.
            ValueError: If `atom_lost` does not have shape `[num_qubits]`.

        """
        self._check_index(index)
        cdef ParsedCircuitCache cache = self._parsed[index]
        state = np.ascontiguousarray(atom_lost, dtype=np.uint8)
        if state.shape != (self._num_qubits,):
            raise ValueError(
                f"atom_lost must have shape ({self._num_qubits},), got "
                f"{state.shape}")
        cdef vector[uint8_t] atom_lost_vec = state
        cdef WrittenSegment written = write_segment(
            cache, self._rng, atom_lost_vec, self._loss_cancel_pauli,
        )
        return (
            written.text.decode("utf-8"),
            _as_uint8(written.meas_lost, self._num_measurements[index]),
            _as_uint8(written.atom_lost, self._num_qubits),
        )

    def next_seed(self):
        """
        Draw a `TableauSimulator` seed from the writer's generator.

        After a shot's last segment, this is the draw `TableauSampler` makes after
        writing the whole circuit.
        """
        return int(self._rng())
