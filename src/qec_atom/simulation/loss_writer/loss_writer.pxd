# distutils: language = c++
"""
C-level API of the loss writer extension, cimported by the full-shot
`TableauSampler` so that the C++ core is compiled only into this extension.
"""

from libcpp.vector cimport vector
from libcpp.string cimport string
from libcpp cimport bool as cbool
from libc.stdint cimport uint8_t, uint32_t, uint64_t


cdef extern from "<random>" namespace "std":
    cdef cppclass mt19937_64:
        mt19937_64()
        mt19937_64(uint64_t seed)
        uint64_t operator()()


# The C++ `write_segment` is declared in `loss_writer.pyx` only, so that the one
# `write_segment` exported here is the Cython function on a `ParsedCircuitCache`.
cdef extern from "loss_writer_core.h" namespace "qec":
    cpdef enum class InstructionType(uint8_t):
        LOSS_SINGLE
        LOSS_TWO
        GATE_TWO
        GATE_SINGLE
        MEASUREMENT_M
        MEASUREMENT_MX
        RESET
        OTHER
        ERROR_TWO
        ERROR_SINGLE
        SWAP

    struct ParsedInstruction:
        InstructionType          type
        string           name
        string           prefix
        vector[uint32_t] targets
        double           loss_prob
        cbool            resets_qubits

    struct ParsedCircuit:
        vector[ParsedInstruction] instructions
        uint32_t num_qubits
        uint32_t num_measurements
        uint32_t buf_reserve
        uint32_t max_targets

    struct WrittenSegment:
        string           text
        vector[uint8_t]  meas_lost
        vector[uint8_t]  atom_lost


cdef class ParsedCircuitCache:
    cdef ParsedCircuit c_data


cdef ParsedCircuitCache _parse_circuit(flat_circuit, uint32_t num_qubits)

cdef WrittenSegment write_segment(
    ParsedCircuitCache cache,
    mt19937_64& rng,
    vector[uint8_t]& atom_lost,
    bint loss_cancel_pauli,
) except *

cdef object _as_uint8(vector[uint8_t]& values, int expected)
