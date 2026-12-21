// The loss writer: turns a classified lossy circuit into the
// stim text of one shot's loss-applied circuit. Does not link against stim.
#pragma once

#include <cstdint>
#include <random>
#include <string>
#include <vector>

namespace qec {


// Instruction class the per-shot loop switches on. Assigned in Python by
// `_classify_gate`; the Cython `cpdef enum class` mirrors this order.
enum class InstructionType : uint8_t {
  LOSS_SINGLE,    // I_ERROR(p): independent loss per target
  LOSS_TWO,       // II_ERROR(p): one draw per target pair, loses both atoms
  GATE_TWO,       // structural two-qubit gate, canceled if either atom is lost
  GATE_SINGLE,    // structural single-qubit gate, canceled on a lost atom
  MEASUREMENT_M,  // M, MZ, MR, MRZ: RX emitted before a lost target
  MEASUREMENT_MX, // MX, MRX: R emitted before a lost target
  RESET,          // R, RX, RY, RZ: reloads every target
  OTHER,          // annotations; stripped at parse time, never emitted
  ERROR_TWO,      // two-qubit error channel, see loss_cancel_pauli
  ERROR_SINGLE,   // single-qubit error channel, canceled on a lost atom
  SWAP,           // relabels atoms: always emitted, loss flags exchanged
};


struct ParsedInstruction {
  InstructionType type;
  // Text emitted before the targets for structural gates and measurements;
  // includes the "(p)" of a noisy measurement.
  std::string name;
  // Preformatted "NAME(args)" of an error channel; read only for ERROR_*.
  std::string prefix;
  std::vector<uint32_t> targets;
  // Loss probability of LOSS_*, clamped to [0, 1] at parse time; read only for
  // LOSS_*.
  double loss_prob = 0.0;
  // True for MR / MRX, whose reset half reloads the measured atoms.
  bool resets_qubits = false;
};


struct ParsedCircuit {
  std::vector<ParsedInstruction> instructions;
  // Length of the per-atom loss state; may exceed the circuit's own count.
  uint32_t num_qubits = 0;
  uint32_t num_measurements = 0;
  // Initial capacity of the output text, in bytes.
  uint32_t buf_reserve = 0;
  // Largest target count of one instruction, to size the scratch buffer once.
  uint32_t max_targets = 0;
};


// One shot of one segment, as written by write_segment.
struct WrittenSegment {
  // The loss-applied circuit as stim text.
  std::string text;
  // [num_measurements], 1 where the measured atom is lost.
  std::vector<uint8_t> meas_lost;
  // [num_qubits], the loss state the atoms leave the segment with.
  std::vector<uint8_t> atom_lost;
};

// Writes one shot of one segment whose atoms arrive with the loss state
// `atom_lost` (length num_qubits); throws std::invalid_argument when its
// length is wrong.
[[nodiscard]] WrittenSegment write_segment(const ParsedCircuit &pc,
                                           std::mt19937_64 &rng,
                                           std::vector<uint8_t> atom_lost,
                                           bool loss_cancel_pauli);

}
