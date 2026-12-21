
// Loss writer: one pass over a ParsedCircuit per shot, drawing loss events and
// emitting the loss-applied circuit as stim text.
#include "loss_writer_core.h"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <utility>

namespace qec {


namespace {

// A space plus the 10 decimal digits of the largest uint32_t.
static constexpr size_t kMaxTargetWidth = 11;

// Writes the decimal digits of v to out, most significant first, and returns
// their count; out needs room for 10 chars.
inline size_t u32_to_chars(uint32_t v, char *out) {
  if (v < 10) {
    out[0] = static_cast<char>('0' + v);
    return 1;
  }
  char tmp[10];
  size_t n = 0;
  while (v >= 10) {
    uint32_t q = v / 10;
    uint32_t r = v - q * 10;
    tmp[n++] = static_cast<char>('0' + r);
    v = q;
  }
  tmp[n++] = static_cast<char>('0' + v);
  for (size_t i = 0; i < n; ++i)
    out[i] = tmp[n - 1 - i];
  return n;
}


// Grows buf to the worst-case width once, writes in place, then trims.
inline void append_targets(std::string &buf, const uint32_t *targets,
                           size_t n_targets) {
  size_t old_size = buf.size();
  buf.resize(old_size + kMaxTargetWidth * n_targets);
  char *p = buf.data() + old_size;
  for (size_t i = 0; i < n_targets; ++i) {
    *p++ = ' ';
    p += u32_to_chars(targets[i], p);
  }
  buf.resize(static_cast<size_t>(p - buf.data()));
}

inline void write_prefix_and_targets(std::string &buf,
                                     const std::string &prefix,
                                     const uint32_t *targets,
                                     size_t n_targets) {
  buf.append(prefix);
  append_targets(buf, targets, n_targets);
  buf.push_back('\n');
}

inline void write_name_and_targets(std::string &buf, const char *name,
                                   size_t name_len, const uint32_t *targets,
                                   size_t n_targets) {
  buf.append(name, name_len);
  append_targets(buf, targets, n_targets);
  buf.push_back('\n');
}

}


WrittenSegment write_segment(const ParsedCircuit &pc, std::mt19937_64 &rng,
                             std::vector<uint8_t> atom_lost,
                             bool loss_cancel_pauli) {
  if (atom_lost.size() != pc.num_qubits)
    throw std::invalid_argument("atom_lost must hold one entry per qubit");
  std::vector<uint8_t> meas_lost(pc.num_measurements, 0);

  uint32_t meas_idx = 0;

  // Calls on_hit(i) for each i in [0, n) that succeeds with probability p,
  // jumping between successes by geometric gaps: one draw per success
  // instead of one per trial. Changing the draw order changes the shots of
  // every fixed seed.
  std::uniform_real_distribution<double> uniform(0.0, 1.0);
  auto for_each_success = [&](size_t n, double p, auto &&on_hit) {
    if (p >= 1.0) {
      for (size_t i = 0; i < n; ++i)
        on_hit(i);
      return;
    }
    const double log_q = std::log1p(-p);
    size_t i = 0;
    for (;;) {
      // The gap stays a double until it is known to fit: for a tiny p it
      // exceeds SIZE_MAX, and casting it first is undefined behavior.
      const double gap = std::log(1.0 - uniform(rng)) / log_q;
      if (!(gap < static_cast<double>(n - i)))
        return;
      i += static_cast<size_t>(gap);
      on_hit(i);
      ++i;
    }
  };

  std::string buf;
  buf.reserve(pc.buf_reserve);

  std::vector<uint32_t> filt_targets;
  filt_targets.reserve(pc.max_targets);

  for (size_t k = 0; k < pc.instructions.size(); ++k) {
    const auto &inst = pc.instructions[k];

    switch (inst.type) {

    case InstructionType::LOSS_SINGLE: {
      if (inst.loss_prob > 0.0)
        for_each_success(inst.targets.size(), inst.loss_prob, [&](size_t i) {
          atom_lost[inst.targets[i]] = 1;
        });
      break;
    }

    case InstructionType::LOSS_TWO: {
      if (inst.loss_prob > 0.0)
        for_each_success(inst.targets.size() / 2, inst.loss_prob, [&](size_t i) {
          atom_lost[inst.targets[2 * i]] = 1;
          atom_lost[inst.targets[2 * i + 1]] = 1;
        });
      break;
    }

    case InstructionType::MEASUREMENT_M:
    case InstructionType::MEASUREMENT_MX: {
      // A reset in the orthogonal basis makes a lost atom's outcome uniformly
      // random; stim then applies any measurement noise on top.
      const char *rn = (inst.type == InstructionType::MEASUREMENT_M) ? "RX" : "R";
      filt_targets.clear();
      for (size_t i = 0; i < inst.targets.size(); ++i) {
        uint32_t q = inst.targets[i];
        if (atom_lost[q]) {
          meas_lost[meas_idx + i] = 1;
          filt_targets.push_back(q);
        }
      }
      if (!filt_targets.empty())
        write_name_and_targets(buf, rn, std::strlen(rn),
                               filt_targets.data(), filt_targets.size());
      write_prefix_and_targets(buf, inst.name, inst.targets.data(),
                               inst.targets.size());
      if (inst.resets_qubits) {
        for (uint32_t q : inst.targets)
          atom_lost[q] = 0;
      }
      meas_idx += static_cast<uint32_t>(inst.targets.size());
      break;
    }

    case InstructionType::GATE_TWO: {
      filt_targets.clear();
      for (size_t i = 0; i + 1 < inst.targets.size(); i += 2) {
        uint32_t q1 = inst.targets[i], q2 = inst.targets[i + 1];
        if (!atom_lost[q1] && !atom_lost[q2]) {
          filt_targets.push_back(q1);
          filt_targets.push_back(q2);
        }
      }
      if (!filt_targets.empty())
        write_prefix_and_targets(buf, inst.name, filt_targets.data(),
                                 filt_targets.size());
      break;
    }

    case InstructionType::SWAP: {
      // A SWAP relabels atoms, so each loss flag follows its state.
      for (size_t i = 0; i + 1 < inst.targets.size(); i += 2)
        std::swap(atom_lost[inst.targets[i]], atom_lost[inst.targets[i + 1]]);
      write_prefix_and_targets(buf, inst.name, inst.targets.data(),
                               inst.targets.size());
      break;
    }

    case InstructionType::GATE_SINGLE: {
      filt_targets.clear();
      for (uint32_t q : inst.targets)
        if (!atom_lost[q])
          filt_targets.push_back(q);
      if (!filt_targets.empty())
        write_prefix_and_targets(buf, inst.name, filt_targets.data(),
                                 filt_targets.size());
      break;
    }

    case InstructionType::RESET:
      for (uint32_t q : inst.targets)
        atom_lost[q] = 0;
      write_prefix_and_targets(buf, inst.name, inst.targets.data(),
                               inst.targets.size());
      break;

    case InstructionType::ERROR_TWO: {
      filt_targets.clear();
      for (size_t i = 0; i + 1 < inst.targets.size(); i += 2) {
        uint32_t q1 = inst.targets[i], q2 = inst.targets[i + 1];
        // Emitting a half-lost pair whole leaves the survivor with the
        // channel's single-qubit marginal, since every later gate on the lost
        // atom is canceled.
        const bool keep = loss_cancel_pauli ? (!atom_lost[q1] && !atom_lost[q2])
                                              : (!atom_lost[q1] || !atom_lost[q2]);
        if (keep) {
          filt_targets.push_back(q1);
          filt_targets.push_back(q2);
        }
      }
      if (!filt_targets.empty())
        write_prefix_and_targets(buf, inst.prefix, filt_targets.data(),
                                 filt_targets.size());
      break;
    }

    case InstructionType::ERROR_SINGLE: {
      filt_targets.clear();
      for (uint32_t q : inst.targets)
        if (!atom_lost[q])
          filt_targets.push_back(q);
      if (!filt_targets.empty())
        write_prefix_and_targets(buf, inst.prefix, filt_targets.data(),
                                 filt_targets.size());
      break;
    }

    default:
      break;
    }
  }

  return {std::move(buf), std::move(meas_lost), std::move(atom_lost)};
}

}
