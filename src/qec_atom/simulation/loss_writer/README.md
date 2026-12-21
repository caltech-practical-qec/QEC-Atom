# `src/qec_atom/simulation/loss_writer`

The loss writer turns a lossy circuit into one shot's loss-applied circuit as stim text:
it draws which atoms are lost, cancels the gates on lost atoms, and resets a lost atom in
the orthogonal basis before its measurement. Both tableau samplers use it.

## Data Flow

```
+-----------------------------------+
| lossy stim.Circuit                |
| (I_ERROR / II_ERROR loss sites,   |
|  Pauli channels)                  |
+-----------------------------------+
                  |  _parse_circuit (Python, once)
                  v
+-----------------------------------+
| ParsedCircuit                     |
+-----------------------------------+
                  |  write_segment (C++, per shot)
                  v
+-----------------------------------+
| WrittenSegment                    |
| (text, meas_lost, atom_lost)      |
+-----------------------------------+
                  |  in the sampler
                  v
+-----------------------------------+
| stim.TableauSimulator             |
+-----------------------------------+
```

- `_parse_circuit` classifies the instructions, formats the error channels and strips
  the annotations.
- `write_segment` draws the loss events from the caller's `mt19937_64` and rewrites the
  circuit.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Re-exports `SegmentWriter`. |
| `loss_writer.pyx` | Instruction classification, `_parse_circuit`, the `write_segment` wrapper and `SegmentWriter`. |
| `loss_writer.pxd` | C-level API cimported by the full-shot `TableauSampler`. |
| `loss_writer.pyi` | Type stub of the extension. |
| `loss_writer_core.h`, `loss_writer_core.cpp` | C++ core: the per-shot pass that writes the loss-applied text. It does not link against stim. |

## Loss model

- `I_ERROR(p)` loses each target independently with probability $p$; `II_ERROR(p)` makes
  one draw per target pair and loses both atoms.
- A lost atom stays lost until a reset reloads it: `R`, `RX`, `RY`, `RZ` and the reset
  half of `MR`, `MRX`. `M` and `MX` do not reload.
- A structural gate with a lost operand is canceled. `SWAP` is always emitted and
  exchanges the two loss flags with the states.
- Before a measurement of a lost atom the writer emits `RX` (before `M`) or `R` (before
  `MX`), so the outcome is uniformly random, and sets that entry of `meas_lost`.
- A single-qubit error channel on a lost atom, and a two-qubit channel on a fully lost
  pair, are canceled. On a pair with one lost atom, the channel is emitted whole by
  default, which leaves the survivor with the channel's single-qubit marginal;
  `loss_cancel_pauli=True` cancels it.

## Segments

`SegmentWriter` writes a circuit split into consecutive segments. The only state crossing
a segment boundary is the per-atom loss state, so `write(index, atom_lost)` takes the
flags the atoms arrive with and returns the flags they leave with. Writing a shot's
segments in order with the state threaded through emits the same text and `meas_lost` as
one pass over the concatenated circuit, and `next_seed()` then makes the simulator-seed
draw that `TableauSampler` makes after a whole-circuit write.
