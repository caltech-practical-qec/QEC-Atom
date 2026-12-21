# `src/qec_atom/experiment`

Builds the memory circuits of a `CSSCode`: syndrome extraction rounds, with a
teleportation round every `tele_period` rounds that moves the logical state onto freshly
loaded atoms, the atom-loss noise model, and the tables that describe a circuit to the
full-shot and stream samplers of `qec_atom.simulation`.

## Data Flow

```
+-----------------------------------+
| CSSCode, MemoryCircuitParams      |
+-----------------------------------+
                  |  build_memory_circuit (CircuitBuilder)
                  v
+-----------------------------------+
| noiseless stim.Circuit,           |
| role tables                       |
+-----------------------------------+
                  |  inject_noise_atomic (AtomicNoiseParams)
                  v
+-----------------------------------+
| FullShotContext                   |
| noisy circuit, role tables        |
+-----------------------------------+
                  |  WindowContext.build (parse_unit_structure)
                  v
+-----------------------------------+
| WindowContext                     |
| UnitStructure, one BlockContext   |
| per prologue, body, epilogue      |
+-----------------------------------+
```

- Role tables: the qubit, detector, ancilla, readout and observable tables.
- `WindowContext.build` takes `(unit_rounds, unit_offset)`, which
  `memory_unit_spec(params)` gives for the builder circuits.

`build_full_shot_context` runs the first two steps; `build_window_context` runs all three
on a short template circuit and returns the context at the stream's round count. A
circuit the builder did not emit enters through `FullShotContext.from_circuit`.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Re-exports the public names. |
| `circuit_params.py` | `MemoryCircuitParams` and `CircuitType`: the experiment a circuit runs. |
| `circuit_builder.py` | `CircuitBuilder`: stim writer that tracks time steps and absolute measurement indices. |
| `memory_circuit.py` | Standard round, one-bit and Knill teleportation rounds, final readout, `memory_unit_spec`. |
| `noise_model.py` | `AtomicNoiseParams` and `inject_noise_atomic`. |
| `full_shot_context.py` | `FullShotContext` and its role tables, with validation and JSON I/O. |
| `window_context.py` | `WindowContext`, `BlockContext` and `build_window_context`. |

## Conventions

**Layout and indices.** Code instance `b` occupies qubits `[b n, (b + 1) n)`. Instance 0
is the live block, which holds the logical state; a `"onebit"` memory adds spare 1, a
`"knill"` memory spares 1 and 2. The X and then the Z ancillas follow, shared by all
instances. Every `meas` is an absolute measurement index (0-based, stim order). Detector
coordinates are exactly `(x, y, round, type)`, type 0 for X and 1 for Z, with `(x, y)`
the check's ancilla coordinates in the code.

**Rounds, units and time steps.** Rounds run from 1 to `R`; the final data readout is
round `R + 1`. Round `r` teleports when `r % tele_period == 0`. Under `memory_unit_spec`,
detector round `r` lies in unit `(r - 1) // unit_rounds` with `unit_rounds = tele_period`
(1 for a standard memory), so every unit ends with its teleportation round, as the
paper's units of `T` rounds do (`tele_period` is the paper's `T`). Units, prologue, body
and epilogue are defined in [`../unit_structure/README.md`](../unit_structure/README.md).
A time step is the gates between two `TICK`s. A serial standard round takes
`s_X + s_Z + 2` time steps with `native_basis="both"`, where `s_X` and `s_Z` are the slot
counts of the CNOT schedules. Each reset or measurement outside the native basis adds an
`H` layer in its own time step: with the default `"Z"`, on the X ancillas (two per
round), on the spare reset to |+>, on the Knill spare 1 before its X readout, and in an
X memory on the live block after its first reset and before the final readout. A
standard round of a shipped code (6 slots per half-round) therefore takes 16 time steps
under the default, the count the paper states. The X and Z memories differ in noise as
well as in basis.

**Detectors.** A detector is the difference of two consecutive absolute syndromes of a
check. Round 1 holds detectors of the memory basis only; the first measurement of the
other type sets its signs. A teleportation round restarts the types it projects on the
spares (both for Knill; Z for one-bit, whose X detectors run on): the next detector
compares the new live block's syndrome with its projection outcome alone, so no fault
flips detectors more than one unit apart. A `SWAP` after each teleportation readout
relabels the new live block as instance 0, so every teleportation round is a copy of the
last, as the tiling of `qec_atom.unit_structure` requires; the noise model treats it as
a noiseless relabeling. The teleportation readouts enter the observables as a Pauli
frame. One final readout gives both the final detectors and the observables, so a flip
in it acts as a data error just before it. Decoders take
`circuit.detector_error_model()` without decomposition.

## Noise parameters

The paper's single rate `p` sets every probability of `AtomicNoiseParams` to `p / 2`,
except `p_dep_idle = p_loss_idle = p / 20`, with `loss_two_corr = 0.5`, so each atom of a
two-qubit gate is lost alone with `p / 4` and together with its partner with `p / 4`, to
first order. Loss follows resets, gates and idle time steps, never a plain measurement.
Idle noise reaches only active qubits: a gate activates a qubit, a plain measurement
(`M`, `MX`) deactivates it until its next gate. `p_data_meas` applies to the final data
readout alone, the last top-level measurement instruction; teleportation readouts take
`p_meas`.

## Gadget orientation

The builder's rounds measure the X checks before the Z checks, and both gadgets are
oriented for that order. The one-bit gadget resets its spare to |+>, projects the spare's
Z checks while measuring the live block's X checks, applies CX from the spare to the live
block and reads the live block in Z. The Knill gadget resets spare 1 to |0> and spare 2
to |+>, projects their X and Z checks, applies CX from spare 2 to spare 1 and from spare
1 to the live block, and reads the live block in Z and spare 1 in X.

A spare projected with checks of one type carries unchecked errors of the other kind
until its first checks of that type. These orientations bring the new live block's
unchecked Pauli Z errors directly to the next round's X checks, and send the Knill spare
1's unchecked Pauli X errors onto the old live block, which is read in Z with no X checks
since its last Z checks. No such interval also holds an extra half-round, so the X and Z
memories fail at similar rates; the other Knill orientation makes the X memory fail far
more often. With atom loss, the one-bit gadget also keeps its spare's errors off the old
live block, which by its readout has lost the most atoms.

For rounds that measure the Z checks first, exchange X and Z throughout both gadgets
(resets, projections and readouts), which also reverses every CX. A code with
`interleaved=True` measures both types in one batch, so no order applies; the builder
keeps the orientations above.
