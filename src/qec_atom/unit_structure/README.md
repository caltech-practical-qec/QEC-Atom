# `src/qec_atom/unit_structure`

The unit decomposition of a template memory circuit, lossy or lossless: a prologue, one
body unit that repeats any admissible number of times, and an epilogue. One parse of a
short template gives the detector error model (DEM) and the circuit blocks of a memory at
every admissible round count, which the stream samplers and the sliding-window decoders
compose windows from. Nothing here samples.

## Data Flow

```
              +-----------------------------------+
              | template circuit                  |
              | (lossy or lossless),              |
              | unit_rounds, unit_offset          |
              +-----------------------------------+
                                |  parse_unit_structure
                                v
              +-----------------------------------+
              | UnitStructure                     |
              | prologue, body, epilogue          |
              | UnitBlocks; CircuitTiling         |
              +-----------------------------------+
                                |
              +-----------------+-----------------+
              |  compose_unit_structure(R)        |  stream samplers
              v                                   v
+---------------------------+       +---------------------------+
| (H, L, p) of the          |       | streamed shots of         |
| R-round memory            |       | any admissible R          |
+---------------------------+       +---------------------------+
```

- `parse_unit_structure` parses the Pauli layer (loss instructions stripped, the DEM
  split into units), the loss form (lossy template only: the wires that reach each
  unit), the widths of prologue, body and epilogue, the tiling (the circuit as supplied,
  cut at the same block boundaries) and the fixed point (one body block maps the
  noiseless state to itself). [`_parse/README.md`](_parse/README.md) draws these stages.
- The stream samplers are `StreamDEMSampler` and `StreamTableauSampler`; they read the
  structure through a `WindowContext`.

## Files

| File | Contents |
|---|---|
| `__init__.py` | The public API |
| `types.py` | `UnitBlock`, `UnitStructure`, `CircuitBlock`, `CircuitTiling`, `TemplateTooShortError` |
| `parse.py` | `parse_unit_structure`: runs every parse stage once |
| `compose.py` | `compose_unit_structure`: a structure back to the DEM matrices at a round count |
| `infer.py` | `infer_unit_rounds`: the unit length of an external circuit that declares none |
| [`_parse/`](_parse/README.md) | The private parse stages |

## Conventions

- **Detector order.** Every block, and every matrix `compose_unit_structure` returns,
  orders detectors by `(round, detector id)`. The round is the third detector coordinate,
  an integer; the readout round is $R + 1$. `det_coords` of a block hold rounds relative
  to the block's first round.
- **Round of a position.** An instruction, measurement or loss site belongs to the round
  of the first `DETECTOR` at or after it (`qec_atom.circuit_maps.position_rounds`), so
  the tiling's blocks agree with the DEM blocks.
- **Record convention.** `det_baseline` and `obs_baseline_for(k)` convert between
  `RecordConvention.RAW` and `RecordConvention.FLIP`: for a lossless shot,
  RAW = FLIP $\oplus$ baseline. Lossy shots and the definitions of both conventions:
  [`../simulation/README.md`](../simulation/README.md).
- **Mechanism order.** `compose_unit_structure` returns the circuit's own DEM up to the
  order of the mechanisms, whose columns run prologue, body units in order, epilogue.
- **GF(2).** All block maps reduce repeated entries mod 2, as stim does.

## Unit decomposition

A unit is the block of `unit_rounds` detector rounds that ends in a teleportation round
(one round for a standard memory), the paper's unit of `T` rounds. Detector round $r$
lies in unit $\lfloor (r - r_0) / U \rfloor$, with $U$ = `unit_rounds` and $r_0$ =
`unit_offset`;
`qec_atom.experiment.memory_unit_spec` gives both for the builder circuits. The offset is
always declared; `infer_unit_rounds` can find $U$ for an external circuit. Each error
mechanism is owned by the unit of its earliest detector (its owner unit) and reaches at
most `imprint_span` later units, which it imprints on; `imprint_span` is the paper's
number `s` of nonzero subdiagonal blocks.

```
             r_min ------------------- detector round ---------------------> R+1
             +-------+-------+-------+-------+-- ... --+-------+-------+-------+
unit         |   0   |   1   |   2   |   3   |   ...   |  n-3  |  n-2  |  n-1  |
             +-------+-------+-------+-------+-- ... --+-------+-------+-------+
block        |   prologue    | body  | body  |   ...   | body  |   epilogue    |
             +---------------+-------+-------+-- ... --+-------+---------------+
                             |<-------- k body units --------->|
block index         -1           0       1       ...      k-1          k
rounds        prologue_rounds    U       U       ...       U    epilogue_rounds
```

- `unit`: the $n$ units of the memory in order. The two head units and two tail units
  drawn are an example; the parse finds both widths.
- `block index`: $-1$ for the prologue, $0$ to $k - 1$ for the body units, $k$ for the
  epilogue.
- `rounds`: detector rounds per block, with $U$ = `unit_rounds`.

The head and tail units that differ from the middle unit form the prologue (state
preparation) and the epilogue (final readout); every unit between must equal the middle
one. The paper's prologue and epilogue windows are the windows that hold the prologue
and the epilogue; its body windows hold body units only. A memory
of $R$ rounds has $R + 1$ detector rounds, so it fits the structure when
$R + 1 = $ `prologue_rounds` $+ k \cdot$ `unit_rounds` $+$ `epilogue_rounds` for some
$k \ge 0$. One structure therefore covers one residue class of $R$ modulo `unit_rounds`.

## What can be decomposed

- At least `MIN_BODY_UNITS` (2) units must match the middle unit, and the `imprint_span`
  units after the last body unit must hold a body unit's detectors. A template that
  fails only these raises `TemplateTooShortError`; the same memory with more rounds
  parses. Any other `ValueError` does not go away with more rounds.
- The units are compared on their DEM form (detectors and owned mechanisms in relative
  coordinates) and, on a lossy template, on their loss form: the multiset of wires whose
  loss can change a detector of the unit, each keyed by all of its loss sites. A lossy
  template can therefore have a wider prologue than the same circuit without loss.
- The loss form bounds a loss's effect by detecting regions, an upper bound, and does not
  follow a pair loss site into the other atom's wire. A consumer that builds a loss layer
  on the blocks should check that it repeats on the body; it never re-sizes the blocks.
- A lossy circuit with an atom that is never reloaded (a lossy standard memory) has no
  body and is refused; `TableauSampler` samples it whole.
- Body units must be identical as circuits. A teleportation memory must swap the state
  back into the live code in every unit, as `build_memory_circuit` does.
- One body block must map the noiseless state at the end of the prologue to itself, so
  that the reference record repeats per unit. Only single-qubit measurements are
  supported by this check.
