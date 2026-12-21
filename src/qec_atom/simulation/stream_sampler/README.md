# `src/qec_atom/simulation/stream_sampler`

Stream samplers: one long memory experiment sampled as the ordered windows a
sliding-window decoder sees, without building the circuit at the requested number of
rounds. The cost of a window does not grow with the number of rounds. The package also
holds the window layout both samplers share, the unit-block algebra, and the decoder-side
helpers that join windows.

## Data Flow

```
               +-----------------------------------+
               | WindowContext                     |
               | (qec_atom.experiment)             |
               +-----------------------------------+
                                 |
               +-----------------+-----------------+
               |                                   |
               v                                   v
+-----------------------------+     +-----------------------------+
| StreamDEMSampler            |     | StreamTableauSampler        |
| lossless: stim DEM sampler  |     | lossy or lossless: tableau  |
| on unit chunks              |     | simulation block by block   |
+-----------------------------+     +-----------------------------+
               |                                   |
               +-----------------+-----------------+
                                 |
                                 v
               +-----------------------------------+
               | blocks in stream order:           |
               | prologue, body units 0 .. k-1,    |
               | epilogue                          |
               +-----------------------------------+
                                 |  window_blocks(layouts, blocks)
                                 v
               +-----------------------------------+
               | StreamedWindow per layout:        |
               | PROLOGUE, BODY, ..., EPILOGUE     |
               +-----------------------------------+
                                 |  apply_imprint, predict, accumulate_window
                                 v
               +-----------------------------------+
               | ObsAccumulator.reduce_obs()       |
               | compared with the EPILOGUE target |
               +-----------------------------------+
```

- `layouts` are the `WindowLayout`s of `build_layouts(structure, k, commit_units,
  buffer_units)` with `k = structure.body_units_for(context.params.num_rounds)`. Both
  samplers build them before anything is drawn.
- `StreamDEMSampler` samples the block DEMs of `dem_blocks.py`; `StreamTableauSampler`
  threads the loss state through the loss writer's `SegmentWriter`.
- The last edge is the decoder side: `apply_imprint`, the decoder's `predict` and
  `ObsAccumulator.accumulate_window`, once per window.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Re-exports `StreamDEMSampler`, `StreamTableauSampler` and `WindowLayout` |
| `layout.py` | `WindowLayout`, `build_layouts`, `window_blocks` and `epilogue_unit_rows` |
| `dem_blocks.py` | The prologue, body-unit chunk and epilogue blocks written as stim DEMs |
| `dem_sampler.py` | `StreamDEMSampler`: lossless streams from the unit-block DEMs |
| `tableau_sampler.py` | `StreamTableauSampler`: exact streams of lossy or lossless circuits |
| `algebra.py` | Unit-block GF(2) maps from mechanism indicators to detector values, observables and imprints; a reference implementation for the tests that neither sampler imports |
| `imprint.py` | `apply_imprint` and `ObsAccumulator`, the decoder side of a stream |

## Conventions

The window terms are defined under Vocabulary below.

- **Stream items.** Each item is a `StreamedWindow`. `inputs` is a `WindowInputData`
  with `kind`, the full detector values (the imprint already included) and
  `imprint=None`; `meas_lost` and `det_dirty` are set by `StreamTableauSampler` and
  `None` from `StreamDEMSampler`. `target` is `None` except on the EPILOGUE window,
  where `TargetData.obs` is the observable value of the whole experiment. No per-window
  observable or imprint is returned: the decoder builds each imprint from its own
  committed corrections. `ObsAccumulator.reduce_obs()` returns a FLIP value: compare it
  with the EPILOGUE target directly under FLIP, and after XORing the observable
  baseline `UnitStructure.obs_baseline_for(k)` under RAW.
- **`StreamDEMSampler`** samples the Pauli layer only and refuses circuits with loss
  instructions. Body units are sampled in unit chunks of `chunk_units` units, each chunk
  when the first window holding one of its units comes up, and the chunk's imprint on
  the next `imprint_span` units is carried to the next chunk. Memory is bounded by the
  chunks of one window. Under RAW it XORs per-block detector baselines, so it requires
  `UnitStructure.body_baseline_periodic`.
- **`StreamTableauSampler`** simulates every shot block by block on the tiling of the
  template circuit (`UnitStructure.tiling`). Across a block boundary it carries the
  per-atom loss state, the inverse tableau (set on a fresh simulator for the next block),
  and the last `lookback` measurement values and loss flags. Every shot has the full
  circuit's distribution. FLIP requires `CircuitTiling.body_reference_periodic`. Its
  per-shot loop runs blocks outside and shots inside, so at equal seeds its shots differ
  from those of `TableauSampler`.

## Vocabulary

Units, the prologue, body units, the epilogue, owner units and `imprint_span` (the
paper's number `s` of nonzero subdiagonal blocks) are defined in
[`../../unit_structure/README.md`](../../unit_structure/README.md). A **window** holds
`commit_units + buffer_units` consecutive body units: the decoder commits corrections for
the first `commit_units`, the **commit region**, and uses the following `buffer_units`,
the **buffer**, as look-ahead. The **imprint** is what the mechanisms committed by
earlier windows add to a window's first `imprint_span` units, bool
`[n_shots, imprint_span * n_det_unit]`. `commit_units >= imprint_span` is required, so
that the imprint a window passes on depends on that window alone. A window's **kind**
(`WindowKind`) is PROLOGUE, BODY or EPILOGUE, the paper's three kinds of windows.

The layout is fixed before anything is drawn and exposed as `layouts`. With $k$ body
units, $c$ = `commit_units` and $b$ = `buffer_units`:

- one **PROLOGUE** window: the prologue's detectors and the first $\min(b, k)$ body
  units; it commits the prologue only;
- **BODY** windows at `body_start` $= 0, c, 2c, \dots$ while `body_start` $+ c + b \le k$,
  each committing its first $c$ units;
- one **EPILOGUE** window: the leftover units from `body_start` to $k$, then the
  epilogue's detectors; it commits everything it holds.

Every body unit is committed once. For $k = 9$, $c = 2$, $b = 1$:

| Window | `body_start` | Holds | Commits |
|---|---|---|---|
| PROLOGUE | 0 | prologue, unit 0 | prologue |
| BODY | $j$ = 0, 2, 4, 6 | units $j, j+1, j+2$ | units $j, j+1$ |
| EPILOGUE | 8 | unit 8, epilogue | unit 8, epilogue |

A window's `det_values` concatenate its blocks in stream order, each block's detectors in
`(round, id)` order; `meas_lost` and `det_dirty` cover the same blocks. Each block is
sampled once, so units shared by consecutive windows hold identical values, and the
committed detectors of a stream, concatenated, are the detector values of the full
circuit.
