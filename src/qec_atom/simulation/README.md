# `src/qec_atom/simulation`

Samplers that turn a noisy `stim.Circuit` into shots: full shots of a whole circuit, and
streams of windows of one long memory experiment. Lossy circuits are simulated exactly
with a stabilizer tableau; lossless circuits can also be sampled with stim.

## Data Flow

```
+---------------------+    +---------------------+    +---------------------+
| noisy stim.Circuit  |    | loss_writer         |    | WindowContext       |
+---------------------+    +---------------------+    +---------------------+
           |                          |  loss-applied circuit    |
           |                +---------+---------+                |
           |                |                   |                |
           v                v                   v                v
+-----------------------------------+   +-----------------------------------+
| full_shot_sampler                 |   | stream_sampler                    |
| TableauSampler,                   |   | StreamTableauSampler,             |
| DetectorSampler (lossless)        |   | StreamDEMSampler (lossless)       |
+-----------------------------------+   +-----------------------------------+
                  |                                       |
                  v                                       v
+-----------------------------------+   +-----------------------------------+
| SimData                           |   | StreamedWindow, ...               |
+-----------------------------------+   +-----------------------------------+
```

- `loss_writer` writes one shot's loss-applied circuit for `TableauSampler` and
  `StreamTableauSampler`, which sample lossy or lossless circuits. `DetectorSampler` and
  `StreamDEMSampler` do not use it.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Re-exports the four samplers. |
| [`loss_writer/`](loss_writer/README.md) | C++ core and Cython wrapper that sample atom loss and write a shot's loss-applied circuit, whole or segment by segment. |
| [`full_shot_sampler/`](full_shot_sampler/README.md) | `TableauSampler` and `DetectorSampler`: every detector and observable of a shot. |
| [`stream_sampler/`](stream_sampler/README.md) | `StreamTableauSampler`, `StreamDEMSampler`, the window layout and the decoder-side window joins. |

The Cython extensions are built with `python setup.py build_ext --inplace`.

## Conventions

- **Output.** Full-shot samplers return `SimData`; stream samplers yield
  `StreamedWindow`s. `det_values` and `obs` are bool `[n_shots, n_det]` and
  `[n_shots, n_obs]`, the paper's detector values and logical observables. `meas_lost`
  (bool `[n_shots, n_meas]`, True where the measured atom was lost; the paper's loss
  flags) and `det_dirty` (True where a detector depends on a lost measurement) are
  `None` exactly when the sampler is lossless.
- **Record convention.** Every sampler takes `convention` (`RecordConvention.RAW`, the
  default, or `FLIP`) and tags its output. RAW is the parity of the measurement record
  $M$, as the hardware reads it; FLIP is stim's detection event, the parity of
  $M \oplus M_0$ with $M_0$ the reference record. With $D$ the measurement-to-detector
  matrix, a lossless shot converts by $\texttt{FLIP} = \texttt{RAW} \oplus D M_0$
  (`baseline_parities` in `qec_atom.circuit_maps`); a lossy shot also needs
  `meas_lost`. DEM-based decoders consume FLIP. On circuits from `build_memory_circuit`
  $M_0 = 0$, so the two coincide.
- **Lost measurements.** The loss writer resets a lost atom in the orthogonal basis
  before its measurement, so the outcome is uniformly random. With `zero_meas_lost=True`
  (the default) the lost entries of the record (under FLIP, of $M \oplus M_0$) are set to
  0 before any parity. Dirty detectors keep their values.
- **Seeds.** Every sampler takes `seed: int | None`; `None` draws a nondeterministic
  seed. `TableauSampler` reproduces shots for a fixed seed under any split into
  `sample_batch` calls; `DetectorSampler` reproduces the same sequence of calls only.
  A stream sampler continues its generator across iterations: successive streams are
  independent, and a new sampler with the same seed reproduces the first stream.
