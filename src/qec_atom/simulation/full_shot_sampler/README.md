# `src/qec_atom/simulation/full_shot_sampler`

The two full-shot samplers. Each returns every detector and observable of a noisy circuit
per shot as a `SimData`, and each is named after its backend. `TableauSampler` is the
exact sampler for lossy circuits and serves as ground truth for the other samplers.

## Data Flow

`TableauSampler`, per shot:

```
+---------------------------------+
| stim.Circuit                    |
| (lossy or lossless)             |
+---------------------------------+
                 |  loss writer (mt19937_64)
                 v
+---------------------------------+
| loss-applied circuit text,      |
| meas_lost                       |
+---------------------------------+
                 |  stim.TableauSimulator
                 v
+---------------------------------+
| measurement record M            |
+---------------------------------+
                 |  zero lost entries, parities with D and O
                 v
+---------------------------------+
| SimData                         |
+---------------------------------+
```

- Under FLIP the record is XORed with the reference record `M_0` before the parities.
- `SimData` holds `obs`, `meas_lost`, `det_values`, `det_dirty`, `info`, `convention`.

`DetectorSampler`:

```
+---------------------------------+
| stim.Circuit (lossless)         |
+---------------------------------+
                 |  stim detector sampler
                 v
+---------------------------------+
| detection events (FLIP)         |
+---------------------------------+
                 |  XOR baseline (D M_0, O M_0) under RAW
                 v
+---------------------------------+
| SimData                         |
| (meas_lost, det_dirty = None)   |
+---------------------------------+
```

## Files

| File | Contents |
|---|---|
| `__init__.py` | Re-exports `DetectorSampler` and `TableauSampler`. |
| `tableau_sampler.pyx` | `TableauSampler`: one loss writer call and one tableau simulation per shot. Cimports the loss writer, so the C++ core is compiled only into the loss writer extension. |
| `tableau_sampler.pyi` | Type stub of the extension. |
| `detector_sampler.py` | `DetectorSampler`: vectorized sampling of lossless circuits with stim's compiled detector sampler. |

## Conventions

- `sample()` returns one shot with a leading axis of length 1; `sample_batch(n)` returns
  `n` shots.
- `TableauSampler` draws every loss event and every simulator seed from one
  `mt19937_64`, so a fixed seed fixes the loss-applied circuit and the simulator seed of
  every shot. The loss model is described in
  [`../loss_writer/README.md`](../loss_writer/README.md).
- With `zero_meas_lost=True`, a lost data qubit in an observable's support contributes 0
  to the observable; with False its random outcome makes the observable uniformly random.
