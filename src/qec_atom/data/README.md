# `src/qec_atom/data`

Containers that carry batches of shots from a sampler to a decoder, their
sliding-window subclasses, and the LMDB dataset format that stores sampled shots on
disk (writer, full-shot reader, and block reader for stream datasets).

## Data Flow

Shots in memory, from a sampler:

```
+-----------------------------+         +-----------------------------+
| full-shot sampler           |         | stream sampler              |
+-----------------------------+         +-----------------------------+
               |  sample_batch(n)                      |  iter(sampler)
               v                                       v
+-----------------------------+         +-----------------------------+
| SimData                     |         | StreamedWindow              |
+-----------------------------+         | (WindowInputData,           |
               |  split()               |  TargetData or None)        |
               v                        +-----------------------------+
+-----------------------------+
| InputData (decoder input),  |
| TargetData (decoder target) |
+-----------------------------+
```

Shots on disk, in an LMDB dataset:

```
            +---------------------------------+
            | stim.Circuit or WindowContext   |
            +---------------------------------+
                             |  save_precomputed_dataset
                             v
            +---------------------------------+
            | LMDB dataset                    |
            | <output_dir>/<name>/            |
            | meta.json, data_00000.mdb, ...  |
            +---------------------------------+
                             |
             +---------------+---------------+
             |  LmdbDataset[i]               |  StreamLmdbDataset.read_window()
             v                               v
+-------------------------+     +-------------------------+
| (InputData, TargetData) |     | StreamedWindow          |
| one shot                |     | of one WindowLayout     |
+-------------------------+     +-------------------------+
```

## Files

| File | Contents |
|---|---|
| `__init__.py` | Re-exports the containers, the dataset readers and writer, and `LMDB_FORMAT_VERSION` |
| `data_classes.py` | `QECData` base (indexing, `collate`, numpy/torch transport), `SimData`, `InputData`, `TargetData`, `RecordConvention` |
| `window_data.py` | `WindowKind`, the window containers `WindowSimData`, `WindowInputData`, `WindowTargetData`, and the stream item `StreamedWindow` |
| `lmdb_writer.py` | `save_precomputed_dataset`, the entry codec, and the shard plan |
| `stream_shots.py` | `FullShotsFromStream`, which gives a stream sampler the full-shot `sample_batch` interface for stream datasets, and `stream_circuit`, the full circuit of a `WindowContext` built from its tiling |
| `lmdb_dataset.py` | `LmdbDataset`, a map-style reader returning one shot per item |
| `lmdb_stream.py` | `StreamLmdbDataset`, which reads block ranges and windows of a stream dataset |

## Conventions

- Every container is a frozen dataclass. Array fields carry a leading shot axis, and
  `info` is a list with one metadata dict per shot. `InputData` holds everything in
  `SimData` except `obs`, so a decoder never sees the values it must predict. For a
  lossless sampler or dataset `meas_lost` and `det_dirty` are `None`.
- **Record convention.** `det_values` and `obs` are either RAW (parities of the
  measurement record) or FLIP (RAW XOR baseline, stim's detection events and logical
  flips). The bits do not reveal which, so every container carries a
  `RecordConvention` tag: `split()` copies it, `collate` refuses to mix it, and a
  dataset stores it in `meta.json`. A decoder built on a detector error model needs
  FLIP. Definitions: [`../simulation/README.md`](../simulation/README.md).
- **Torch transport.** A dataset item holds numpy arrays; a collator calls
  `to_tensor()`, `DataLoader(pin_memory=True)` calls `pin_memory()`, and the training
  loop calls `to(device)`. `meas_lost` stays a host numpy array throughout.
- **Windows.** The window terms (commit region, buffer, imprint, window kinds) are
  defined in
  [`../simulation/stream_sampler/README.md`](../simulation/stream_sampler/README.md).
  A stream sampler yields `StreamedWindow` items for evaluation: the
  input carries `imprint=None`, so the decoder builds the imprint from its own
  committed corrections, and only the `EPILOGUE` item carries a target. No sampler in
  QEC-Atom builds `WindowSimData` or `WindowTargetData`; they hold per-window
  training targets for a single-window sampler outside this package.

## Dataset format

A dataset is a directory holding `meta.json` and flat LMDB files
`data_{k:05d}.mdb`, one per shard. Shard `k` stores its shots under the keys
`b"00000000"`, `b"00000001"`, ...; global shot indices run through the shards in
order. Each entry is one shot: the fields `meas_lost`, `det_values`, `det_dirty`,
`obs`, each bit-packed in little bit order and concatenated. The two loss fields are
present only when `is_lossy`, which follows the circuit (loss instructions present),
not the sampler.

`meta.json` keys:

| Key | Meaning |
|---|---|
| `format_version` | on-disk layout version, `LMDB_FORMAT_VERSION` |
| `num_shots`, `shard_sizes` | total shots and shots per shard |
| `num_measurements`, `num_detectors`, `num_obs` | field widths in bits |
| `is_lossy` | whether entries hold `meas_lost` and `det_dirty` |
| `convention` | `"raw"` or `"flip"` |
| `sampler_kind`, `zero_meas_lost`, `loss_cancel_pauli` | sampler settings; the last only for tableau kinds |
| `seed`, `shard_seeds` | base seed and the sampler seed of each shard |
| `circuit` | full-shot datasets: the sampled circuit as stim text |
| `stream` | stream datasets: memory-circuit parameters, `num_body_units`, block widths, and the tiling's block circuits |

A stream dataset (written from a `WindowContext`) holds full shots in stream order:
the prologue, body units `0, 1, ...`, and the epilogue. Block `-1`
(`lmdb_stream.PROLOGUE`) is the prologue, block `u` is body unit `u`, and block
`num_body_units` is the epilogue. Its window layout is chosen at read time, so one
dataset serves any `commit_units` and `buffer_units`.
