# `src/qec_atom/evaluation`

Logical-error-rate evaluation of any decoder that maps `InputData` to predicted
observable values: integer block-error counters accumulated batch by batch, the
block and per-round error rates with Wilson score intervals, and JSON output.

## Data Flow

```
+-----------------------------------+
| (InputData, TargetData) batches   |
+-----------------------------------+
                  |  Decoder.predict(InputData)
                  v
+-----------------------------------+
| predictions                       |
| bool [n_shots, n_obs]             |
+-----------------------------------+
                  |  Evaluator.update(pred, target.obs, elapsed)
                  v
+-----------------------------------+
| RunningStatistics                 |
| (block-error counters)            |
+-----------------------------------+
                  |  Evaluator.reduce, compute_ler_metrics
                  v
+-----------------------------------+
| EvalResult                        |
+-----------------------------------+
                  |  save_results
                  v
+-----------------------------------+
| results.json                      |
+-----------------------------------+
```

- `save_results` also writes the hardware record of `collect_hardware_info(device)`.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Re-exports the public names of the modules below |
| `protocol.py` | `Decoder`, the structural protocol a decoder satisfies |
| `metrics.py` | `EvalResult` and the pure functions from counts to rates and Wilson intervals |
| `running_stats.py` | `RunningStatistics`, the integer block-error counters |
| `evaluator.py` | `Evaluator` (counters plus timing), the `run_evaluation` driver, and JSON output |

## Conventions

- The caller runs the decoder and passes predictions to `Evaluator.update`, so it
  decides what counts against throughput. `run_evaluation` is the driver for a
  `Decoder` and times the whole loop.
- A block error is a shot with at least one wrong observable. The per-round rate is
  `1 - (1 - ler) ** (1 / num_rounds)`; its interval bounds are the Wilson bounds on
  `ler` passed through the same map. `num_rounds` is an argument because a circuit
  does not state its round count.
- Predictions are compared bitwise with `TargetData.obs`, ignoring its `convention`
  tag: a decoder must predict in the convention of the target (logical flips under
  FLIP, observable values under RAW). The conventions are defined in
  [`../simulation/README.md`](../simulation/README.md).
