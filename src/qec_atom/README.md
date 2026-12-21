# `src/qec_atom`

The `qec_atom` package: quantum error-correcting codes, memory-experiment circuits with
neutral-atom noise and atom loss, shot samplers, LMDB datasets, and decoder evaluation.
Two root modules hold the measurement-level maps and the loss sites of a stim circuit.

## Data Flow

```
+---------------------------------+
| codes                           |
| CSSCode, LiftedProductCode      |
+---------------------------------+
                 |  build_memory_circuit
                 v
+---------------------------------+                 +-------------------------+
| experiment                      |    template     | unit_structure          |
| noisy stim.Circuit,             | --------------> | UnitStructure,          |
| FullShotContext                 |                 | CircuitTiling           |
+---------------------------------+                 +-------------------------+
                 |                                               |
                 |                                               v
                 |                                  +-------------------------+
                 |                                  | experiment              |
                 |                                  | WindowContext           |
                 |                                  +-------------------------+
                 |                                               |
                 +-----------------------------------------------+
                 |
                 v
+---------------------------------+
| simulation                      |
| full-shot and stream samplers   |
+---------------------------------+
                 |  SimData, StreamedWindow
                 v
+---------------------------------+
| data                            |
| shot containers, LMDB dataset   |
+---------------------------------+
                 |  InputData, TargetData
                 v
+---------------------------------+
| evaluation                      |
| Evaluator: block error rate,    |
| Wilson intervals                |
+---------------------------------+
```

- `experiment` appears twice: it builds the noisy circuit, and it cuts the
  `UnitStructure` of a short template circuit into a `WindowContext` for the stream
  samplers.
- `circuit_maps.py` is read by `experiment`, `unit_structure`, `simulation` and `data`;
  `loss_sites.py` is read by `unit_structure`.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring; re-exports nothing |
| `py.typed` | PEP 561 marker: the package ships type information |
| `circuit_maps.py` | Measurement-to-detector matrix `D`, observable support `O`, reference baseline, detector coordinates and rounds, round of each instruction position, loss-instruction test and strip, `SWAP` relabeling |
| `loss_sites.py` | `LossSiteTable` and `enumerate_loss_sites`: the `I_ERROR` / `II_ERROR` loss sites of a lossy circuit and the wires they lie on |
| [`codes/`](codes/README.md) | CSS and lifted-product codes, GF(2) algebra, group algebras, CNOT schedules |
| [`experiment/`](experiment/README.md) | Memory-circuit builders, the noise model, full-shot and window contexts |
| [`unit_structure/`](unit_structure/README.md) | Unit decomposition of a template circuit and its tiling |
| [`simulation/`](simulation/README.md) | Full-shot and stream samplers, the loss writer |
| [`data/`](data/README.md) | Shot containers, LMDB dataset writer and loaders |
| [`evaluation/`](evaluation/README.md) | Decoder protocol, evaluator, statistics |

## Conventions

- `D @ M` and `O @ M` give the RAW detector and observable values of a measurement
  record `M`; the baseline `(D M_0, O M_0)` of the reference record `M_0` converts
  between RAW values and stim's detection events (FLIP). The two conventions are defined
  in [`simulation/README.md`](simulation/README.md).
- Detectors carry exactly the coordinates `(x, y, round, type)`, type 0 for an X check
  and 1 for a Z check. An instruction, measurement or loss site belongs to the round of
  the first `DETECTOR` at or after it.
- Atom loss is written into circuits as `I_ERROR` (single site) and `II_ERROR` (pair
  site). A loss site is the paper's loss location. A wire is the lifetime of one atom
  between reloads (resets); the paper's wire ends at the atom's next measurement, and in
  the circuits of `build_memory_circuit` no loss site lies between that measurement and
  the reload, so the two definitions hold the same loss sites. Loss-site and wire
  indices refer to the flat circuit after `relabel_swaps`, in which a qubit label names
  one atom throughout.
