# QEC-Atom

QEC-Atom is a Python package, with Cython and C++ extensions, for memory experiments on
quantum error-correcting codes under neutral-atom noise with atom loss. It builds
lifted-product codes and their syndrome-extraction circuits with one-bit or Knill
teleportation rounds, injects a circuit-level noise model with atom loss, samples full
shots and long streams exactly with a stabilizer tableau, stores the shots as LMDB
datasets, and computes logical error rates. It accompanies the paper *Practical Quantum
Error Correction Decoding with Neutral-Atom Loss*, together with the decoder repository
QEC-BLT, which holds the decoders and the scripts that reproduce the paper's results.

```
          +-----------------------------------+
          | code file                         |
          | (data/codes/*.npz)                |
          +-----------------------------------+
                            |  CSSCode.load
                            v
          +-----------------------------------+
          | CSSCode                           |
          +-----------------------------------+
                            |  build_memory_circuit (MemoryCircuitParams)
                            v
          +-----------------------------------+
          | noiseless stim.Circuit            |
          +-----------------------------------+
                            |  inject_noise_atomic (AtomicNoiseParams)
                            v
          +-----------------------------------+
          | noisy stim.Circuit                |
          | (atom loss as I_ERROR, II_ERROR)  |
          +-----------------------------------+
                            |
             +--------------+--------------+
             |  sampler                    |  save_precomputed_dataset
             v                             v
+-------------------------+   +-------------------------+
| SimData                 |   | LMDB dataset            |
+-------------------------+   +-------------------------+
             |  split()                    |  LmdbDataset
             +--------------+--------------+
                            |
                            v
          +-----------------------------------+
          | InputData, TargetData             |
          +-----------------------------------+
                            |  Decoder.predict, Evaluator
                            v
          +-----------------------------------+
          | logical error rate,               |
          | Wilson intervals                  |
          +-----------------------------------+
```

- The sampler is `TableauSampler` (lossy or lossless) or `DetectorSampler` (lossless).
  For a memory too long to compile, `StreamTableauSampler` and `StreamDEMSampler`
  (lossless) sample a `WindowContext` window by window.
- `save_precomputed_dataset` runs a sampler itself and writes its shots; `LmdbDataset`
  reads them back as `(InputData, TargetData)` pairs.

## Repository layout

| Path | Contents |
|---|---|
| [`src/qec_atom/`](src/qec_atom/README.md) | The package: codes, circuits and noise, samplers, datasets, evaluation |
| [`scripts/`](scripts/README.md) | Command-line tools: dataset precomputation, the gross-code importer, group dumps |
| [`data/codes/`](data/codes/README.md) | The shipped code files: the gross and two-gross bivariate bicycle codes |
| [`data/groups/`](data/groups/README.md) | Group dumps (multiplication tables and irreps) of the shipped codes' lifting groups |
| `tests/` | The pytest suite: `tests/qec_atom/` mirrors the package, `tests/scripts/` the CLIs |

## Installation

Requires Python 3.11 or later and a C++17 compiler for the two Cython extensions.

```bash
pip install .                        # the package, with its extensions built
```

For development, an editable install with the test and lint tools:

```bash
pip install -e ".[dev]"
python setup.py build_ext --inplace  # rebuild after editing a .pyx, .pxd, .cpp or .h
```

The `ml` extra adds `torch`, which the data containers accept but do not require.
`data/codes/`, `data/groups/` and `scripts/` are not part of the installed package: run
the quick start and the scripts from the root of a checkout.

## Quick start

A Z-basis memory of the gross code with a one-bit teleportation round every 4 rounds,
under the paper's noise model at physical error rate `p`:

```python
from qec_atom.codes import CSSCode
from qec_atom.data import LmdbDataset, save_precomputed_dataset
from qec_atom.experiment import (
    AtomicNoiseParams,
    MemoryCircuitParams,
    build_memory_circuit,
    inject_noise_atomic,
)
from qec_atom.simulation import TableauSampler

code = CSSCode.load("data/codes/gross_144_12_12.npz")
memory = MemoryCircuitParams("Z", num_rounds=8, circuit_type="onebit", tele_period=4)
circuit = build_memory_circuit(code, memory)

p = 1e-3
noise = AtomicNoiseParams(
    p_reset=p / 2, p_meas=p / 2, p_data_meas=p / 2, p_dep_single=p / 2,
    p_dep_two=p / 2, p_loss_single=p / 2, p_loss_two=p / 2,
    p_dep_idle=p / 20, p_loss_idle=p / 20,
)
noisy = inject_noise_atomic(circuit, noise)

inputs, targets = TableauSampler(noisy, seed=1).sample_batch(256).split()

dataset_dir = save_precomputed_dataset(noisy, "gross144_onebit", 1_000, "outputs")
with LmdbDataset(dataset_dir) as ds:
    inp, tgt = ds[0]
```

The mapping from the paper's rate `p` to the `AtomicNoiseParams` fields is given in
[`src/qec_atom/experiment/README.md`](src/qec_atom/experiment/README.md).
`save_precomputed_dataset` refuses a directory that already holds a dataset; it starts
worker processes, so in a script the snippet goes under `if __name__ == "__main__":`.
The same pipeline runs from the command line with `scripts/precompute_dataset.py`.

## Tests

After the development install:

```bash
pytest -m "not slow"              # fast suite
pytest -m "not slow and not gpu"  # fast suite on a host without a CUDA GPU
pytest                            # adds the slow statistical checks
pytest -m throughput              # the samplers' shots-per-second floors on this host
```

The `gap` tests run `scripts/group_dump.g` and skip when the `gap` executable is not on
`PATH`.

## Citing

The paper this code accompanies: Ryan Liu, Zachary Mann, Lucas Tecot, Muzhou Ma,
Cho-Jui Hsieh, Hsin-Yuan Huang and Aditya Bhardwaj, *Practical Quantum Error Correction
Decoding with Neutral-Atom Loss*,
[arXiv:2612.30843](https://arxiv.org/abs/2612.30843) (2026).

```bibtex
@article{liu2026practical,
  title   = {Practical Quantum Error Correction Decoding with Neutral-Atom Loss},
  author  = {Liu, Ryan and Mann, Zachary and Tecot, Lucas and Ma, Muzhou and Hsieh, Cho-Jui and Huang, Hsin-Yuan and Bhardwaj, Aditya},
  journal = {arXiv preprint arXiv:2612.30843},
  year    = {2026},
}
```

The authors of this code are the authors of the paper. Ryan Liu, Zachary Mann and
Lucas Tecot contributed equally. Contact: Ryan Liu (ryanliu@caltech.edu), Zachary Mann
(zmann@caltech.edu), Lucas Tecot (lucasmtecot@ucla.edu). The ML training code is not
part of this repository; it is available from Ryan Liu on request.

## License

For academic and other non-commercial use only: the license is in `LICENSE`. Copyright
2026 California Institute of Technology and the Regents of the University of California.
