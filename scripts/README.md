# `scripts`

Command-line programs that run once and write a file: group dumps, code files and
precomputed datasets. Nothing in `src/qec_atom` imports them. Every Python script lists
its flags with `--help`; `build_gross_codes.py` and `pack_group_dump.py` print their
module docstring there as well.

## Data Flow

```
                               +---------------------------------------+
                               | GAP expression, ordering              |
                               +---------------------------------------+
                                                   |  group_dump.g (gap)
                                                   v
                               +---------------------------------------+
                               | JSON on standard output               |
                               +---------------------------------------+
                                                   |  pack_group_dump.py
                                                   v
                               +---------------------------------------+
                               | group dump                            |
                               | data/groups/<slug>__<ordering>.npz    |
                               +---------------------------------------+
                                                   |  build_gross_codes.py
                                                   v
+----------------------+       +---------------------------------------+
| input directory      | ----> | code file                             |
| (l, m, A, B)         |       | data/codes/<family>_<n>_<k>_<d>.npz   |
+----------------------+       +---------------------------------------+
                                                   |  precompute_dataset.py
                                                   v
+----------------------+       +---------------------------------------+
| .stim circuit        | ----> | LMDB dataset                          |
| (in place of a code) |       | (meta.json + shards)                  |
+----------------------+       +---------------------------------------+
```

## Files

| File | Contents |
|---|---|
| `group_dump.g` | GAP program: multiplication table, generators, irreps and (solvable groups only) minimal generating set of a finite group in a fixed element ordering, as exact JSON. |
| `pack_group_dump.py` | Converts that JSON into the group dump `.npz` that `GroupAlgebra` loads. Needs numpy only. |
| `build_gross_codes.py` | Builds bivariate bicycle codes (arXiv:2308.07915) as `LiftedProductCode` files and imports the gross and two-gross codes into `data/codes/`. |
| `precompute_dataset.py` | Builds a memory circuit from a code file, or loads a `.stim` circuit, injects atomic noise and samples it into an LMDB dataset; a stream sampler samples the memory from its window context instead of compiling the full circuit. |

## Conventions

- Element orderings: `sorted` is GAP's `AsSSortedList(G)`; `monomial` puts `x^i y^j`
  at position `i * m + j` and exists only for a direct product of two cyclic groups.
  The GAP computation is fixed, because trained models depend on the list order of the
  irreps and on the minimal generating set, and both depend on the element ordering.
- `tests/scripts/` loads each Python script by file path; the tests of `group_dump.g`
  (marker `gap`) run only where `gap` is on `PATH`.

## Usage

Group dump of any finite group, abelian or not (tested with GAP 4.11):

```bash
gap -q -c 'expression := "SymmetricGroup(3)";; ordering := "sorted";;' \
    scripts/group_dump.g < /dev/null > s3.json
python scripts/pack_group_dump.py s3.json --output my_groups
```

`< /dev/null` makes a GAP error exit instead of waiting in a break loop. Without
`--output` the dump goes to `data/groups/`. `GroupAlgebra.from_expression(expression,
directory="my_groups")` then loads it, and `LiftedProductCode.from_base_matrices` builds
a lifted-product code over it.

`build_gross_codes.py` reads input directories (`gross_canonical.npz` and
`canonical.json`) that are not part of the repository, which ships only the resulting
files in `data/codes/`.

Precomputed dataset of a memory experiment:

```bash
python scripts/precompute_dataset.py \
    --code data/codes/gross_144_12_12.npz --rounds 8 \
    --circuit-type onebit --tele-period 3 \
    --output-dir datasets --name gross144_onebit --num-shots 100000 \
    --p-dep-two 0.005 --p-meas 0.003 --p-loss-single 0.01 --num-workers 8
```

Without a noise flag the circuit is sampled as built or loaded; with any, the other
channels are 0. `--sampler stream_tableau` (or `stream_dem` for a lossless memory)
samples a memory too long to compile.
