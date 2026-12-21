# `src/qec_atom/codes`

CSS codes and their CNOT schedules. A code file in `data/codes/` is the only on-disk input
of a memory experiment: `qec_atom.experiment` builds circuits from a loaded code on
demand.
Nothing here runs GAP; a group enters as a multiplication table.

## Data Flow

```
+---------------------------+
| group dump                |
| (data/groups/*.npz)       |
+---------------------------+
              |  from_expression
              v
+---------------------------+           +---------------------------+
| GroupAlgebra              |           | check matrices hx, hz     |
+---------------------------+           +---------------------------+
              |  from_base_matrices (A, B)            |  from_check_matrices
              v                                       v
+---------------------------+           +---------------------------+
| LiftedProductCode         |           | CSSCode                   |
+---------------------------+           +---------------------------+
              |                                       |
              +-------------------+-------------------+
                                  |  save
                                  v
                    +---------------------------+
                    | code file                 |
                    | (data/codes/*.npz)        |
                    +---------------------------+
                                  |  CSSCode.load, LiftedProductCode.load
                                  v
                    +---------------------------+
                    | qec_atom.experiment       |
                    | (build_memory_circuit)    |
                    +---------------------------+
```

- `from_expression`, `from_base_matrices` and `from_check_matrices` are constructors of
  `GroupAlgebra`, `LiftedProductCode` and `CSSCode`. `from_base_matrices` also takes
  optional block schedules and logical operators `lx`, `lz`.
- `standard_codes` returns the small reference codes as `CSSCode`s.
- Every constructor and `load` runs `validate`.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Re-exports `CSSCode`, `gf2`, `Schedule`, `greedy_edge_coloring` and the small reference codes; lifted-product and group-algebra names come from their own modules |
| `gf2.py` | Dense GF(2) linear algebra and the sparse parity and OR products used across the package |
| `schedules.py` | The per-check `Schedule` type, greedy edge coloring, the edge-list file form |
| `css_code.py` | `CSSCode`: matrices, logicals, coordinates, schedules, `validate`, `.npz` save and load |
| `standard_codes.py` | Steane, repetition and rotated surface codes for tests and examples |
| `group_algebra.py` | `GroupAlgebra`: a finite group as a multiplication table, F_2[G] arithmetic, group dumps |
| `block_schedule.py` | Block-wise CNOT schedules of lifted products: default and seeded random packings, expansion to a `Schedule`, recovery from CX or CZ layers |
| `lifted_product.py` | `LiftedProductCode`, the LP check matrices, the canonical logical basis, metadata labels |

## Conventions

- **Matrices** are bool numpy arrays over GF(2): `hx` `[mx, n]`, `hz` `[mz, n]`, `lx`
  and `lz` `[k, n]` with `lx @ lz.T = I_k`. Products go through `gf2.matmul`, since
  numpy's `bool @ bool` is an OR rather than a parity. Indices are 0-based; ancilla qubit
  indices are assigned by the circuit builder, not by the code.
- **Validation.** Every public constructor and `load` calls `validate`; instantiating
  the dataclass directly checks only dtypes and shapes.
- **CNOT schedule.** Entry `j` of `x_schedule` (`z_schedule`) lists the `(slot,
  data_qubit)` pairs of X (Z) check `j`. A serial code (`interleaved=False`) runs all X
  slots, then all Z slots, and the teleportation gadgets of `qec_atom.experiment` are
  oriented for this X-first order (section "Gadget orientation" of
  [`../experiment/README.md`](../experiment/README.md)). An interleaved code puts both
  types on one slot axis, and `validate` then requires every X and Z check pair to
  commute under the schedule.
- **Lifted products.** `LiftedProductCode` is LP(A, B) over F_2[G] for base matrices
  stored as bool `[m, n, |G|]` coefficient tensors. An *LP block* is `|G|` consecutive
  qubits or checks; qubit blocks split into a first sector (`n_a * n_b` blocks) and a
  second sector (`m_a * m_b` blocks). *GAP ordering* is the element ordering of the
  code's `GroupAlgebra`; `qubit_relabeling` maps it to the *physical ordering* within
  every block, in which `hx`, `hz`, `lx`, `lz` and the schedules are stored.
- **Labels.** `metadata["lp"]["logical_basis"]` names the logical basis: `canonical`
  and `generic` are derived by `from_base_matrices`, the others (`translation_orbit`,
  `canonical_orbit`, `min_weight_z`, `min_weight_x`) mark supplied operators.
  `metadata["schedule"]["kind"]` names the source of the CNOT schedule; the set of kinds
  is open, so code that branches on it must accept unknown values.

## Code file format

One `.npz` per code, read with `allow_pickle=False`; strings and the JSON `metadata` are
uint8 byte arrays.

| Key | Content |
|---|---|
| `code_class`, `format_version` | Class name and `FORMAT_VERSION` |
| `hx`, `hz`, `lx`, `lz` | The matrices, physical ordering |
| `qubit_coords`, `x_stab_coords`, `z_stab_coords` | Data, X-ancilla and Z-ancilla coordinates, float64 `[rows, 2]` |
| `x_schedule_edges`, `z_schedule_edges` | Schedules as int64 `(check, slot, qubit)` rows |
| `interleaved`, `name`, `metadata` | Schedule flag, code name, JSON sections |
| `lp_group_expression`, `lp_multiplication_table` | LP only: GAP expression (a label) and uint32 `[|G|, |G|]` table |
| `lp_h_a`, `lp_h_b` | LP only: base matrices `A`, `B` |
| `lp_has_relabelling`, `lp_qubit_relabelling` | LP only: whether a relabeling is set, and the permutation |

`CSSCode.load` opens any code file as a plain `CSSCode`. `LiftedProductCode.load`
rebuilds the group algebra from the stored table, so it needs neither GAP nor a group
dump. [`data/codes/`](../../../data/codes/README.md) and
[`data/groups/`](../../../data/groups/README.md) sit at the repository root and exist in a
checkout only, not in an installed wheel.
