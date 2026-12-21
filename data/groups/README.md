# `data/groups`

The shipped group dumps: one `.npz` per finite group and element ordering, written by
`scripts/pack_group_dump.py` from the output of `scripts/group_dump.g`.
`GroupAlgebra.from_expression` and `GroupAlgebra.from_table` read them through
`GROUP_DUMP_DIR`. The directory belongs to the repository, not to the installed
package: another install passes its own directory of dumps with `directory=`.

## Files

| File | Contents |
|---|---|
| `directproduct_cyclicgroup_12_cyclicgroup_6__sorted.npz` | $C_{12} \times C_6$, sorted ordering: the group of `gross_144_12_12` (its stored `lp_multiplication_table`) |
| `directproduct_cyclicgroup_12_cyclicgroup_6__monomial.npz` | $C_{12} \times C_6$, monomial ordering: the qubit order within each block of `gross_144_12_12` |
| `directproduct_cyclicgroup_12_cyclicgroup_12__sorted.npz` | $C_{12} \times C_{12}$, sorted ordering: the group of `two_gross_288_12_18` (its stored `lp_multiplication_table`) |
| `directproduct_cyclicgroup_12_cyclicgroup_12__monomial.npz` | $C_{12} \times C_{12}$, monomial ordering: the qubit order within each block of `two_gross_288_12_18` |

## File format

The file name is `group_dump_name(expression, ordering)`: the lowercased GAP expression
with each run of non-alphanumeric characters replaced by `_` and the ends stripped, then
`__` and the ordering. `sorted` is GAP's `AsSSortedList(G)`; `monomial` puts `x^i y^j`
at position `i * m + j`. Each file (no pickle) holds the expression, the ordering, the
structure description, the multiplication table, the generators, the irreps with
`irrep_dims`, and the minimal generating set. Both groups are abelian, so every irrep
here is 1-dimensional. `GroupAlgebra.save` in `src/qec_atom/codes/group_algebra.py`
documents the keys and the irrep layout.
