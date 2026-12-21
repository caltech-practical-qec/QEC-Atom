# `data/codes`

The shipped code files: the gross and two-gross bivariate bicycle codes of
arXiv:2308.07915, written by `scripts/build_gross_codes.py`. Experiments load them with
`CSSCode.load` or `LiftedProductCode.load`; neither needs GAP or a group dump. The small
reference codes (repetition, Steane, rotated surface) are built by
`qec_atom.codes.standard_codes` and have no file.

## Files

| File | Contents |
|---|---|
| `gross_144_12_12.npz` | Gross code [[144, 12, 12]]: `l, m` = 12, 6; `A = x^3 + y + y^2`, `B = y^3 + x + x^2`; block-wise CNOT schedule whose hook-error awareness is not documented (`bundle_blockwise`); translation-orbit logical basis of weight 12 |
| `two_gross_288_12_18.npz` | Two-gross code [[288, 12, 18]]: `l, m` = 12, 12; `A = x^3 + y^2 + y^7`, `B = y^3 + x + x^2`; seeded random block-wise CNOT schedule, not hook-aware (`random_blockwise`); translation-orbit logical basis of weight 20 |

Both schedules have 6 CNOT layers per half-round. The two-gross schedule is valid but
is not the hook-error-aware syndrome cycle of arXiv:2308.07915. The schedule kind in
parentheses is `metadata["schedule"]["kind"]`.

## File format

Each file is a `LiftedProductCode` `.npz` (format version 2, no pickle): check matrices
`hx = [A | B]` and `hz = [B^T | A^T]`, with `x = S_l ⊗ I_m`, `y = I_l ⊗ S_m` and the
monomial `x^i y^j` at position `i * m + j` of each block; logical operators `lx`, `lz`
with `lx @ lz.T = I`; coordinates; CNOT schedule edges; the `lp_*` arrays (multiplication
table of the group in the sorted ordering, base matrices, qubit relabeling); and
`metadata` with the sections `code_params`, `bivariate_bicycle`, `schedule`, `lp` and
`source`. The keys are listed in
[`src/qec_atom/codes/README.md`](../../src/qec_atom/codes/README.md).
