# `src/qec_atom/unit_structure/_parse`

The private stages of `parse_unit_structure`, in the order it runs them. Each stage takes
the previous one's frozen result. The modules import only one another,
`qec_atom.unit_structure.types`, `qec_atom.circuit_maps`, `qec_atom.loss_sites` and
`qec_atom.codes`. Nothing outside `qec_atom.unit_structure` imports this package, except
the tests.

## Data Flow

```
                               +-------------------------------+
                               | template circuit              |
                               | (lossy or lossless)           |
                               +-------------------------------+
                                               |  _extract_dem
                                               v
                               +-------------------------------+
                               | _DemView                      |
                               +-------------------------------+
                                               |  partition_units
                                               v
                               +-------------------------------+
                               | UnitPartition                 |
                               +-------------------------------+
                                               |  unit_boundaries
                                               v
+-----------------------+      +-------------------------------+
| loss form per unit    | ---> | prologue_units,               |
| (lossy template only) |      | epilogue_units                |
+-----------------------+      +-------------------------------+
                                               |  assemble_unit_structure
                                               v
                               +-------------------------------+
                               | _Layers                       |
                               | (structure without tiling)    |
                               +-------------------------------+
                                               |  tile
                                               v
                               +-------------------------------+
                               | CircuitTiling                 |
                               +-------------------------------+
                                               |  check_fixed_point
                                               v
                               +-------------------------------+
                               | UnitStructure                 |
                               +-------------------------------+
```

- `_extract_dem` and `partition_units` read the Pauli template: the template with its
  loss instructions stripped.
- `loss_footprints` and `loss_forms` give the loss forms of a lossy template.
- `tile` cuts the template as supplied at the block boundaries of `_Layers`.
- `check_fixed_point` refuses a body that changes the noiseless state;
  `_Layers.with_tiling(tiling)` then returns the `UnitStructure`.

## Files

| File | Contents |
|---|---|
| `__init__.py` | Package docstring; re-exports nothing |
| `dem_view.py` | `_DemView`: the flattened DEM with detector rounds, coordinates and baselines |
| `partition.py` | `partition_units`: the DEM split into declared units, owners and unit forms |
| `loss_form.py` | Loss footprints and loss forms of a lossy template; unreloaded-wire check |
| `boundary.py` | `boundary_units`, `unit_boundaries`, `MIN_BODY_UNITS`: the block widths |
| `assemble.py` | `assemble_unit_structure`: the block maps at those widths |
| `tiling.py` | `tile`: the circuit cut into block circuits with per-block matrices |
| `fixed_point.py` | `check_fixed_point`: the body maps the noiseless state to itself |
