"""
Build bivariate bicycle codes (arXiv:2308.07915) as `LiftedProductCode` files.

Each DIR is an upstream directory holding `gross_canonical.npz` (`Hx`, `Hz`, `Lx`,
`Lz`), `canonical.json` (`l`, `m`, `A`, `B`, the `code` string, `distance.d`) and
optionally `distance_record.json`. These directories are not part of the repository.

The stored check matrices must equal BB(l, m; A, B) of the JSON, the stored logical
operators are kept as the translation-orbit basis, and the X and Z CNOT schedules are
random block-wise schedules seeded with `--schedule-seed` and `--schedule-seed` + 1,
unless `--schedule` copies them from an existing code file. The output file name comes
from the `code` string: "two-gross [[288,12,18]] ..." gives `two_gross_288_12_18.npz`.

Example:
    python scripts/build_gross_codes.py DIR --output data/codes

"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from qec_atom.codes.block_schedule import BlockSchedule, random_blockwise_schedule
from qec_atom.codes.group_algebra import GroupAlgebra
from qec_atom.codes.lifted_product import (
    LOGICAL_BASIS_TRANSLATION_ORBIT,
    SCHEDULE_RANDOM_BLOCKWISE,
    LiftedProductCode,
)
from qec_atom.codes.schedules import Schedule, edges_to_schedule

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

BoolMatrix = npt.NDArray[np.bool_]
#: Exponents `(i, j)` of the monomial `x**i * y**j`.
Monomial = tuple[int, int]

DEFAULT_SCHEDULE_SEED = 2308
# File names in an upstream directory; the distance record is optional.
CANONICAL_NPZ = "gross_canonical.npz"
CANONICAL_JSON = "canonical.json"
DISTANCE_JSON = "distance_record.json"
#: Saved as `metadata["bivariate_bicycle"]["conventions"]`.
CONVENTIONS = (
    "Hx=[A|B], Hz=[B^T|A^T], x=S_l(x)I_m, y=I_l(x)S_m, monomial (i,j) at index i*m+j, "
    "qubit blocks [L|R], S e_i = e_{i+1}"
)
#: Saved as `metadata["schedule"]["note"]` of a schedule loaded by `--schedule`.
LOADED_SCHEDULE_NOTE = (
    "block-wise CNOT schedule loaded from an existing code file rather than "
    "rebuilt; hook awareness undocumented"
)
#: Saved as `metadata["schedule"]["note"]` of a seeded schedule. The wording is frozen:
#: the shipped files hold it.
RANDOM_SCHEDULE_NOTE = (
    "seeded random order of the block-wise CNOT layers (random edge coloring by "
    "blocks); NOT the hook-error-aware syndrome cycle of arXiv:2308.07915"
)

#: Family name and `[[n,k,d]]` at the start of a `code` string.
_CODE_STRING = re.compile(r"^\s*([A-Za-z][A-Za-z0-9-]*)\s+\[\[(\d+),(\d+),(\d+)\]\]")


def bivariate_bicycle_code(
    l: int,
    m: int,
    a_terms: Sequence[Monomial],
    b_terms: Sequence[Monomial],
    *,
    name: str = "bivariate_bicycle",
    lx: npt.ArrayLike | None = None,
    lz: npt.ArrayLike | None = None,
    logical_basis: str | None = None,
    x_block_schedule: BlockSchedule | None = None,
    z_block_schedule: BlockSchedule | None = None,
    schedule_seed: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> LiftedProductCode:
    """
    Build the bivariate bicycle code BB(l, m; A, B), `hx = [A | B]`, `hz = [B.T | A.T]`.

    The code is LP(A, B) over the shipped sorted group dump of
    `DirectProduct(CyclicGroup(l), CyclicGroup(m))`, relabeled so `x**i * y**j` sits
    at position `i * m + j` of every block: the textbook matrices with
    `x = kron(S_l, I_m)`, `y = kron(I_l, S_m)`. Metadata exponents are mod l, m.

    Args:
        l, m: Orders of the two cyclic factors, each at least 2.
        a_terms, b_terms: Monomials of `A` and `B`.
        name: Code name.
        lx, lz, logical_basis: As in `LiftedProductCode.from_base_matrices`.
        x_block_schedule, z_block_schedule: Explicit block schedules; not combined
            with `schedule_seed`.
        schedule_seed: Seed `s` of `random_blockwise_schedule` for X, `s + 1` for Z;
            None keeps the default or explicit schedules.
        metadata: Further metadata sections; `bivariate_bicycle` is added.

    Raises:
        ValueError: On invalid arguments, a group without a shipped dump, or an
            invalid code.

    """
    if l < 2 or m < 2:
        raise ValueError(f"l and m must be at least 2, got l={l}, m={m}")
    if not a_terms or not b_terms:
        raise ValueError("A and B need at least one monomial each")
    if schedule_seed is not None and (
        x_block_schedule is not None or z_block_schedule is not None
    ):
        raise ValueError("supply either schedule_seed or explicit block schedules")
    algebra = GroupAlgebra.from_expression(
        f"DirectProduct(CyclicGroup({l}), CyclicGroup({m}))"
    )
    monomials = monomial_positions(algebra, l, m)
    relabeling = np.empty(l * m, dtype=np.int64)
    relabeling[monomials.reshape(-1)] = np.arange(l * m)
    base_a = [[[int(monomials[i % l, j % m]) for i, j in a_terms]]]
    base_b = [[[int(monomials[i % l, j % m]) for i, j in b_terms]]]
    bb_metadata = {
        "l": l,
        "m": m,
        "a": [[int(i) % l, int(j) % m] for i, j in a_terms],
        "b": [[int(i) % l, int(j) % m] for i, j in b_terms],
        "conventions": CONVENTIONS,
    }
    full_metadata = {**(metadata or {}), "bivariate_bicycle": bb_metadata}
    if schedule_seed is not None:
        a_tensor = algebra.parse_base_matrix(base_a)
        b_tensor = algebra.parse_base_matrix(base_b)
        seed_x, seed_z = int(schedule_seed), int(schedule_seed) + 1
        x_block_schedule = random_blockwise_schedule(
            a_tensor, b_tensor, algebra, "X", seed_x
        )
        z_block_schedule = random_blockwise_schedule(
            a_tensor, b_tensor, algebra, "Z", seed_z
        )
        full_metadata["schedule"] = {
            "kind": SCHEDULE_RANDOM_BLOCKWISE,
            "seed": seed_x,
            "seed_x": seed_x,
            "seed_z": seed_z,
            "hook_aware": False,
            "layers_per_half_round": [len(x_block_schedule), len(z_block_schedule)],
            "note": RANDOM_SCHEDULE_NOTE,
        }
    return LiftedProductCode.from_base_matrices(
        algebra,
        base_a,
        base_b,
        name=name,
        qubit_relabeling=relabeling,
        x_block_schedule=x_block_schedule,
        z_block_schedule=z_block_schedule,
        lx=lx,
        lz=lz,
        logical_basis=logical_basis,
        metadata=full_metadata,
    )


@dataclasses.dataclass(frozen=True)
class GrossUpstream:
    """
    The contents of one gross upstream directory.

    Attributes:
        hx: Stored X checks `Hx`, reduced mod 2 to bool.
        hz: Stored Z checks `Hz`, likewise.
        lx: Stored X logical operators `Lx` of the translation-orbit basis.
        lz: Stored Z logical operators `Lz`.
        canonical: Parsed `canonical.json`.
        distance: Parsed `distance_record.json`, or None when the file is absent.

    """

    directory: Path
    hx: BoolMatrix
    hz: BoolMatrix
    lx: BoolMatrix
    lz: BoolMatrix
    canonical: dict[str, Any]
    distance: dict[str, Any] | None


def read_gross_upstream(directory: str | Path) -> GrossUpstream:
    """
    Load an upstream directory: the four matrices of `gross_canonical.npz`,
    `canonical.json`, and `distance_record.json` when present.
    """
    path = Path(directory)
    arrays = np.load(path / CANONICAL_NPZ, allow_pickle=False)
    matrices = {
        key: np.asarray(np.asarray(arrays[key], dtype=np.int64) % 2, dtype=bool)
        for key in ("Hx", "Hz", "Lx", "Lz")
    }
    canonical: dict[str, Any] = json.loads((path / CANONICAL_JSON).read_text())
    distance_path = path / DISTANCE_JSON
    distance: dict[str, Any] | None = (
        json.loads(distance_path.read_text()) if distance_path.exists() else None
    )
    return GrossUpstream(
        directory=path,
        hx=matrices["Hx"],
        hz=matrices["Hz"],
        lx=matrices["Lx"],
        lz=matrices["Lz"],
        canonical=canonical,
        distance=distance,
    )


def lifted_product_from_gross(
    source: GrossUpstream,
    *,
    name: str,
    provenance: dict[str, Any] | None = None,
    schedule_seed: int = DEFAULT_SCHEDULE_SEED,
    schedule: Path | None = None,
) -> LiftedProductCode:
    """
    Build the `LiftedProductCode` of an upstream directory.

    The stored `Hx`, `Hz` must equal BB(l, m; A, B) of `canonical.json` (checked before
    the logical operators); `Lx`, `Lz` are kept bit-identical as the translation-orbit
    basis.

    Args:
        source: The loaded upstream directory.
        name: Code name, also the output file stem.
        provenance: Merged into `metadata["source"]`.
        schedule_seed: Seed of the X schedule; the Z schedule uses
            `schedule_seed + 1`.
        schedule: Code `.npz` whose CNOT schedules replace the seeded ones.

    Raises:
        ValueError: If `canonical.json` has no `distance.d`, the stored matrices differ
            from BB(l, m; A, B), the logical operators fail validation, or `schedule`
            holds no valid schedule.

    """
    spec = source.canonical
    l, m = int(spec["l"]), int(spec["m"])
    a_terms = [(int(i), int(j)) for i, j in spec["A"]]
    b_terms = [(int(i), int(j)) for i, j in spec["B"]]
    try:
        distance = int(spec["distance"]["d"])
    except (KeyError, TypeError) as exc:
        raise ValueError(
            f"{CANONICAL_JSON} of {source.directory} has no "
            f"'distance': {{'d': ...}}; the distance is required there, unlike "
            f"the optional {DISTANCE_JSON}"
        ) from exc
    metadata = {
        "code_params": {
            "n": int(source.hx.shape[1]),
            "k": int(source.lx.shape[0]),
            "d": distance,
        },
        "source": {
            # Frozen on-disk value; it names the gross upstream directory.
            "kind": "gross_canonical",
            **(provenance or {}),
            "files": [CANONICAL_NPZ, CANONICAL_JSON, DISTANCE_JSON],
            "code": spec.get("code"),
            "conventions": spec.get("conventions"),
            "basis": spec.get("basis"),
            "distance_record": source.distance,
        },
    }
    probe = bivariate_bicycle_code(l, m, a_terms, b_terms)
    if not (
        np.array_equal(probe.hx, source.hx) and np.array_equal(probe.hz, source.hz)
    ):
        raise ValueError(
            f"{source.directory}: stored Hx/Hz are not BB({l}, {m}; A, B) "
            "of canonical.json"
        )
    code = bivariate_bicycle_code(
        l,
        m,
        a_terms,
        b_terms,
        name=name,
        lx=source.lx,
        lz=source.lz,
        logical_basis=LOGICAL_BASIS_TRANSLATION_ORBIT,
        schedule_seed=schedule_seed,
        metadata=metadata,
    )
    if schedule is not None:
        x_schedule, z_schedule, schedule_meta = _load_schedule(schedule)
        code = dataclasses.replace(
            code,
            x_schedule=x_schedule,
            z_schedule=z_schedule,
            metadata={**code.metadata, "schedule": schedule_meta},
        )
        code.validate()
    return code


def monomial_positions(algebra: GroupAlgebra, l: int, m: int) -> npt.NDArray[np.int64]:
    """
    Element positions of the monomials `x**i * y**j`, `x, y = algebra.generators`.

    Returns:
        int64 `[l, m]`, entry `(i, j)` the position of `x**i * y**j`.

    """
    table = algebra.multiplication_table.astype(np.int64)
    x, y = (int(g) for g in algebra.generators)
    out = np.empty((l, m), dtype=np.int64)
    x_power = algebra.identity_index
    for i in range(l):
        element = x_power
        for j in range(m):
            out[i, j] = element
            element = int(table[element, y])
        x_power = int(table[x_power, x])
    return out


def _load_schedule(path: Path) -> tuple[Schedule, Schedule, dict[str, Any]]:
    """
    Load the CNOT schedules of an existing code `.npz`, to keep them across a rebuild.

    No builder here reproduces the designed schedule of `gross_144_12_12`; its code
    file is the only record of it.

    Args:
        path: The code `.npz` to load the schedules from.

    Returns:
        The X and Z schedules and the `metadata["schedule"]` entry that labels them
        `bundle_blockwise`.

    Raises:
        ValueError: If the file has no schedule.

    """
    with np.load(path, allow_pickle=False) as data:
        if "x_schedule_edges" not in data:
            raise ValueError(f"{path} has no schedule to load")
        x_schedule = edges_to_schedule(data["x_schedule_edges"], data["hx"].shape[0])
        z_schedule = edges_to_schedule(data["z_schedule_edges"], data["hz"].shape[0])
    layers_per_half_round = [
        max(slot for entries in s for slot, _ in entries) + 1
        for s in (x_schedule, z_schedule)
    ]
    return (
        x_schedule,
        z_schedule,
        {
            "kind": "bundle_blockwise",
            "hook_aware": None,
            "layers_per_half_round": layers_per_half_round,
            "note": LOADED_SCHEDULE_NOTE,
            "source_file": path.name,
        },
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "sources",
        nargs="+",
        type=Path,
        metavar="DIR",
        help="upstream directories (gross_canonical.npz and canonical.json)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/codes"),
        help="destination directory (default: data/codes)",
    )
    parser.add_argument(
        "--origin",
        default=None,
        help="free-text provenance recorded as metadata['source']['origin']",
    )
    parser.add_argument(
        "--schedule",
        type=Path,
        default=None,
        help=(
            "an existing code .npz whose CNOT schedules to keep; the random "
            "schedule is still built and then replaced, so --schedule-seed is ignored"
        ),
    )
    parser.add_argument(
        "--schedule-seed",
        type=int,
        default=DEFAULT_SCHEDULE_SEED,
        help=(
            "seed of the random block-wise CNOT schedule of the X half-round, the "
            "Z half-round using seed + 1 "
            f"(default {DEFAULT_SCHEDULE_SEED}); recorded in metadata['schedule']"
        ),
    )
    return parser.parse_args(argv)


def _file_name(code_string: str) -> str:
    """
    Output file stem of an upstream `code` string: `"two-gross [[288,12,18]] ..."`
    gives `two_gross_288_12_18`.

    Raises:
        ValueError: If the string does not start with a family name and `[[n,k,d]]`.

    """
    match = _CODE_STRING.match(code_string)
    if match is None:
        raise ValueError(f"cannot read family and [[n,k,d]] from {code_string!r}")
    family, n, k, d = match.groups()
    return f"{family.replace('-', '_')}_{n}_{k}_{d}"


def main(argv: list[str] | None = None) -> list[Path]:
    """
    Import every upstream directory named on the command line into `--output`.

    Returns:
        The paths written, one per directory argument.

    Raises:
        ValueError: If two directories map to one file name; the file the first one
            wrote is kept.

    """
    args = _parse_args(argv)
    written: list[Path] = []
    for directory in args.sources:
        source = read_gross_upstream(directory)
        name = _file_name(str(source.canonical["code"]))
        provenance = {"path": directory.as_posix(), "origin": args.origin}
        code = lifted_product_from_gross(
            source,
            name=name,
            provenance=provenance,
            schedule_seed=args.schedule_seed,
            schedule=args.schedule,
        )
        path = args.output / f"{name}.npz"
        if path in written:
            raise ValueError(f"two upstream directories map to {path.name}")
        code.save(path)
        log.info(
            "%s -> %s  n=%d k=%d |G|=%d",
            directory,
            path,
            code.n,
            code.k,
            code.group_order,
        )
        written.append(path)
    return written


if __name__ == "__main__":
    main()
