"""
Pack the JSON that `scripts/group_dump.g` writes into a group dump `.npz`.

The file is named `<slug of the expression>__<ordering>.npz`, saved by
`GroupAlgebra.save` into `--output` (default: the checkout's `data/groups/`,
`GROUP_DUMP_DIR`). Needs numpy only: the JSON holds every value GAP computed, each
irrep entry as the exact pair `[conductor, coefficients]`. Any finite group can be
packed, non-abelian ones included.

Usage:

    gap -q -c 'expression := "DirectProduct(CyclicGroup(12), CyclicGroup(6))";;
        ordering := "monomial";;' scripts/group_dump.g < /dev/null > dump.json
    python scripts/pack_group_dump.py dump.json
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from fractions import Fraction
from pathlib import Path
from typing import NotRequired, TypedDict

import numpy as np
import numpy.typing as npt

from qec_atom.codes.group_algebra import (
    GROUP_DUMP_DIR,
    GROUP_DUMP_FORMAT_VERSION,
    GroupAlgebra,
    group_dump_name,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


#: One irrep entry as `group_dump.g` writes it: `[conductor, coefficients]`, each
#: coefficient an integer or, when it is not one, the string `"p/q"` of a rational.
CyclotomicJson = tuple[int, list[int | str]]
#: One irrep: a `d x d` list of rows of entries per element, in the element ordering.
IrrepJson = list[list[list[CyclotomicJson]]]


class GroupDumpJson(TypedDict):
    """
    The JSON object of `scripts/group_dump.g`; element positions are 0-based. The
    minimal generating set is absent for a group that is not solvable.
    """

    format_version: int
    expression: str
    ordering: str
    structure_description: str
    multiplication_table: list[list[int]]
    generators: list[int]
    minimal_generating_set: NotRequired[list[int]]
    irreps: list[IrrepJson]


def _cyclotomic_to_complex(conductor: int, coeffs: list[int]) -> complex:
    """
    Float value of the cyclotomic `sum_k coeffs[k] * E(conductor)^k`. The summation
    order is the one the irreps of trained models were computed with, so it must not
    change: a reordering changes the last bit.
    """
    if conductor == 1:
        return complex(float(coeffs[0]), 0.0)
    result = 0j
    for k, c in enumerate(coeffs):
        c_val = float(c)
        if c_val != 0:
            angle = 2 * math.pi * k / conductor
            result += c_val * complex(math.cos(angle), math.sin(angle))
    return result


def _entry_to_complex(conductor: int, coeffs: list[int | str]) -> complex:
    """
    Float value of one irrep entry. With integer coefficients it is exactly
    `_cyclotomic_to_complex`; with rational ones, the numerators over their common
    denominator `q` go through `_cyclotomic_to_complex` and the sum is divided by
    `q`.
    """
    exact = [Fraction(v) for v in coeffs]
    q = math.lcm(*(f.denominator for f in exact))
    value = _cyclotomic_to_complex(int(conductor), [int(f * q) for f in exact])
    return value if q == 1 else value / q


def _irrep_matrices(irrep: IrrepJson) -> npt.NDArray[np.complex128]:
    """
    One irrep of the JSON as a complex128 `[|G|, d, d]` array, entry by entry.
    """
    return np.array(
        [
            [[_entry_to_complex(c, co) for c, co in row] for row in matrix]
            for matrix in irrep
        ],
        dtype=np.complex128,
    )


def algebra_from_json(dump: GroupDumpJson) -> GroupAlgebra:
    """
    Build the `GroupAlgebra` of a parsed `group_dump.g` output.

    Raises:
        ValueError: If the format version is not `GROUP_DUMP_FORMAT_VERSION`, or
            `GroupAlgebra` refuses the table or an array.

    """
    version = int(dump["format_version"])
    if version != GROUP_DUMP_FORMAT_VERSION:
        raise ValueError(
            f"group_dump.g output has format version {version}; this packer reads "
            f"version {GROUP_DUMP_FORMAT_VERSION}"
        )
    return GroupAlgebra(
        np.array(dump["multiplication_table"], dtype=np.int64),
        dump["expression"],
        structure_description=dump["structure_description"],
        generators=dump["generators"],
        irreps=[_irrep_matrices(irrep) for irrep in dump["irreps"]],
        minimal_generating_set=dump.get("minimal_generating_set"),
        ordering=dump["ordering"],
    )


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("json", type=Path, help="output of scripts/group_dump.g")
    parser.add_argument(
        "--output",
        type=Path,
        default=GROUP_DUMP_DIR,
        help=f"destination directory (default: {GROUP_DUMP_DIR})",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> Path:
    """
    Pack one `group_dump.g` JSON file into `--output`.

    Returns:
        The path written.

    """
    args = _parse_args(argv)
    dump: GroupDumpJson = json.loads(args.json.read_text())
    algebra = algebra_from_json(dump)
    path = algebra.save(
        args.output / group_dump_name(algebra.expression, algebra.ordering)
    )
    log.info(
        "%s -> %s  |G|=%d  %s",
        args.json,
        path,
        algebra.order,
        algebra.structure_description,
    )
    return path


if __name__ == "__main__":
    main()
