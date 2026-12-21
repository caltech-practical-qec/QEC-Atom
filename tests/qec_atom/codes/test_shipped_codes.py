"""
Lifted-product structure of the shipped code files in `data/codes/`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from qec_atom.codes.lifted_product import (
    LOGICAL_BASIS_TRANSLATION_ORBIT,
    SCHEDULE_RANDOM_BLOCKWISE,
    LiftedProductCode,
)

CODES = Path(__file__).resolve().parents[3] / "data" / "codes"

#: Family to (source kind, logical basis, layers per half-round, schedule kind,
#: hook_aware).
FAMILIES = {
    "gross": ("gross_canonical", LOGICAL_BASIS_TRANSLATION_ORBIT, 6, "bundle_blockwise", None),
    "two_gross": ("gross_canonical", LOGICAL_BASIS_TRANSLATION_ORBIT, 6, SCHEDULE_RANDOM_BLOCKWISE, False),
}

FILES = sorted(p for p in CODES.glob("*.npz") if p.stem.rsplit("_", 3)[0] in FAMILIES)


def _family(stem: str) -> str:
    """
    Family of a file stem: `two_gross_288_12_18` gives `two_gross`.
    """
    return stem.rsplit("_", 3)[0]


@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_shipped_code_file(path: Path) -> None:
    kind, basis, layers_per_half_round, schedule_kind, hook_aware = FAMILIES[_family(path.stem)]
    code = LiftedProductCode.load(path)
    assert code.metadata["schedule"]["kind"] == schedule_kind
    assert code.metadata["schedule"]["hook_aware"] is hook_aware
    assert code.metadata["schedule"]["layers_per_half_round"] == [layers_per_half_round] * 2
    for schedule in (code.x_schedule, code.z_schedule):
        assert max(slot for entries in schedule for slot, _ in entries) + 1 == layers_per_half_round
    n, k, d = (int(part) for part in path.stem.rsplit("_", 3)[1:])
    assert (code.name, code.n, code.k) == (path.stem, n, k)
    assert code.metadata["code_params"] == {"n": n, "k": k, "d": d}
    assert code.metadata["lp"]["logical_basis"] == basis
    assert code.metadata["source"]["kind"] == kind
    assert code.metadata["source"]["distance_record"]["runs"]
    assert code.metadata["bivariate_bicycle"]["l"] * code.metadata["bivariate_bicycle"]["m"] == code.group_order
    assert len({int(w) for w in code.lx.sum(axis=1)}) == 1
    assert len({int(w) for w in code.lz.sum(axis=1)}) == 1
