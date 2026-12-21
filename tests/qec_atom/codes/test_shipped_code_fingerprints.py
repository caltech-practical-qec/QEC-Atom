"""
Content pins of every shipped code file in `data/codes/`, loaded with `CSSCode.load`.
"""

# ruff: noqa: E501

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from qec_atom.codes import CSSCode
from qec_atom.codes.schedules import schedule_to_edges

CODES = Path(__file__).resolve().parents[3] / "data" / "codes"

#: File stem to sha256 prefixes of hx, hz, lx, lz (uint8 bytes) and the sorted X and Z
#: schedule edges (int64 bytes).
FINGERPRINTS = {
    "gross_144_12_12": ("cbd9d0dc9c71be6f", "db93a57bfc18fe39", "b80405b72517c27e", "040c4eb6d51f5b64", "bb452d49ef1a4b97", "bb66083ae63ece6a"),
    "two_gross_288_12_18": ("facb47d7f75977a3", "5bf8deda5ad2b2b9", "610967a946404ab4", "f0610025a79bf6a6", "37e734227661e709", "e91280e8181962c3"),
}  # fmt: skip
FILES = sorted(CODES.glob("*.npz"))


def _fingerprint(array: np.ndarray) -> str:
    """
    First 16 hex digits of the sha256 of the array bytes.
    """
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def _sorted_edges(schedule: tuple[tuple[tuple[int, int], ...], ...]) -> np.ndarray:
    """
    Schedule edges sorted lexicographically by `(check, slot, qubit)`.
    """
    edges = schedule_to_edges(schedule)
    return edges[np.lexsort(edges.T[::-1])]


def test_every_shipped_file_is_fingerprinted() -> None:
    assert [p.stem for p in FILES] == sorted(FINGERPRINTS)


@pytest.mark.parametrize("path", FILES, ids=[p.stem for p in FILES])
def test_shipped_code_file_content(path: Path) -> None:
    code = CSSCode.load(path)
    observed = (
        _fingerprint(code.hx.astype(np.uint8)),
        _fingerprint(code.hz.astype(np.uint8)),
        _fingerprint(code.lx.astype(np.uint8)),
        _fingerprint(code.lz.astype(np.uint8)),
        _fingerprint(_sorted_edges(code.x_schedule)),
        _fingerprint(_sorted_edges(code.z_schedule)),
    )
    assert observed == FINGERPRINTS[path.stem]
