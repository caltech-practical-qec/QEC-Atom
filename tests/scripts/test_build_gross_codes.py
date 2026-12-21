"""
Tests for `scripts/build_gross_codes.py`.
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Callable
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from qec_atom.codes import CSSCode, gf2
from qec_atom.codes.block_schedule import random_blockwise_schedule
from qec_atom.codes.group_algebra import GroupAlgebra
from qec_atom.codes.lifted_product import (
    LOGICAL_BASIS_TRANSLATION_ORBIT,
    LiftedProductCode,
)

CODES = Path(__file__).resolve().parents[2] / "data" / "codes"
#: `(l, m, A, B)` of the `[[144, 12, 12]]` gross code; only the shipped groups have
#: group dumps, so the tests build over the gross group.
SMALL = (12, 6, [(3, 0), (0, 1), (0, 2)], [(0, 3), (1, 0), (2, 0)])


@pytest.fixture(scope="module")
def script(load_script: Callable[[str], ModuleType]) -> ModuleType:
    """
    The script module, loaded by file path.
    """
    return load_script("build_gross_codes")


@pytest.fixture(scope="module")
def small(script: ModuleType) -> LiftedProductCode:
    """
    The code of `SMALL` with the default block-wise schedule.
    """
    return script.bivariate_bicycle_code(*SMALL, name="bb_144_12_12")


def _shift(n: int) -> np.ndarray:
    """
    Cyclic shift matrix `S` with `S e_i = e_{i+1}`.
    """
    s = np.zeros((n, n), dtype=np.int64)
    for i in range(n):
        s[(i + 1) % n, i] = 1
    return s


def _polynomial(l: int, m: int, terms: list[tuple[int, int]]) -> np.ndarray:
    """
    Textbook matrix of a polynomial in `x = kron(S_l, I_m)` and `y = kron(I_l, S_m)`,
    reduced mod 2.
    """
    x = np.kron(_shift(l), np.eye(m, dtype=np.int64))
    y = np.kron(np.eye(l, dtype=np.int64), _shift(m))
    total = np.zeros((l * m, l * m), dtype=np.int64)
    for i, j in terms:
        total += np.linalg.matrix_power(x, i) @ np.linalg.matrix_power(y, j)
    return total % 2


def _rebased(lx: np.ndarray, lz: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Logical basis `(M @ lx, inv(M).T @ lz)` for a random invertible `M` other than the
    identity.
    """
    rng = np.random.default_rng(3)
    k = lx.shape[0]
    while True:
        m = rng.random((k, k)) < 0.5
        if gf2.rank(m) == k and not np.array_equal(m, np.eye(k, dtype=bool)):
            break
    return gf2.matmul(m, lx), gf2.matmul(gf2.inverse(m).T, lz)


def _write_upstream_dir(
    script: ModuleType,
    directory: Path,
    code: LiftedProductCode,
    lx: np.ndarray,
    lz: np.ndarray,
) -> Path:
    """
    Write a synthetic upstream directory for `code` with the supplied logical
    operators.
    """
    directory.mkdir(parents=True, exist_ok=True)
    np.savez(
        directory / script.CANONICAL_NPZ,
        Hx=code.hx.astype(np.uint8),
        Hz=code.hz.astype(np.uint8),
        Lx=lx.astype(np.uint8),
        Lz=lz.astype(np.uint8),
    )
    bb = code.metadata["bivariate_bicycle"]
    spec = {
        "code": "small-test [[144,12,12]] (synthetic)",
        "l": bb["l"],
        "m": bb["m"],
        "A": bb["a"],
        "B": bb["b"],
        "conventions": bb["conventions"],
        "basis": {"layout": "synthetic re-based pair"},
        "distance": {"d": 12, "record": script.DISTANCE_JSON},
    }
    (directory / script.CANONICAL_JSON).write_text(json.dumps(spec))
    (directory / script.DISTANCE_JSON).write_text(
        json.dumps({"method": "none", "runs": []})
    )
    return directory


def test_matrices_are_the_textbook_ones(
    script: ModuleType, small: LiftedProductCode
) -> None:
    l, m, a_terms, b_terms = SMALL
    a, b = _polynomial(l, m, a_terms), _polynomial(l, m, b_terms)
    np.testing.assert_array_equal(small.hx, np.hstack([a, b]).astype(bool))
    np.testing.assert_array_equal(small.hz, np.hstack([b.T, a.T]).astype(bool))
    assert (small.n, small.k) == (144, 12)
    assert small.metadata["bivariate_bicycle"]["a"] == [[3, 0], [0, 1], [0, 2]]
    shifted = script.bivariate_bicycle_code(
        l, m, [(i + l, j + m) for i, j in a_terms], b_terms
    )
    np.testing.assert_array_equal(shifted.hx, small.hx)


def test_refuses_degenerate_arguments(script: ModuleType) -> None:
    with pytest.raises(ValueError, match="at least 2"):
        script.bivariate_bicycle_code(1, 6, [(0, 0)], [(0, 0)])
    with pytest.raises(ValueError, match="at least one monomial"):
        script.bivariate_bicycle_code(6, 6, [], [(0, 0)])


def test_schedule_seed_gives_a_labeled_random_coloring(
    script: ModuleType, small: LiftedProductCode
) -> None:
    l, m, a_terms, b_terms = SMALL
    seeded = script.bivariate_bicycle_code(l, m, a_terms, b_terms, schedule_seed=5)
    again = script.bivariate_bicycle_code(l, m, a_terms, b_terms, schedule_seed=5)
    assert seeded.x_schedule == again.x_schedule
    assert seeded.z_schedule == again.z_schedule
    assert seeded.metadata["schedule"]["kind"] == "random_blockwise"
    assert seeded.metadata["schedule"]["seed"] == 5
    assert seeded.metadata["schedule"]["hook_aware"] is False
    assert seeded.metadata["schedule"]["seed_x"] == 5
    assert seeded.metadata["schedule"]["seed_z"] == 6
    algebra = GroupAlgebra.from_expression(
        f"DirectProduct(CyclicGroup({l}), CyclicGroup({m}))"
    )
    monomials = script.monomial_positions(algebra, l, m)
    a_tensor, b_tensor = (
        algebra.parse_base_matrix([[[int(monomials[i, j]) for i, j in terms]]])
        for terms in (a_terms, b_terms)
    )
    explicit = script.bivariate_bicycle_code(
        l,
        m,
        a_terms,
        b_terms,
        x_block_schedule=random_blockwise_schedule(a_tensor, b_tensor, algebra, "X", 5),
        z_block_schedule=random_blockwise_schedule(a_tensor, b_tensor, algebra, "Z", 6),
    )
    assert explicit.x_schedule == seeded.x_schedule
    assert explicit.z_schedule == seeded.z_schedule
    assert small.metadata["schedule"]["kind"] == "default_blockwise"
    np.testing.assert_array_equal(seeded.hx, small.hx)
    with pytest.raises(ValueError, match="schedule_seed"):
        script.bivariate_bicycle_code(
            l, m, a_terms, b_terms, schedule_seed=5, x_block_schedule=((0, 0, 0),)
        )


def test_import_is_bit_identical_with_the_source(
    script: ModuleType, tmp_path: Path, small: LiftedProductCode
) -> None:
    lx, lz = _rebased(small.lx, small.lz)
    assert not np.array_equal(lx, small.lx)
    directory = _write_upstream_dir(script, tmp_path / "canonical", small, lx, lz)
    imported = script.lifted_product_from_gross(
        script.read_gross_upstream(directory),
        name="small_144_12_12",
        provenance={"origin": "test"},
        schedule_seed=11,
    )
    np.testing.assert_array_equal(imported.hx, small.hx)
    np.testing.assert_array_equal(imported.lx, lx)
    np.testing.assert_array_equal(imported.lz, lz)
    assert imported.metadata["code_params"] == {"n": 144, "k": 12, "d": 12}
    assert imported.metadata["lp"]["logical_basis"] == LOGICAL_BASIS_TRANSLATION_ORBIT
    assert imported.metadata["source"]["origin"] == "test"
    assert imported.metadata["source"]["distance_record"] == {
        "method": "none",
        "runs": [],
    }
    expected = script.bivariate_bicycle_code(*SMALL, schedule_seed=11)
    assert imported.x_schedule == expected.x_schedule
    assert imported.z_schedule == expected.z_schedule


def test_refuses_matrices_that_do_not_match_the_json(
    script: ModuleType, tmp_path: Path, small: LiftedProductCode
) -> None:
    directory = _write_upstream_dir(
        script, tmp_path / "canonical", small, small.lx, small.lz
    )
    spec = json.loads((directory / script.CANONICAL_JSON).read_text())
    spec["B"] = [[0, 3], [11, 0], [10, 0]]
    (directory / script.CANONICAL_JSON).write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="not BB"):
        script.lifted_product_from_gross(
            script.read_gross_upstream(directory), name="bad"
        )


def test_refuses_logicals_that_do_not_pair(
    script: ModuleType, tmp_path: Path, small: LiftedProductCode
) -> None:
    lz = small.lz.copy()
    lz[0] = lz[1]
    directory = _write_upstream_dir(
        script, tmp_path / "canonical", small, small.lx, lz
    )
    with pytest.raises(ValueError, match=r"lx @ lz\.T"):
        script.lifted_product_from_gross(
            script.read_gross_upstream(directory), name="bad"
        )


def test_reads_a_directory_without_a_distance_record(
    script: ModuleType, tmp_path: Path, small: LiftedProductCode
) -> None:
    directory = _write_upstream_dir(
        script, tmp_path / "canonical", small, small.lx, small.lz
    )
    (directory / script.DISTANCE_JSON).unlink()
    source = script.read_gross_upstream(directory)
    assert source.distance is None
    assert source.hx.dtype == np.bool_


def test_refuses_a_canonical_json_without_a_distance(
    script: ModuleType, tmp_path: Path, small: LiftedProductCode
) -> None:
    directory = _write_upstream_dir(
        script, tmp_path / "canonical", small, small.lx, small.lz
    )
    spec = json.loads((directory / script.CANONICAL_JSON).read_text())
    del spec["distance"]
    (directory / script.CANONICAL_JSON).write_text(json.dumps(spec))
    with pytest.raises(ValueError, match=r"canonical\.json.*distance"):
        script.lifted_product_from_gross(
            script.read_gross_upstream(directory), name="bad"
        )


def test_main_writes_the_file(
    script: ModuleType, tmp_path: Path, small: LiftedProductCode
) -> None:
    source = _write_upstream_dir(
        script, tmp_path / "canonical", small, small.lx, small.lz
    )
    written = script.main(
        [str(source), "--output", str(tmp_path / "out"), "--origin", "unit test"]
    )
    assert [p.name for p in written] == ["small_test_144_12_12.npz"]
    code = LiftedProductCode.load(written[0])
    assert (code.n, code.k) == (144, 12)
    assert code.metadata["source"]["origin"] == "unit test"
    assert code.metadata["source"]["path"] == source.as_posix()
    assert code.metadata["schedule"]["seed"] == 2308


def test_main_refuses_a_duplicate_name_before_overwriting(
    script: ModuleType, tmp_path: Path, small: LiftedProductCode
) -> None:
    first = _write_upstream_dir(script, tmp_path / "first", small, small.lx, small.lz)
    second = _write_upstream_dir(script, tmp_path / "second", small, small.lx, small.lz)
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="small_test_144_12_12.npz"):
        script.main([str(first), str(second), "--output", str(out)])
    kept = LiftedProductCode.load(out / "small_test_144_12_12.npz")
    assert kept.metadata["source"]["path"] == first.as_posix()


#: Arrays of a code file that a rebuild must reproduce bit-identically.
REBUILT_KEYS = (
    "hx",
    "hz",
    "lx",
    "lz",
    "x_schedule_edges",
    "z_schedule_edges",
    "interleaved",
    "lp_group_expression",
    "lp_multiplication_table",
    "lp_h_a",
    "lp_h_b",
    "lp_has_relabelling",
    "lp_qubit_relabelling",
)


@pytest.mark.parametrize("stem", ["gross_144_12_12", "two_gross_288_12_18"])
def test_a_rebuild_reproduces_the_shipped_file(
    script: ModuleType, tmp_path: Path, stem: str
) -> None:
    path = CODES / f"{stem}.npz"
    shipped = CSSCode.load(path)
    schedule = shipped.metadata["schedule"]
    bb = shipped.metadata["bivariate_bicycle"]
    seeded = schedule["kind"] == "random_blockwise"
    if seeded:
        assert schedule["seed_z"] == schedule["seed_x"] + 1 == schedule["seed"] + 1
    rebuilt = script.bivariate_bicycle_code(
        bb["l"],
        bb["m"],
        [tuple(t) for t in bb["a"]],
        [tuple(t) for t in bb["b"]],
        name=stem,
        lx=shipped.lx,
        lz=shipped.lz,
        logical_basis=LOGICAL_BASIS_TRANSLATION_ORBIT,
        schedule_seed=schedule["seed_x"] if seeded else None,
    )
    if not seeded:
        # No builder reproduces the gross schedule; `--schedule` keeps it.
        x_schedule, z_schedule, _ = script._load_schedule(path)
        rebuilt = dataclasses.replace(rebuilt, x_schedule=x_schedule, z_schedule=z_schedule)
        rebuilt.validate()
    with (
        np.load(path, allow_pickle=False) as expected,
        np.load(rebuilt.save(tmp_path / stem), allow_pickle=False) as actual,
    ):
        for key in REBUILT_KEYS:
            assert actual[key].dtype == expected[key].dtype, key
            assert actual[key].tobytes() == expected[key].tobytes(), key
    assert rebuilt.metadata["lp"] == shipped.metadata["lp"]
    assert rebuilt.metadata["bivariate_bicycle"] == bb


def test_load_schedule_returns_the_shipped_gross_schedules(script: ModuleType) -> None:
    path = Path("data/codes") / "gross_144_12_12.npz"
    shipped = CSSCode.load(path)
    x_schedule, z_schedule, meta = script._load_schedule(path)
    assert x_schedule == shipped.x_schedule
    assert z_schedule == shipped.z_schedule
    assert meta["kind"] == "bundle_blockwise"
    assert meta["hook_aware"] is None
    assert meta["layers_per_half_round"] == [6, 6]


def test_load_schedule_raises_without_a_schedule(script: ModuleType, tmp_path: Path) -> None:
    path = tmp_path / "bare.npz"
    np.savez(path, hx=np.zeros((1, 2), dtype=np.uint8))
    with pytest.raises(ValueError, match="has no schedule"):
        script._load_schedule(path)
