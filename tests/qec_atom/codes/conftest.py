"""
Fixtures shared by the `qec_atom.codes` tests.
"""

from __future__ import annotations

import numpy as np
import pytest

from qec_atom.codes.group_algebra import GroupAlgebra

#: Multiplication table of the symmetric group S3 in GAP's `AsSSortedList` ordering of
#: `SmallGroup(6, 1)`, so the element positions the tests hard-code keep their meaning.
S3_TABLE = np.array(
    [
        [0, 1, 2, 3, 4, 5],
        [1, 0, 3, 2, 5, 4],
        [2, 5, 4, 1, 0, 3],
        [3, 4, 5, 0, 1, 2],
        [4, 3, 0, 5, 2, 1],
        [5, 2, 1, 4, 3, 0],
    ],
    dtype=np.uint32,
)


@pytest.fixture(scope="module")
def s3() -> GroupAlgebra:
    """
    The symmetric group S3, a non-abelian table that pins the left and right
    conventions of the group algebra.
    """
    return GroupAlgebra(S3_TABLE, "SmallGroup(6, 1)", structure_description="S3")
