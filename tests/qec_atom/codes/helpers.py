"""
Helpers shared by the `qec_atom.codes` tests.
"""

from __future__ import annotations

import numpy as np


def random_base(rng: np.random.Generator, m: int, n: int, order: int, weight: int) -> np.ndarray:
    """
    Random bool `[m, n, order]` base tensor with `weight` distinct terms per entry.
    """
    base = np.zeros((m, n, order), dtype=bool)
    for i in range(m):
        for j in range(n):
            base[i, j, rng.choice(order, size=weight, replace=False)] = True
    return base
