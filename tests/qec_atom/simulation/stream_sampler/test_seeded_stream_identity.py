"""
Pin a seeded `StreamTableauSampler` stream bit for bit: the sha256 of every window's
`det_values`, `det_dirty` and `meas_lost`, and of the EPILOGUE target. Stim's seeded
outcomes differ between stim versions, so the digests are compared only under
`GOLDEN_STIM_VERSION`.
"""

from __future__ import annotations

import hashlib

import numpy as np
import numpy.typing as npt
import pytest
import stim

from qec_atom.simulation.stream_sampler import StreamTableauSampler

from ...lossy_fixtures import lossy_window

TEMPLATE_ROUNDS = 12
TELE_PERIOD = 2
STREAM_ROUNDS = 12
COMMIT_UNITS = 2
BUFFER_UNITS = 1
SHOTS = 16
SEED = 2026
#: The stim version the digests were taken on.
GOLDEN_STIM_VERSION = "1.16.0"

#: Per window, in stream order: sha256 of each input field, and of the target on the
#: EPILOGUE window (None on the earlier ones).
GOLDEN_WINDOWS: tuple[dict[str, str | None], ...] = (
    {
        "kind": "PROLOGUE",
        "det_values": "3e7cde8724264c9e0ec503928b0feb933093a2444b94ac5cf6be31b8ab05da20",
        "det_dirty": "fdc47f2ea0f3cac5e72bf7007a00420ba9b6b77f3ad74a864c8d38db4c27fba5",
        "meas_lost": "f1068b64dfba38573c37fc314ac0da3d59cf1591e9c68a4d9ccd7f2b471091c5",
        "target": None,
    },
    {
        "kind": "BODY",
        "det_values": "e8d199d3dda477a5081a3db7c51c8657405d503f08d9d1e36b0e7e59d57c0821",
        "det_dirty": "611df6807e2e2f68f6fa7d2df284679fe445ccb29e9a77310be9349b33bf3cfd",
        "meas_lost": "c9eb3866b0b583874915edf489af01efdabf40bb91ecde3ebf8cd9ca8e82d0c3",
        "target": None,
    },
    {
        "kind": "EPILOGUE",
        "det_values": "4709eab9a39e56ef80a82b364d2be9d0fc0dbbcf8c885abf9199228aa6b7a95c",
        "det_dirty": "7000736454ec43f3c8b5f50a35b48b13b27abdce5bf621943080d50fa34be674",
        "meas_lost": "aac79ecda89982454b16d3f2badd26f7f67661746b1a7881fb82e60a889c16cb",
        "target": "e10bad5dec72532625d83680b95f5696439551aff5625d52dfb5248488d85b6b",
    },
)


def digest(array: npt.NDArray[np.bool_]) -> str:
    """
    Return the sha256 of an array's dtype, shape and bytes.
    """
    hasher = hashlib.sha256()
    hasher.update(str(array.dtype).encode())
    hasher.update(str(array.shape).encode())
    hasher.update(np.ascontiguousarray(array).tobytes())
    return hasher.hexdigest()


def seeded_sampler() -> StreamTableauSampler:
    """
    The lossy Steane one-bit teleportation memory streamed in three windows at `SEED`.
    """
    return StreamTableauSampler(
        lossy_window(TEMPLATE_ROUNDS, TELE_PERIOD, "onebit").with_rounds(STREAM_ROUNDS),
        commit_units=COMMIT_UNITS,
        buffer_units=BUFFER_UNITS,
        num_shots=SHOTS,
        seed=SEED,
    )


def stream_digests() -> list[dict[str, str | None]]:
    """
    Stream `seeded_sampler` once and hash every window.
    """
    return [
        {
            "kind": item.inputs.kind.name,
            "det_values": digest(item.inputs.det_values),
            "det_dirty": digest(item.inputs.det_dirty),
            "meas_lost": digest(item.inputs.meas_lost),
            "target": None if item.target is None else digest(item.target.obs),
        }
        for item in seeded_sampler()
    ]


@pytest.mark.skipif(
    stim.__version__ != GOLDEN_STIM_VERSION,
    reason=f"the digests were taken on stim {GOLDEN_STIM_VERSION}, whose seeded "
    f"outcomes other stim versions do not reproduce; stim {stim.__version__} is "
    "installed",
)
def test_a_seeded_stream_reproduces_the_pinned_windows() -> None:
    assert stream_digests() == list(GOLDEN_WINDOWS)


def test_the_pinned_stream_loses_atoms_in_every_window() -> None:
    items = list(seeded_sampler())
    assert len(items) == 3
    for item in items:
        assert item.inputs.meas_lost.any()
        assert item.inputs.det_dirty.any()
