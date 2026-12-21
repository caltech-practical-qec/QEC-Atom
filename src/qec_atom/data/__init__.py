"""
Shot containers and the LMDB dataset format: the containers that move shots from a
sampler to a decoder, their sliding-window subclasses, and the writer and loader of
precomputed LMDB datasets, sampled as full shots or as a stream.
"""

from .data_classes import InputData, QECData, RecordConvention, SimData, TargetData
from .lmdb_dataset import DEFAULT_MAX_OPEN_SHARDS, LmdbDataset
from .lmdb_stream import StreamLmdbDataset
from .lmdb_writer import LMDB_FORMAT_VERSION, save_precomputed_dataset
from .window_data import (
    StreamedWindow,
    WindowInputData,
    WindowKind,
    WindowSimData,
    WindowTargetData,
)

__all__ = [
    "QECData",
    "RecordConvention",
    "SimData",
    "InputData",
    "TargetData",
    "WindowKind",
    "WindowInputData",
    "WindowTargetData",
    "WindowSimData",
    "StreamedWindow",
    "DEFAULT_MAX_OPEN_SHARDS",
    "LMDB_FORMAT_VERSION",
    "LmdbDataset",
    "StreamLmdbDataset",
    "save_precomputed_dataset",
]
