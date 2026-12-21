"""
Memory-experiment circuits built from a `CSSCode` and `MemoryCircuitParams`, their
`FullShotContext` tables, their `WindowContext` cut into units for windows, and
neutral-atom noise injection.
"""

from qec_atom.experiment.circuit_params import CircuitType, MemoryCircuitParams
from qec_atom.experiment.full_shot_context import (
    NO_CHECK,
    NO_CODE,
    AncillaInfo,
    DetectorInfo,
    FullShotContext,
    QubitRole,
    ReadoutInfo,
)
from qec_atom.experiment.memory_circuit import (
    build_full_shot_context,
    build_memory_circuit,
    memory_unit_spec,
)
from qec_atom.experiment.noise_model import AtomicNoiseParams, inject_noise_atomic
from qec_atom.experiment.window_context import (
    BlockContext,
    WindowContext,
    build_window_context,
)

__all__ = [
    "NO_CHECK",
    "NO_CODE",
    "AncillaInfo",
    "AtomicNoiseParams",
    "BlockContext",
    "CircuitType",
    "DetectorInfo",
    "FullShotContext",
    "MemoryCircuitParams",
    "QubitRole",
    "ReadoutInfo",
    "WindowContext",
    "build_full_shot_context",
    "build_memory_circuit",
    "build_window_context",
    "inject_noise_atomic",
    "memory_unit_spec",
]
