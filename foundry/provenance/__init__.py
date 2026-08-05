"""Provenance layer: hashing, environment capture, immutable records,
protocol-deviation registry, and study freezing.

This package exists because study FAF-2026-01 could not answer basic audit
questions about itself — what hardware a run used, how much memory it took,
whether a record had been edited, whether the benchmark generator changed after
sealing. Every module here closes one of those gaps.
"""

from foundry.provenance.deviations import (
    Deviation,
    DeviationRegistry,
    Severity,
)
from foundry.provenance.environment import (
    FLOP_METHODOLOGY,
    EnvironmentInfo,
    MemoryTracker,
    MemoryUsage,
    capture_environment,
)
from foundry.provenance.freeze import (
    StudyFreeze,
    create_freeze,
    enforce_freeze,
)
from foundry.provenance.hashing import (
    hash_directory,
    hash_file,
    hash_json,
    hash_tensor,
    hash_text,
)
from foundry.provenance.records import (
    CompletionStatus,
    RecordIntegrityError,
    RecordStore,
    verify_records,
)

__all__ = [
    "FLOP_METHODOLOGY",
    "CompletionStatus",
    "Deviation",
    "DeviationRegistry",
    "EnvironmentInfo",
    "MemoryTracker",
    "MemoryUsage",
    "RecordIntegrityError",
    "RecordStore",
    "Severity",
    "StudyFreeze",
    "capture_environment",
    "create_freeze",
    "enforce_freeze",
    "hash_directory",
    "hash_file",
    "hash_json",
    "hash_tensor",
    "hash_text",
    "verify_records",
]
