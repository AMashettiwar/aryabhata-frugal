"""Immutable, hash-verified run records.

A run record is written once and never edited. Each carries a
``record_sha256`` over its own canonical JSON, so any later modification is
detectable, and the analysis refuses to consume records whose hash does not
verify.

Three failure modes this closes, all of which the first study was exposed to:

* **Silent replacement of a failed run.** Appending a second record for a
  ``job_key`` that already exists is rejected unless it is byte-identical.
  A failed run stays in the record; it cannot be quietly re-run into a better
  number.
* **Post-hoc editing.** A record edited after the fact fails hash verification
  and is excluded from analysis *and reported* — not dropped silently, because a
  silently dropped record is indistinguishable from one that never ran.
* **Partial writes.** A record is written as one line with an explicit
  completion status. A crash mid-write leaves an unparseable trailing line,
  which is counted as ``corrupt`` rather than being mistaken for absence.
"""
from __future__ import annotations

__all__ = [
    "CompletionStatus",
    "RecordIntegrityError",
    "RecordStore",
    "verify_records",
]

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from foundry.provenance.hashing import hash_json


class RecordIntegrityError(RuntimeError):
    """Raised when an append would mutate or duplicate an existing record."""


class CompletionStatus(str, Enum):
    """Terminal state of a run. Only COMPLETED enters confirmatory statistics."""

    COMPLETED = "completed"
    #: Trained to the end but failed a preregistered validity criterion
    #: (non-finite loss, or below the training-accuracy floor).
    DIVERGED = "diverged"
    #: Raised an exception. Kept in the record with its traceback.
    FAILED = "failed"
    #: Killed before finishing — a stopped worker, a timeout, an OOM.
    INTERRUPTED = "interrupted"


@dataclass(frozen=True)
class IntegrityReport:
    valid: list[dict[str, Any]]
    hash_mismatch: list[dict[str, Any]]
    corrupt_lines: list[tuple[str, int]]
    duplicates: list[str]
    #: Records with no ``record_sha256`` at all — written before hash sealing
    #: existed. Distinct from a mismatch: nothing was tampered with, there was
    #: simply nothing to verify. Conflating the two would report a legacy corpus
    #: as evidence of tampering.
    unsealed: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_valid": len(self.valid),
            "n_hash_mismatch": len(self.hash_mismatch),
            "n_unsealed": len(self.unsealed),
            "n_corrupt_lines": len(self.corrupt_lines),
            "n_duplicate_job_keys": len(self.duplicates),
            "hash_mismatch_job_keys": [r.get("job_key") for r in self.hash_mismatch],
            "corrupt_lines": [{"file": f, "line": n} for f, n in self.corrupt_lines],
            "duplicate_job_keys": self.duplicates,
            "clean": not (self.hash_mismatch or self.corrupt_lines or self.duplicates),
            "fully_sealed": not self.unsealed,
        }


class RecordStore:
    """Append-only JSONL store for one shard's run records."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seen: dict[str, str] = {}
        if self.path.exists():
            for rec in self._read_lines()[0]:
                key = rec.get("job_key", "")
                if key:
                    self._seen[key] = rec.get("record_sha256", "")

    # ------------------------------------------------------------------
    def _read_lines(self) -> tuple[list[dict[str, Any]], list[int]]:
        records: list[dict[str, Any]] = []
        corrupt: list[int] = []
        if not self.path.exists():
            return records, corrupt
        with open(self.path, encoding="utf-8") as fh:
            for n, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    corrupt.append(n)
        return records, corrupt

    def completed_job_keys(self) -> set[str]:
        """Job keys already recorded — used to resume without re-running."""
        return set(self._seen)

    # ------------------------------------------------------------------
    def append(self, record: dict[str, Any]) -> str:
        """Seal and append one record. Returns its hash.

        Re-appending an identical record is a no-op, which makes a retried
        worker idempotent. Appending a *different* record under an existing
        job key raises, because that is the silent-replacement failure mode.
        """
        key = record.get("job_key")
        if not key:
            raise RecordIntegrityError("record has no job_key")
        # Seal metadata is added *before* hashing, so the digest covers the
        # declaration of how it was computed. Only record_sha256 itself is
        # excluded — hashing it would make the hash self-referential.
        sealed = {**record,
                  "hash_algorithm": "sha256",
                  "hash_covers": "all fields except record_sha256"}
        digest = hash_json(sealed)
        record = {**sealed, "record_sha256": digest}

        if key in self._seen:
            if self._seen[key] == digest:
                return digest          # idempotent retry
            raise RecordIntegrityError(
                f"job_key {key!r} already recorded with a different hash "
                f"({self._seen[key][:12]} != {digest[:12]}); completed runs are "
                f"immutable and must not be replaced")

        line = json.dumps(record, ensure_ascii=False) + "\n"
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line)
            fh.flush()
            os.fsync(fh.fileno())      # survive a killed worker
        self._seen[key] = digest
        return digest


def verify_records(paths: Iterable[Path | str] | Path | str) -> IntegrityReport:
    """Recompute every record's hash and classify what does not verify.

    Accepts one path or many. A bare ``Path`` is iterable-ish enough to reach
    the loop and then fail deep inside with an unhelpful ``TypeError``, so the
    single-path case is normalised here instead.
    """
    if isinstance(paths, (str, Path)):
        paths = [paths]
    valid: list[dict[str, Any]] = []
    mismatch: list[dict[str, Any]] = []
    unsealed: list[dict[str, Any]] = []
    corrupt: list[tuple[str, int]] = []
    seen: dict[str, str] = {}
    duplicates: list[str] = []

    for path in paths:
        p = Path(path)
        if not p.exists():
            continue
        with open(p, encoding="utf-8") as fh:
            for n, line in enumerate(fh, start=1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    corrupt.append((str(p), n))
                    continue
                stored = rec.get("record_sha256")
                if stored is None:
                    unsealed.append(rec)   # legacy: nothing to verify against
                    continue
                if hash_json(rec) != stored:
                    mismatch.append(rec)   # sealed, and the seal does not hold
                    continue
                key = rec.get("job_key", "")
                if key in seen and seen[key] != stored:
                    duplicates.append(key)
                    continue
                seen[key] = stored
                valid.append(rec)

    return IntegrityReport(valid=valid, hash_mismatch=mismatch,
                           corrupt_lines=corrupt, duplicates=sorted(set(duplicates)),
                           unsealed=unsealed)
