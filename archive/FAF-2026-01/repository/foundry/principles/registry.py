"""Principle registry, bias-blind boundary and provenance seal.

The registry is the object that enforces the two-team separation described in
the bias-reduction protocol:

* The **Textual Formalization Team** writes :class:`FormalPrinciple` records
  into ``foundry/principles/library/`` with full provenance.
* The **Architecture Team** is handed :meth:`PrincipleRegistry.blind_view` —
  codenamed, source-independent schemas. It never sees which tradition, work or
  passage produced a schema.
* Provenance is unsealed by :meth:`PrincipleRegistry.reveal` only after a
  preregistration document has been committed and hashed into the seal.

The seal is an integrity device, not a security device. It cannot stop a
determined operator from reading the library directory; what it *can* do is
make post-hoc edits to the preregistration detectable, which is the failure
mode that actually threatens this kind of study.
"""
from __future__ import annotations

__all__ = ["PrincipleRegistry", "RegistrySeal", "SealError"]

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

from foundry.principles.schema import (
    FormalPrinciple,
    PrincipleValidationError,
    ReviewStatus,
    TaskFamily,
    find_leak_tokens,
)


def _blind_leak_check(view: Dict[str, Any]) -> List[str]:
    """Scan a rendered blind view for provenance-bearing vocabulary."""
    return find_leak_tokens(json.dumps(view, ensure_ascii=False))

LIBRARY_DIR = Path(__file__).resolve().parent / "library"
SEAL_PATH = Path(__file__).resolve().parent / "seal.json"


class SealError(RuntimeError):
    """Raised when provenance is requested before the seal permits it."""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def codename_for(principle: FormalPrinciple) -> str:
    """Derive a stable, non-informative codename from record content.

    Deterministic so that a reproducibility package regenerates identical
    schema ids, and content-derived so that editing a principle after sealing
    changes its codename and breaks the seal loudly.
    """
    return "SCHEMA-" + principle.content_hash()[:6].upper()


@dataclass(frozen=True)
class RegistrySeal:
    """Immutable record fixing codenames and the preregistration at a moment."""

    created_at: str
    registry_hash: str
    preregistration_path: str
    preregistration_hash: str
    codenames: Dict[str, str]  # codename -> principle content hash
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "created_at": self.created_at,
            "registry_hash": self.registry_hash,
            "preregistration_path": self.preregistration_path,
            "preregistration_hash": self.preregistration_hash,
            "codenames": self.codenames,
            "note": self.note,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "RegistrySeal":
        return cls(**d)


class PrincipleRegistry:
    """A validated collection of formal principles."""

    def __init__(self, principles: Optional[List[FormalPrinciple]] = None,
                 library_dir: Optional[Path] = None,
                 seal_path: Optional[Path] = None):
        self._by_id: Dict[str, FormalPrinciple] = {}
        self.library_dir = Path(library_dir) if library_dir else LIBRARY_DIR
        self.seal_path = Path(seal_path) if seal_path else SEAL_PATH
        for p in principles or []:
            self.add(p)

    # ------------------------------------------------------------------
    # construction
    # ------------------------------------------------------------------
    def add(self, principle: FormalPrinciple) -> None:
        principle.validate()
        if principle.principle_id in self._by_id:
            raise PrincipleValidationError(
                f"duplicate principle_id {principle.principle_id}")
        self._by_id[principle.principle_id] = principle

    @classmethod
    def load(cls, library_dir: Optional[Path] = None,
             seal_path: Optional[Path] = None) -> "PrincipleRegistry":
        """Load and validate every ``FP-*.json`` in the library directory."""
        reg = cls(library_dir=library_dir, seal_path=seal_path)
        for path in sorted(reg.library_dir.glob("FP-*.json")):
            with open(path, encoding="utf-8") as fh:
                reg.add(FormalPrinciple.from_dict(json.load(fh)))
        return reg

    def save(self, library_dir: Optional[Path] = None) -> List[Path]:
        out_dir = Path(library_dir) if library_dir else self.library_dir
        out_dir.mkdir(parents=True, exist_ok=True)
        written = []
        for pid, p in sorted(self._by_id.items()):
            path = out_dir / f"{pid}.json"
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(p.to_dict(), fh, indent=2, ensure_ascii=False)
                fh.write("\n")
            written.append(path)
        return written

    # ------------------------------------------------------------------
    # access
    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self._by_id)

    def __iter__(self) -> Iterator[FormalPrinciple]:
        return iter(self._by_id[k] for k in sorted(self._by_id))

    def __contains__(self, pid: object) -> bool:
        return pid in self._by_id

    def get(self, principle_id: str) -> FormalPrinciple:
        if principle_id not in self._by_id:
            raise KeyError(f"unknown principle {principle_id!r}")
        return self._by_id[principle_id]

    def ids(self) -> List[str]:
        return sorted(self._by_id)

    def approved(self) -> List[FormalPrinciple]:
        """Only APPROVED principles may back a preregistered architecture."""
        return [p for p in self if p.review_status is ReviewStatus.APPROVED]

    def for_task_family(self, family: TaskFamily) -> List[FormalPrinciple]:
        return [p for p in self if family in p.applicable_task_families]

    def registry_hash(self) -> str:
        blob = json.dumps(
            {pid: p.content_hash() for pid, p in sorted(self._by_id.items())},
            sort_keys=True,
        )
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    # ------------------------------------------------------------------
    # bias-blind boundary
    # ------------------------------------------------------------------
    def codename_map(self) -> Dict[str, str]:
        """principle_id -> codename. Held by the Textual Formalization Team."""
        return {pid: codename_for(p) for pid, p in sorted(self._by_id.items())}

    def blind_view(self, only_approved: bool = True) -> List[Dict[str, Any]]:
        """The Architecture Team's view: codenamed, source-independent schemas.

        Sorted by codename rather than by ``principle_id`` so that registry
        insertion order — which correlates with the order the corpus was worked
        through — does not itself become a provenance side channel.
        """
        pool = self.approved() if only_approved else list(self)
        views = [p.anonymised(codename_for(p)) for p in pool]
        for v in views:
            leaks = _blind_leak_check(v)
            if leaks:  # pragma: no cover - schema.validate() should prevent this
                raise PrincipleValidationError(
                    f"{v['schema_id']}: blind view leaks provenance via {leaks}")
        return sorted(views, key=lambda v: v["schema_id"])

    # ------------------------------------------------------------------
    # sealing / revealing
    # ------------------------------------------------------------------
    def seal(self, preregistration_path: os.PathLike | str,
             note: str = "") -> RegistrySeal:
        """Freeze codenames against a committed preregistration document."""
        prereg = Path(preregistration_path)
        if not prereg.is_file():
            raise SealError(
                f"cannot seal: preregistration {prereg} does not exist. "
                f"Write and commit the preregistration before sealing.")
        seal = RegistrySeal(
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            registry_hash=self.registry_hash(),
            preregistration_path=str(prereg),
            preregistration_hash=_sha256_file(prereg),
            codenames={codename_for(p): p.content_hash() for p in self},
            note=note,
        )
        self.seal_path.parent.mkdir(parents=True, exist_ok=True)
        with open(self.seal_path, "w", encoding="utf-8") as fh:
            json.dump(seal.to_dict(), fh, indent=2)
            fh.write("\n")
        return seal

    def load_seal(self) -> Optional[RegistrySeal]:
        if not self.seal_path.is_file():
            return None
        with open(self.seal_path, encoding="utf-8") as fh:
            return RegistrySeal.from_dict(json.load(fh))

    def check_seal(self) -> Dict[str, Any]:
        """Verify the seal against the current registry and preregistration.

        Returns a report rather than raising, so that an integrity failure can
        be *published* in the reproducibility package instead of crashing the
        analysis and quietly disappearing.
        """
        seal = self.load_seal()
        if seal is None:
            return {"sealed": False, "valid": False,
                    "problems": ["no seal has been created"]}
        problems: List[str] = []
        prereg = Path(seal.preregistration_path)
        if not prereg.is_file():
            problems.append(f"preregistration {prereg} is missing")
        elif _sha256_file(prereg) != seal.preregistration_hash:
            problems.append(
                "preregistration file has changed since sealing — any result "
                "reported against it must be labelled exploratory")
        if self.registry_hash() != seal.registry_hash:
            current = set(self.codename_map().values())
            sealed = set(seal.codenames)
            problems.append(
                f"registry changed since sealing (added {sorted(current - sealed)}, "
                f"removed {sorted(sealed - current)})")
        return {
            "sealed": True,
            "valid": not problems,
            "created_at": seal.created_at,
            "preregistration_path": seal.preregistration_path,
            "problems": problems,
        }

    def reveal(self, codename: str) -> FormalPrinciple:
        """Unseal provenance for one schema. Refuses before preregistration."""
        report = self.check_seal()
        if not report["sealed"]:
            raise SealError(
                "provenance is sealed: no preregistration has been recorded. "
                "The Architecture Team must preregister hypotheses and primary "
                "experiments before provenance is revealed.")
        if not report["valid"]:
            raise SealError(
                "seal integrity check failed: " + "; ".join(report["problems"]))
        for p in self:
            if codename_for(p) == codename:
                return p
        raise KeyError(f"unknown schema codename {codename!r}")
