"""Protocol-deviation registry.

Any departure from a frozen preregistration is recorded here, before or as it
happens, in an append-only log. The registry exists because the alternative —
remembering deviations at write-up time — is how deviations stop being reported.

A deviation is not a failure state. It is a fact about the study that the reader
needs in order to weigh the result. Two are fatal by policy and force the study's
classification regardless of the numbers: running with unreviewed principle
records, and analysing confirmatory results before the run matrix is complete.
"""
from __future__ import annotations

__all__ = ["FATAL_KINDS", "Deviation", "DeviationRegistry", "Severity"]

import json
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any


class Severity(str, Enum):
    #: Recorded for completeness; does not change how the result is read.
    MINOR = "minor"
    #: Changes how a specific comparison should be read.
    MATERIAL = "material"
    #: Invalidates confirmatory status for the whole study.
    FATAL = "fatal"


#: Deviation kinds that are fatal whatever severity the author assigns. The
#: registry upgrades them, so a fatal deviation cannot be filed as minor.
FATAL_KINDS = frozenset({
    "unreviewed_principle_crossed_blind",
    "analysis_before_matrix_complete",
    "primary_metric_changed_after_results",
    "comparator_removed_after_results",
    "failed_run_replaced",
    "seal_broken",
})


@dataclass
class Deviation:
    study_id: str
    kind: str
    severity: Severity
    description: str
    detected_at: str
    detected_by: str
    affected_stage: str = ""
    affected_specs: list[str] = field(default_factory=list)
    remediation: str = ""
    #: Set when the deviation was anticipated and declared in the
    #: preregistration itself, which is materially different from discovering it.
    predeclared: bool = False

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["severity"] = self.severity.value
        return d


class DeviationRegistry:
    """Append-only deviation log for one study."""

    def __init__(self, path: Path | str, study_id: str):
        self.path = Path(path)
        self.study_id = study_id
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def record(self, kind: str, description: str, *,
               severity: Severity = Severity.MATERIAL,
               detected_by: str = "automated",
               affected_stage: str = "",
               affected_specs: Sequence[str] | None = None,
               remediation: str = "",
               predeclared: bool = False) -> Deviation:
        if kind in FATAL_KINDS:
            severity = Severity.FATAL      # cannot be downgraded by the author
        dev = Deviation(
            study_id=self.study_id, kind=kind, severity=severity,
            description=description,
            detected_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            detected_by=detected_by, affected_stage=affected_stage,
            affected_specs=list(affected_specs or []),
            remediation=remediation, predeclared=predeclared)
        with open(self.path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(dev.to_dict(), ensure_ascii=False) + "\n")
            fh.flush()
        return dev

    def all(self) -> list[Deviation]:
        out: list[Deviation] = []
        if not self.path.exists():
            return out
        with open(self.path, encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                d = json.loads(line)
                d["severity"] = Severity(d["severity"])
                out.append(Deviation(**d))
        return out

    def fatal(self) -> list[Deviation]:
        return [d for d in self.all() if d.severity is Severity.FATAL]

    def summary(self) -> dict[str, Any]:
        devs = self.all()
        return {
            "study_id": self.study_id,
            "n_deviations": len(devs),
            "by_severity": {s.value: sum(1 for d in devs if d.severity is s)
                            for s in Severity},
            "fatal_kinds": sorted({d.kind for d in devs
                                   if d.severity is Severity.FATAL}),
            "confirmatory_status_valid": not any(
                d.severity is Severity.FATAL for d in devs),
            "deviations": [d.to_dict() for d in devs],
        }
