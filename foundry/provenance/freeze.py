"""Study freeze: hash every input, then detect any change afterwards.

The first study sealed only the preregistration and the principle registry. That
left the benchmark generator, the architecture specifications, the analysis code
and the environment free to change after sealing without anything noticing. This
module hashes all of them.

A :class:`StudyFreeze` is created once, before confirmatory runs. Afterwards
:meth:`StudyFreeze.check` recomputes every hash and reports what moved. Any
change to a frozen input is a fatal protocol deviation, and
:func:`enforce_freeze` files it in the deviation registry rather than raising —
a study whose freeze broke needs to *report* that, not crash.

What is deliberately not hashed: ``results/``, which is written during the study,
and the deviation log, which is appended to as the study proceeds.
"""
from __future__ import annotations

__all__ = ["FROZEN_INPUTS", "StudyFreeze", "create_freeze", "enforce_freeze"]

import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from foundry.provenance.deviations import DeviationRegistry, Severity
from foundry.provenance.hashing import hash_directory, hash_file, hash_json, hash_text

#: name -> how to hash it. Every confirmatory input the study depends on.
FROZEN_INPUTS: dict[str, Callable[[], str]] = {}


def _register(name: str) -> Callable[[Callable[[], str]], Callable[[], str]]:
    def deco(fn: Callable[[], str]) -> Callable[[], str]:
        FROZEN_INPUTS[name] = fn
        return fn
    return deco


@_register("git_commit")
def _git_commit() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


@_register("git_tree_clean")
def _git_clean() -> str:
    dirty = subprocess.run(["git", "status", "--porcelain"],
                           capture_output=True, text=True).stdout.strip()
    return hash_text(dirty)


@_register("principle_registry")
def _principles() -> str:
    from foundry.principles.registry import PrincipleRegistry
    return PrincipleRegistry.load().registry_hash()


@_register("architecture_specs")
def _specs() -> str:
    import foundry.models  # noqa: F401  (registers kinds)
    from foundry.archspec.library import build_study_specs, principle_sweep_specs
    from foundry.benchmarks.nested_reduction import NestedReduction
    from foundry.experiments.study import StudyConfig
    cfg = StudyConfig()
    specs, _ = build_study_specs(NestedReduction(max_seq_len=cfg.max_seq_len).meta)
    specs.update(principle_sweep_specs(list(cfg.sweep_steps)))
    return hash_json({k: v.to_dict() for k, v in sorted(specs.items())})


@_register("benchmark_generators")
def _benchmarks() -> str:
    return hash_directory("foundry/benchmarks", patterns=("*.py",))


@_register("dataset_splits")
def _splits() -> str:
    from foundry.experiments.study import StudyConfig, build_task
    cfg = StudyConfig()
    out: dict[str, str] = {}
    for task in ("nested_reduction", "path_planning"):
        _, splits = build_task(task, cfg)
        for name, sp in splits.items():
            out[f"{task}|{name}"] = sp.content_hash()
    return hash_json(out)


@_register("study_config")
def _config() -> str:
    from foundry.experiments.study import StudyConfig
    return hash_json(StudyConfig().to_dict())


@_register("analysis_implementation")
def _analysis() -> str:
    return hash_json({
        "analyse": hash_file("foundry/experiments/analyse.py"),
        "stats": hash_file("foundry/stats/analysis.py"),
        "report": hash_file("foundry/experiments/report.py"),
    })


@_register("model_implementation")
def _models() -> str:
    return hash_directory("foundry/models", patterns=("*.py",))


@_register("runner_implementation")
def _runner() -> str:
    return hash_file("foundry/experiments/runner.py")


@_register("environment_lockfile")
def _lockfile() -> str:
    frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"],
                            capture_output=True, text=True).stdout
    return hash_text(frozen)


def _preregistration_hasher(path: Path) -> Callable[[], str]:
    def fn() -> str:
        return hash_file(path) if path.exists() else "MISSING"
    return fn


@dataclass
class StudyFreeze:
    """Hashes of every confirmatory input, taken at freeze time."""

    study_id: str
    created_at: str
    preregistration_path: str
    hashes: dict[str, str]
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> StudyFreeze:
        return cls(**d)

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n")
        return p

    @classmethod
    def load(cls, path: Path | str) -> StudyFreeze:
        return cls.from_dict(json.loads(Path(path).read_text()))

    # ------------------------------------------------------------------
    def check(self) -> dict[str, Any]:
        """Recompute every frozen hash and report differences."""
        current = _compute_all(Path(self.preregistration_path))
        changed = {name: {"frozen": self.hashes.get(name), "current": current.get(name)}
                   for name in sorted(set(self.hashes) | set(current))
                   if self.hashes.get(name) != current.get(name)}
        return {
            "study_id": self.study_id,
            "frozen_at": self.created_at,
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "intact": not changed,
            "changed_inputs": changed,
            "n_inputs": len(current),
        }


def _compute_all(prereg: Path) -> dict[str, str]:
    hashers = dict(FROZEN_INPUTS)
    hashers["preregistration"] = _preregistration_hasher(prereg)
    out: dict[str, str] = {}
    for name, fn in sorted(hashers.items()):
        try:
            out[name] = fn()
        except Exception as exc:  # a hasher that fails must not hide the others
            out[name] = f"ERROR: {type(exc).__name__}: {exc}"
    return out


def create_freeze(study_id: str, preregistration_path: Path | str,
                  note: str = "") -> StudyFreeze:
    prereg = Path(preregistration_path)
    return StudyFreeze(
        study_id=study_id,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        preregistration_path=str(prereg),
        hashes=_compute_all(prereg),
        note=note,
    )


def enforce_freeze(freeze: StudyFreeze,
                   registry: DeviationRegistry) -> dict[str, Any]:
    """Check the freeze and file a fatal deviation for anything that moved."""
    report = freeze.check()
    if not report["intact"]:
        for name, diff in report["changed_inputs"].items():
            registry.record(
                kind="frozen_input_changed",
                severity=Severity.FATAL,
                description=(
                    f"Frozen input {name!r} changed after the study was sealed: "
                    f"{str(diff['frozen'])[:16]} -> {str(diff['current'])[:16]}. "
                    f"Confirmatory status is void."),
                detected_by="foundry.provenance.freeze.enforce_freeze",
                remediation=("Re-freeze and re-run, or report the study as "
                             "exploratory."))
    return report
