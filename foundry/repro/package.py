"""Reproducibility package export.

Collects everything needed to re-derive a study's conclusion from a commit:
source revision, environment lockfile, dataset versions and their overlap
reports, every architecture spec with measured budgets, every run record
including failures, the analysis output, a model card and a limitations
statement.

Two design choices are deliberate:

* **Failures are included.** Divergent and excluded runs are exported with their
  reasons. A package that contains only the runs that worked cannot be used to
  check whether the runs that worked were cherry-picked.
* **The seal check is exported even when it fails.** ``check_seal()`` returns a
  report rather than raising, and that report — including "the preregistration
  changed after sealing" — is written into the package. An integrity failure is
  a finding about the study, not a reason to crash the exporter.
"""
from __future__ import annotations

__all__ = ["PackageManifest", "export_package"]

import hashlib
import json
import platform
import subprocess
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def _run(cmd: Sequence[str]) -> str:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30,
                              check=False).stdout.strip()
    except Exception:  # pragma: no cover - environment dependent
        return ""


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class PackageManifest:
    study_id: str
    created_at: str
    source_commit: str
    source_dirty: bool
    python_version: str
    platform: str
    packages: dict[str, str]
    file_hashes: dict[str, str] = field(default_factory=dict)
    seal_report: dict[str, Any] = field(default_factory=dict)
    run_counts: dict[str, int] = field(default_factory=dict)
    failed_runs: list[dict[str, Any]] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _packages() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in ("torch", "numpy", "scipy"):
        try:
            out[name] = __import__(name).__version__
        except ImportError:  # pragma: no cover
            out[name] = "absent"
    return out


def export_package(out_dir: Path, study_id: str = "FAF-2026-01",
                   results_dir: Path = Path("results"),
                   docs_dir: Path = Path("docs"),
                   limitations: Sequence[str] | None = None) -> PackageManifest:
    """Write a self-contained reproducibility package to ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # --- environment lockfile ------------------------------------------
    freeze = _run([sys.executable, "-m", "pip", "freeze"])
    (out_dir / "requirements.lock.txt").write_text(freeze + "\n")

    # --- specs and study configuration ---------------------------------
    import foundry.models  # noqa: F401  (registers kinds)
    from foundry.archspec.library import build_study_specs, principle_sweep_specs
    from foundry.benchmarks.nested_reduction import NestedReduction
    from foundry.benchmarks.path_planning import GraphPathPlanning
    from foundry.experiments.study import StudyConfig, build_task
    from foundry.principles.registry import PrincipleRegistry

    cfg = StudyConfig()
    nr = NestedReduction(max_seq_len=cfg.max_seq_len)
    specs, match_report = build_study_specs(nr.meta)
    specs.update(principle_sweep_specs(list(cfg.sweep_steps)))
    (out_dir / "specs.json").write_text(json.dumps(
        {k: v.to_dict() for k, v in sorted(specs.items())}, indent=2))
    (out_dir / "budget_match_report.json").write_text(
        json.dumps(match_report, indent=2))
    (out_dir / "study_config.json").write_text(json.dumps(cfg.to_dict(), indent=2))

    # --- dataset versions and the length-confound evidence -------------
    datasets: dict[str, Any] = {}
    for task_name, bench in (("nested_reduction", nr),
                             ("path_planning", GraphPathPlanning())):
        _, splits = build_task(task_name, cfg)
        datasets[task_name] = {
            "meta": bench.meta.to_dict(),
            "data_seed": cfg.data_seed,
            "split_sizes": {k: len(v) for k, v in splits.items()},
            "majority_class_rate": {k: v.majority_class_rate()
                                    for k, v in splits.items()},
            "overlap_report": bench.overlap_report(splits),
        }
    (out_dir / "datasets.json").write_text(json.dumps(datasets, indent=2))

    # --- principle registry, seal, provenance --------------------------
    reg = PrincipleRegistry.load()
    seal_report = reg.check_seal()
    (out_dir / "principles.json").write_text(json.dumps(
        {p.principle_id: p.to_dict() for p in reg}, indent=2, ensure_ascii=False))
    (out_dir / "blind_view.json").write_text(json.dumps(
        reg.blind_view(), indent=2))
    (out_dir / "seal_report.json").write_text(json.dumps(seal_report, indent=2))

    # --- runs, including every failure ---------------------------------
    from foundry.experiments.study import load_results
    run_counts: dict[str, int] = {}
    failed: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []
    for stage in ("tune", "main", "replicate", "sweep"):
        recs = load_results(sorted(results_dir.glob(f"{stage}_*.jsonl")))
        recs = [r for r in recs if r.get("stage") == stage]
        run_counts[stage] = len(recs)
        all_runs.extend(recs)
        for r in recs:
            if r.get("diverged"):
                failed.append({"stage": stage, "spec": r["spec_name"],
                               "seed": r["seed"], "lr": r.get("lr"),
                               "reason": r.get("divergence_reason", "")})
    (out_dir / "runs.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in all_runs))

    analysis_path = results_dir / "analysis.json"
    if analysis_path.exists():
        (out_dir / "analysis.json").write_text(analysis_path.read_text())

    # --- documents -----------------------------------------------------
    doc_dir = out_dir / "docs"
    doc_dir.mkdir(exist_ok=True)
    for name in sorted(p.name for p in docs_dir.glob("*.md")):
        (doc_dir / name).write_text((docs_dir / name).read_text())

    # --- manifest ------------------------------------------------------
    status = _run(["git", "status", "--porcelain"])
    manifest = PackageManifest(
        study_id=study_id,
        created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
        source_commit=_run(["git", "rev-parse", "HEAD"]) or "unknown",
        source_dirty=bool(status),
        python_version=platform.python_version(),
        platform=platform.platform(),
        packages=_packages(),
        seal_report=seal_report,
        run_counts=run_counts,
        failed_runs=failed,
        limitations=list(limitations or DEFAULT_LIMITATIONS),
    )
    for path in sorted(out_dir.rglob("*")):
        if path.is_file() and path.name != "manifest.json":
            manifest.file_hashes[str(path.relative_to(out_dir))] = _sha256(path)
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest.to_dict(), indent=2))
    return manifest


DEFAULT_LIMITATIONS = (
    "Scale: models are ~135k parameters trained for 1500 optimiser steps on "
    "40-token contexts, on CPU. Nothing here licenses a claim about behaviour "
    "at larger scale; the small-scale conclusion is a conclusion about small "
    "scale.",
    "Depth range: the out-of-distribution split extends one to two composition "
    "steps beyond training. This is not an asymptotic generalisation claim.",
    "The state-space baseline runs at d_state=4, expand=1, smaller than the "
    "Mamba default, to fit the CPU budget. It is parameter-matched by width but "
    "is a weaker configuration than a GPU study would use.",
    "Adaptive halting is per example over a dense batch, so halting does not "
    "save wall-clock or FLOPs in this implementation. It is evaluated as an "
    "inductive bias, not as a compute saving.",
    "Hyper-parameter search covers three learning rates at one tuning seed per "
    "architecture. Equal across architectures, but small in absolute terms; a "
    "wider search could change the ordering.",
    "The primary benchmark mitigates but cannot fully eliminate the correlation "
    "between nesting depth and sequence length. The measured length overlap is "
    "published with the results; the planning replication removes the confound "
    "entirely by holding token count constant.",
    "Two of the four benchmark tracks named in the protocol (memory, continual "
    "learning) are specified but not run in this phase.",
)
