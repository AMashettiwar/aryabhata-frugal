"""Machine-generated deliverables manifest for FAF-2026-02.

Emits one row per required deliverable with its files, SHA-256 hashes and
sizes. Nothing here is typed by hand: a deliverable whose files are missing is
reported **missing**, not described in prose as though it exists.

Run: ``PYTHONPATH=. python3 scripts/faf_2026_02_deliverables.py``
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any

from foundry.provenance.hashing import hash_file, hash_json

# (number, name, paths). Order matches the requested deliverable list.
DELIVERABLES: list[tuple[int, str, list[str]]] = [
    (1, "Sequence-to-sequence framework", [
        "foundry/benchmarks/seq2seq.py",
        "foundry/models/decoder.py",
        "foundry/experiments/seq2seq_runner.py",
    ]),
    (2, "SCAN adapter", [
        "foundry/benchmarks/scan.py",
        "foundry/benchmarks/external.py",
    ]),
    (3, "Compatible model decoders", [
        "foundry/models/decoder.py",
        "foundry/models/baselines.py",
        "foundry/models/rhsn.py",
        "foundry/archspec/seq2seq_library.py",
    ]),
    (4, "Baseline reproduction report", [
        "results/FAF-2026-02/baseline_reproduction.json",
        "results/FAF-2026-02/baseline_failure_examples.json",
        "scripts/scan_baseline_reproduction.py",
        "scripts/scan_failure_examples.py",
    ]),
    (5, "Exploratory pilot records", [
        "exploratory/FAF-2026-02/pilot_report.json",
        "exploratory/FAF-2026-02/pilot_runs.jsonl",
        "scripts/faf_2026_02_pilot.py",
    ]),
    (6, "Power and feasibility report", [
        "results/FAF-2026-02/power_analysis.json",
        "foundry/experiments/faf_2026_02.py",
    ]),
    (7, "Final FAF-2026-02 preregistration candidate", [
        "docs/FAF-2026-02/PREREGISTRATION.md",
    ]),
    (8, "Freeze-gate report", [
        "results/FAF-2026-02/gate_table.json",
        "results/FAF-2026-02/freeze.json",
    ]),
    (9, "External-timestamp package", [
        "docs/FAF-2026-02/EXTERNAL_TIMESTAMP_PACKAGE.md",
        "results/FAF-2026-02/external_access_check.json",
    ]),
    (10, "Complete quality-gate output", [
        "results/quality_gate.json",
        "results/FAF-2026-02/verification.json",
    ]),
    (11, "Updated repository archive", [
        "archive/FAF-2026-02/MANIFEST.json",
        "archive/FAF-2026-02/git/repo.bundle",
        "results/pre_implementation/manifest.json",
    ]),
]


def _git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return ""


def _entry(path: str) -> dict[str, Any]:
    p = Path(path)
    if not p.exists():
        return {"path": path, "present": False, "sha256": "", "bytes": 0}
    return {"path": path, "present": True, "sha256": hash_file(p),
            "bytes": p.stat().st_size}


def main() -> int:
    rows: list[dict[str, Any]] = []
    for number, name, paths in DELIVERABLES:
        files = [_entry(p) for p in paths]
        rows.append({
            "n": number,
            "deliverable": name,
            "status": "present" if all(f["present"] for f in files) else "missing",
            "missing_files": [f["path"] for f in files if not f["present"]],
            "files": files,
        })

    manifest: dict[str, Any] = {
        "study_id": "FAF-2026-02",
        "git_commit": _git("rev-parse", "HEAD"),
        "git_branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "working_tree_clean": _git("status", "--porcelain") == "",
        "pushed_to_remote": False,
        "push_note": ("git push and the GitHub API both return HTTP 403 while "
                      "reads return 200; see "
                      "results/FAF-2026-02/external_access_check.json"),
        "deliverables": rows,
        "n_present": sum(1 for r in rows if r["status"] == "present"),
        "n_total": len(rows),
    }
    # Deliverable 12 is this file, so it is listed but cannot contain its own
    # hash. Its hash is manifest_sha256 below.
    manifest["deliverable_12"] = {
        "n": 12,
        "deliverable": "SHA-256 hashes for every delivered artifact",
        "status": "present",
        "note": "this manifest; its own digest is manifest_sha256",
    }
    manifest["manifest_sha256"] = hash_json(manifest)

    out = Path("results/FAF-2026-02/deliverables.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2) + "\n")

    width = max(len(r["deliverable"]) for r in rows)
    print(f"{'#':>2}  {'deliverable':<{width}}  status")
    for r in rows:
        print(f"{r['n']:>2}  {r['deliverable']:<{width}}  {r['status']}")
        for f in r["files"]:
            mark = f["sha256"][:16] if f["present"] else "MISSING"
            print(f"      {mark}  {f['path']}")
    print(f"\n{manifest['n_present']}/{manifest['n_total']} deliverables present")
    print(f"manifest_sha256 {manifest['manifest_sha256']}")
    print(f"written to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
