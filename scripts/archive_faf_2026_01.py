"""Freeze FAF-2026-01 as an immutable, read-only exploratory archive.

The study is closed as INCOMPLETE. This script copies everything needed to
audit it, hashes every file, and writes a machine-readable status record. It
never modifies the source artifacts.

Two things are preserved deliberately rather than cleaned up:

* **The false-approval history.** The principle registry originally shipped ten
  records marked ``approved`` when no qualified independent scholar had reviewed
  any of them. Both the pre-correction and post-correction registries are
  archived, together with the commit that made the correction. Deleting the
  error would destroy the audit trail that shows it was caught.
* **The broken seal.** ``check_seal()`` reports the registry changed after
  sealing. That is a true statement about this study and is archived as such.

Run: ``PYTHONPATH=. python3 scripts/archive_faf_2026_01.py``
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

STUDY_ID = "FAF-2026-01"
LABEL = "EXPLORATORY — INCOMPLETE — NOT VALID FOR CONFIRMATORY CLAIMS"
OUT = Path("archive") / STUDY_ID

#: The commit at which the study was closed. ``repository/`` is extracted from
#: this tree, not from the working tree: repairs made *after* the study closed
#: must not appear inside its archive, or the archive misrepresents what the
#: study actually ran on.
STUDY_CLOSE_COMMIT = "7f6d1c409da12c0a427eb2f273940ba4cd67c5a4"

#: The commit that stripped the false approval claims. Everything at or before
#: its parent still carries them, which is the point.
CORRECTION_COMMIT_SUBJECT = "no record may claim approval without a named reviewer"


def sh(*cmd: str) -> str:
    return subprocess.run(cmd, capture_output=True, text=True).stdout.rstrip("\n")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def copy_into(src: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dest_dir / src.name, dirs_exist_ok=True)
    elif src.exists():
        shutil.copy2(src, dest_dir / src.name)


def main() -> int:
    if OUT.exists():
        print(f"refusing to overwrite existing archive at {OUT}; "
              f"the archive is immutable by policy", file=sys.stderr)
        return 1
    OUT.mkdir(parents=True)

    # ── 1. repository state and git history ────────────────────────────
    repo = OUT / "repository"
    repo.mkdir()
    # Extract the tree as it stood when the study closed.
    tar = subprocess.run(
        ["git", "archive", "--format=tar", STUDY_CLOSE_COMMIT],
        capture_output=True)
    if tar.returncode == 0:
        subprocess.run(["tar", "-x", "-C", str(repo)], input=tar.stdout,
                       capture_output=True)
        (repo / "_SNAPSHOT_COMMIT.txt").write_text(
            f"{STUDY_CLOSE_COMMIT}\n\nThis tree is the repository as it stood "
            f"when FAF-2026-01 was closed. Repairs made afterwards are NOT here; "
            f"they are in the working repository and in git/repo.bundle.\n")
    else:  # pragma: no cover - only if the commit is missing
        for item in ("foundry", "aryabhata_frugal", "tests", "docs", "scripts",
                     "pyproject.toml", "README.md", "LICENSE", ".gitignore"):
            copy_into(Path(item), repo)

    git = OUT / "git"
    git.mkdir()
    (git / "log_full.txt").write_text(sh("git", "log", "--stat", "--date=iso"))
    (git / "log_oneline.txt").write_text(sh("git", "log", "--oneline"))
    (git / "HEAD_commit.txt").write_text(sh("git", "rev-parse", "HEAD") + "\n")
    (git / "branch.txt").write_text(sh("git", "rev-parse", "--abbrev-ref", "HEAD") + "\n")
    (git / "status_at_archive.txt").write_text(sh("git", "status", "--porcelain"))
    # A real bundle, so the history is recoverable from the archive alone.
    subprocess.run(["git", "bundle", "create", str(git / "repo.bundle"), "--all"],
                   capture_output=True)

    # ── 2. preregistration and seal ────────────────────────────────────
    prereg = OUT / "preregistration"
    prereg.mkdir()
    copy_into(Path("docs/PREREGISTRATION.md"), prereg)
    (prereg / "PREREGISTRATION.sha256").write_text(
        sha256_file(Path("docs/PREREGISTRATION.md")) + "\n")

    from foundry.principles.registry import PrincipleRegistry
    reg = PrincipleRegistry.load()
    seal_report = reg.check_seal()
    (prereg / "seal_report.json").write_text(json.dumps(seal_report, indent=2))
    copy_into(Path("foundry/principles/seal.json"), prereg)

    # ── 3. principle registry, before and after the correction ─────────
    principles = OUT / "principles"
    principles.mkdir()
    (principles / "after_correction.json").write_text(json.dumps(
        {p.principle_id: p.to_dict() for p in reg}, indent=2, ensure_ascii=False))
    correction = sh("git", "log", "--format=%H", "--grep",
                    CORRECTION_COMMIT_SUBJECT)
    correction_commit = correction.splitlines()[0] if correction else ""
    if correction_commit:
        # Archive the whole pre-correction library, not one sample.
        pre_dir = principles / "before_correction"
        pre_dir.mkdir()
        names = sh("git", "ls-tree", "--name-only",
                   f"{correction_commit}^", "foundry/principles/library/")
        for name in names.splitlines():
            if name.endswith(".json"):
                (pre_dir / Path(name).name).write_text(
                    sh("git", "show", f"{correction_commit}^:{name}"))
        (principles / "correction_commit.txt").write_text(
            f"{correction_commit}\n\n"
            f"Before this commit, all ten records claimed review_status values "
            f"(approved / under_review / challenged) that no qualified "
            f"independent scholar had granted. The pre-correction library is "
            f"preserved in before_correction/ as part of the audit trail.\n")

    # ── 4. run records and study status ────────────────────────────────
    runs = OUT / "runs"
    runs.mkdir()
    manifest_keys: list[str] = []
    n_records = 0
    for src in sorted(Path("results").glob("*.jsonl")):
        shutil.copy2(src, runs / src.name)
        if src.name == "all_runs.jsonl":
            continue
        with open(src) as fh:
            for line in fh:
                if line.strip():
                    rec = json.loads(line)
                    manifest_keys.append(rec.get("job_key", ""))
                    n_records += 1
    for src in sorted(Path("results").glob("*.npz")):
        shutil.copy2(src, runs / src.name)
    for name in ("all_runs.csv", "status_report.json", "analysis.json",
                 "field_availability.json", "dataset_split_hashes.json",
                 "principle_records_full.json"):
        copy_into(Path("results") / name, runs)
    run_manifest_sha = hashlib.sha256(
        "\n".join(sorted(manifest_keys)).encode()).hexdigest()

    # ── 5. test output and quality evidence ────────────────────────────
    qa = OUT / "quality"
    qa.mkdir()
    tests = subprocess.run([sys.executable, "-m", "pytest", "tests/", "-q",
                            "--tb=no"], capture_output=True, text=True)
    (qa / "pytest.txt").write_text(tests.stdout + tests.stderr)
    inventory = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "--collect-only", "-q"],
        capture_output=True, text=True)
    (qa / "pytest_inventory.txt").write_text(inventory.stdout)
    for tool, cmd in (("ruff", [sys.executable, "-m", "ruff", "check", "foundry/",
                                "tests/", "scripts/", "--output-format", "concise"]),
                      ("mypy", [sys.executable, "-m", "mypy", "foundry/",
                                "--ignore-missing-imports"])):
        r = subprocess.run(cmd, capture_output=True, text=True)
        (qa / f"{tool}.txt").write_text(r.stdout + r.stderr)

    # ── 6. deviations and final report ─────────────────────────────────
    copy_into(Path("docs/RESULTS.md"), OUT)
    (OUT / "PROTOCOL_DEVIATIONS.md").write_text(DEVIATIONS)
    (OUT / "README.md").write_text(README_TEMPLATE.format(
        label=LABEL, study_id=STUDY_ID))

    # ── 7. inventory and machine-readable status ───────────────────────
    inventory_rows: list[dict[str, Any]] = []
    for path in sorted(OUT.rglob("*")):
        if path.is_file() and path.name not in ("INVENTORY.json", "STATUS.json"):
            inventory_rows.append({
                "path": str(path.relative_to(OUT)),
                "bytes": path.stat().st_size,
                "sha256": sha256_file(path),
            })
    (OUT / "INVENTORY.json").write_text(json.dumps(
        {"files": inventory_rows, "n_files": len(inventory_rows)}, indent=2))

    status = {
        "study_id": STUDY_ID,
        "label": LABEL,
        "classification": "C",
        "classification_text": (
            "Inconclusive because the study is incomplete and the original "
            "textual-review protocol was not satisfied."),
        "valid_for_confirmatory_claims": False,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "study_close_commit": STUDY_CLOSE_COMMIT,
        "archive_created_at_commit": sh("git", "rev-parse", "HEAD"),
        "repository_snapshot_is_from": "study_close_commit",
        "branch": sh("git", "rev-parse", "--abbrev-ref", "HEAD"),
        "correction_commit": correction_commit,
        "run_manifest_sha256": run_manifest_sha,
        "run_records": n_records,
        "stages": json.loads(Path("results/status_report.json").read_text())["stages"]
                  if Path("results/status_report.json").exists() else None,
        "seal_valid": seal_report.get("valid"),
        "seal_problems": seal_report.get("problems", []),
        "independent_scholarly_review": False,
        "external_timestamp": False,
        "external_timestamp_reason":
            "git push and the GitHub API both return HTTP 403 in this "
            "environment; the history is preserved locally only.",
        "n_archive_files": len(inventory_rows),
        "test_summary": tests.stdout.strip().splitlines()[-1] if tests.stdout else "",
    }
    (OUT / "STATUS.json").write_text(json.dumps(status, indent=2))

    # Make the tree read-only. Advisory, not a security control: the process
    # that wrote it can chmod it back. It exists to make accidental edits fail.
    for path in sorted(OUT.rglob("*"), reverse=True):
        path.chmod(0o555 if path.is_dir() else 0o444)

    print(f"{LABEL}\n")
    print(f"archive         : {OUT}")
    print(f"files           : {len(inventory_rows)}")
    print(f"run records     : {n_records}")
    print(f"run-manifest sha: {run_manifest_sha}")
    print(f"study-close cmt : {status['study_close_commit']}")
    print(f"archived at cmt : {status['archive_created_at_commit']}")
    print(f"seal valid      : {status['seal_valid']}")
    print(f"tests           : {status['test_summary']}")
    return 0


DEVIATIONS = """# FAF-2026-01 — Known Protocol Deviations

Every item here is a deviation from the study's own preregistered protocol.
They are recorded because the study is closed as inconclusive, and a closed
study's deviations are part of its result.

## D1 — Confirmatory stage not executed (fatal)
The preregistration required 8 seeds x 15 architectures on NR-10, 5 seeds on
GPP-12, and a 4-point strength sweep. Delivered: 4 of 120 confirmatory runs,
0 of 40 replication runs, 0 of 20 sweep runs. No confirmatory statistic was
computable. Cause: compute budget exhausted; workers stopped to freeze a
verifiable state.

## D2 — No qualified independent scholarly review (fatal for Track A claims)
All ten principle records were authored by an Anthropic model and initially
carried review_status values (approved / under_review / challenged) that no
human scholar had granted. No Sanskritist, historian of mathematics, or
textual scholar reviewed any record at any point.

## D3 — Unreviewed material crossed the bias blind
Because records were self-marked approved, `blind_view(only_approved=True)`
exposed eight schemas to the architecture stage. Under the protocol's own rule
that only approved records cross the blind, nothing should have crossed. The
architecture under test was therefore designed against unreviewed material.

## D4 — Registry edited after sealing
The false approval statuses were corrected after the preregistration seal was
created. `check_seal()` correctly reports `valid: false`. Any result from this
study is exploratory regardless of the other deviations.

## D5 — No external benchmark
Only repository-authored synthetic generators (NR-10, GPP-12) were used. No
established public benchmark was run, so no claim about reasoning, memory,
planning or continual learning in general is supported.

## D6 — No external timestamp
`git push` and the GitHub API both return HTTP 403 in this environment. The
history exists locally only and has no independent attestation of its date.

## D7 — Incomplete run instrumentation
Peak memory and checkpoint hashes were never recorded; dataset-split hashes
were recomputed after the fact rather than stored at generation time. The runs
are therefore not fully self-verifying.

## D8 — Pilot informed a co-primary hypothesis
Disclosed in the preregistration at the time: a feasibility pilot on a
throwaway data seed suggested the flat recurrent variant might outperform the
proposal, and hypothesis H2 was added partly for that reason. Disclosed, but
still a pilot-informed hypothesis.
"""

README_TEMPLATE = """# {study_id} — ARCHIVED

# {label}

This directory is a frozen, read-only record of study {study_id}. It is closed
with classification **C: inconclusive because the study is incomplete and the
original textual-review protocol was not satisfied.**

**Nothing in this archive supports a confirmatory claim.** It is preserved so
the process — including its failures — can be audited.

## Contents

| Path | What it is |
|---|---|
| `STATUS.json` | machine-readable study status, hashes, classification |
| `INVENTORY.json` | every file with size and SHA-256 |
| `PROTOCOL_DEVIATIONS.md` | eight recorded deviations, two fatal |
| `RESULTS.md` | the generated results report (incomplete-study path) |
| `repository/` | source, tests, docs, scripts as of the freeze commit |
| `git/` | full log, HEAD, branch, and a `repo.bundle` of all refs |
| `preregistration/` | the frozen preregistration, its hash, the seal, the seal report |
| `principles/` | registry before and after the false-approval correction |
| `runs/` | all run records, per-item arrays, exports, analysis output |
| `quality/` | pytest output and inventory, ruff, mypy |

## Why the seal is broken

`preregistration/seal_report.json` reports `valid: false`. This is correct and
intentional: the principle registry was edited after sealing, to strip approval
claims that no qualified reviewer had granted. The tamper-detection mechanism
fired on a real edit. The pre-correction registry is preserved in
`principles/before_correction/` — the error is part of the audit trail and was
not deleted.

## Successor

Study FAF-2026-02 is a new study with a new preregistration. It does not
inherit these runs, and runs from this study must never be pooled with it.
"""


if __name__ == "__main__":
    raise SystemExit(main())
