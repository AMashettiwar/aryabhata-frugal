"""Quality gate: every check that must pass before a confirmatory study runs.

Exit code 0 means the repository is eligible to begin confirmatory
experimentation. Any non-zero exit means it is not, and the gate names which
check failed.

The gate is deliberately all-or-nothing. A partially passing gate is how a
study ends up running on code that does not type-check, against records that
cannot be verified, under a preregistration that has already drifted.

Run: ``PYTHONPATH=. python3 scripts/quality_gate.py [--study-freeze PATH]``
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Check:
    name: str
    passed: bool
    detail: str
    blocking: bool = True


def _run(cmd: list[str]) -> tuple[int, str]:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    return proc.returncode, (proc.stdout + proc.stderr).strip()


def _last_line(text: str) -> str:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return lines[-1] if lines else ""


def gate(study_freeze: Path | None = None) -> list[Check]:
    checks: list[Check] = []
    py = sys.executable

    code, out = _run([py, "-m", "pytest", "tests/", "-q", "--tb=no"])
    checks.append(Check("unit and integration tests", code == 0, _last_line(out)))

    code, out = _run([py, "-m", "pytest", "tests/", "--collect-only", "-q"])
    n_collected = _last_line(out)
    checks.append(Check("test collection", code == 0, n_collected))

    code, out = _run([py, "-m", "ruff", "check", "."])
    checks.append(Check("linter (configured ruleset)", code == 0, _last_line(out)))

    code, out = _run([py, "-m", "mypy"])
    checks.append(Check("type checker", code == 0, _last_line(out)))

    code, out = _run([py, "-c",
                      "import pkgutil, importlib, foundry;"
                      "mods=[m.name for m in pkgutil.walk_packages("
                      "foundry.__path__, 'foundry.')];"
                      "[importlib.import_module(m) for m in mods];"
                      "print(f'{len(mods)} modules import cleanly')"])
    checks.append(Check("import check", code == 0, _last_line(out)))

    # Targeted suites the protocol names explicitly. Each must exist and pass;
    # a suite that collects zero tests is a failure, not a pass.
    for label, expr in (
        ("determinism tests", "deterministic or determinism"),
        ("leakage tests", "leak or duplicate or blind"),
        ("split-integrity tests", "split or confound or overlap or holds_out"),
        ("checkpoint-recovery tests", "recovery or resume or interrupt or scheduler"),
        ("artifact-hash tests", "hash or seal or integrity or immutab"),
        ("statistical-analysis tests", "holm or effect or permutation or success"),
        ("preregistration-seal test", "seal"),
    ):
        code, out = _run([py, "-m", "pytest", "tests/", "-q", "--tb=no", "-k", expr])
        line = _last_line(out)
        collected_none = "no tests ran" in out or " 0 passed" in line
        checks.append(Check(label, code == 0 and not collected_none, line))

    # Record integrity across whatever result corpora exist.
    try:
        from foundry.provenance.records import verify_records
        paths = [p for p in Path("results").glob("*_*.jsonl")
                 if "items" not in p.name and "all_runs" not in p.name]
        rep = verify_records(paths).to_dict()
        checks.append(Check(
            "run-record integrity",
            rep["clean"],
            f"{rep['n_valid']} valid, {rep['n_hash_mismatch']} tampered, "
            f"{rep['n_unsealed']} unsealed(legacy), "
            f"{rep['n_corrupt_lines']} corrupt, "
            f"{rep['n_duplicate_job_keys']} duplicate"))
    except Exception as exc:
        checks.append(Check("run-record integrity", False, f"{type(exc).__name__}: {exc}"))

    # Study freeze, when one exists. Absence is not a failure before a study is
    # sealed; drift after sealing is.
    if study_freeze and study_freeze.exists():
        try:
            from foundry.provenance.freeze import StudyFreeze
            report = StudyFreeze.load(study_freeze).check()
            checks.append(Check(
                "study freeze intact", report["intact"],
                "no frozen input changed" if report["intact"]
                else f"changed: {sorted(report['changed_inputs'])}"))
        except Exception as exc:
            checks.append(Check("study freeze intact", False, str(exc)))
    else:
        checks.append(Check("study freeze intact", True,
                            "no freeze recorded yet (not blocking pre-seal)",
                            blocking=False))

    # Unreviewed principle records must not be able to reach a confirmatory
    # architecture. With no approvals, the blind must expose nothing.
    try:
        from foundry.principles.registry import PrincipleRegistry
        reg = PrincipleRegistry.load()
        n_blind = len(reg.blind_view(only_approved=True))
        n_approved = len(reg.approved())
        checks.append(Check(
            "no unreviewed record crosses the blind",
            n_blind == n_approved,
            f"{n_approved} approved, {n_blind} exposed to the architecture team"))
    except Exception as exc:
        checks.append(Check("no unreviewed record crosses the blind", False, str(exc)))

    return checks


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--study-freeze", type=Path, default=Path("results/freeze.json"))
    ap.add_argument("--json", type=Path, default=Path("results/quality_gate.json"))
    args = ap.parse_args(argv)

    checks = gate(args.study_freeze)
    width = max(len(c.name) for c in checks)
    print("QUALITY GATE")
    print("=" * (width + 12))
    for c in checks:
        mark = "PASS" if c.passed else ("FAIL" if c.blocking else "warn")
        print(f"  [{mark}] {c.name:<{width}}  {c.detail}")

    blocking_failures = [c.name for c in checks if c.blocking and not c.passed]
    ok = not blocking_failures
    print("=" * (width + 12))
    print("GATE: " + ("PASS — eligible to begin confirmatory experimentation"
                      if ok else
                      f"FAIL — blocked by: {', '.join(blocking_failures)}"))

    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps({
        "passed": ok,
        "blocking_failures": blocking_failures,
        "checks": [{"name": c.name, "passed": c.passed, "detail": c.detail,
                    "blocking": c.blocking} for c in checks],
    }, indent=2))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
