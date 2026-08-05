# FAF-2026-01 — ARCHIVED

# EXPLORATORY — INCOMPLETE — NOT VALID FOR CONFIRMATORY CLAIMS

This directory is a frozen, read-only record of study FAF-2026-01. It is closed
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
