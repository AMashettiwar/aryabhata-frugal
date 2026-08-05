# Engineering Remediation Report

Repairs made to the research infrastructure after study FAF-2026-01 was closed
as inconclusive. Every row below is verifiable by running the command in the
last column.

## 1. Required fixes

| # | Required | Status | Where | Verify |
|---|---|---|---|---|
| 1 | Resolve genuine type-checking errors | **done** — 30 → 0 | whole package | `python -m mypy` |
| 2 | Configure and run a project linter | **done** — 573 → 0 | `[tool.ruff]` in `pyproject.toml` | `python -m ruff check .` |
| 3 | Remove unused imports and unreachable code | **done** — 27 `F401`, dead assignment in the archive script | package-wide | `ruff check . --select F` |
| 4 | Peak CPU/GPU memory instrumentation | **done** | `provenance/environment.py::MemoryTracker` | `pytest -k memory_tracker` |
| 5 | Save best-validation checkpoint per run | **done** | `experiments/runner.py` | `pytest -k checkpoint` |
| 6 | SHA-256 for every checkpoint | **done** — `checkpoint_sha256` | `runner.py`, via `hash_file` | inspect a run record |
| 7 | Store split hashes at generation time | **done** | `benchmarks/base.py::build_all` | `pytest -k generation_time` |
| 8 | Complete optimizer and scheduler state | **done** | `experiments/scheduler.py`, checkpoint payload | `pytest -k scheduler` |
| 9 | Hardware model, thread count, precision | **done** | `provenance/environment.py` | `pytest -k environment_capture` |
| 10 | One documented FLOP methodology | **done** — `FLOP_METHODOLOGY` recorded verbatim per run | `provenance/environment.py` | grep a run record |
| 11 | Interruption and recovery tests | **done** | `tests/test_foundry_provenance.py::TestInterruptionRecovery` | `pytest -k recovery` |
| 12 | Completed runs immutable | **done** | `provenance/records.py::RecordStore.append` | `pytest -k immutab` |
| 13 | Analysis reads only hash-valid records | **done** | `experiments/analyse.py::_load_stage` | `pytest -k integrity` |
| 14 | Protocol-deviation registry | **done** | `provenance/deviations.py` | `pytest -k Deviations` |
| 15 | Detect config changes after sealing | **done** — 11 hashed inputs | `provenance/freeze.py` | `pytest -k Freeze` |

## 2. What each fix actually changed

### Memory (4)
`ru_maxrss` is a **process-lifetime** high-water mark. A worker running twenty
experiments would report the largest footprint any of them reached, for all
twenty. Reporting that as "this run's peak memory" is false, so three figures
are recorded under names that state what they are:
`process_peak_rss_bytes` (an upper bound, not a peak), `run_rss_delta_bytes`
(net change, can be negative), `torch_peak_allocated_bytes` (a true per-run
peak, CUDA only, `None` on CPU rather than a fabricated zero).

### Checkpoints and hashes (5, 6)
Best-validation weights previously lived in memory and were discarded at process
exit, so no reported metric could be recomputed from the weights that produced
it. They are now written with optimiser state, scheduler state, the spec, the
seeds and the split hashes, and the file is SHA-256'd into the run record.

### Split hashes at generation (7)
FAF-2026-01 recomputed split hashes after the fact, which hashes *whatever the
generator does now* — precisely the thing the hash is supposed to detect
changing. `build_all` now stamps `meta["content_sha256"]` at creation and runs
cite the stored value.

### Scheduler state (8)
The learning rate came from a free function, so there was no state to save and a
resumed run could not restore its position on the schedule. `CosineWithWarmup`
holds its own step counter and round-trips through `state_dict`.

### Immutability (12)
`RecordStore.append` seals each record with a hash over its own canonical JSON
and `fsync`s it. Re-appending an identical record is idempotent, so a retried
worker is safe. Appending a **different** record under an existing `job_key`
raises — that is the silent-replacement failure mode, and it is now impossible
rather than discouraged.

### Hash-validated analysis (13)
`verify_records` classifies every line as valid, tampered, unsealed-legacy or
corrupt. Tampered records are excluded **and reported**; a silently dropped
record is indistinguishable from one that never ran. Unsealed legacy records are
counted separately, because a corpus written before hashing existed is not
evidence of tampering — conflating the two would have reported all 49
FAF-2026-01 records as tampered.

### Deviation registry (14)
Append-only log. Six deviation kinds are **fatal by policy** and cannot be filed
at a lower severity by their author: unreviewed principle crossing the blind,
analysis before the matrix is complete, primary metric changed after results,
comparator removed after results, failed run replaced, seal broken.

### Study freeze (15)
FAF-2026-01 sealed the preregistration and the principle registry only, leaving
the benchmark generator, specs, models, runner, analysis code and environment
free to change unnoticed. `create_freeze` hashes eleven inputs; `enforce_freeze`
files a fatal deviation for anything that moved.

## 3. Quality gate

`scripts/quality_gate.py` runs all of it and exits non-zero on any blocking
failure. Current state:

```
  [PASS] unit and integration tests              308 passed
  [PASS] test collection                         308 tests collected
  [PASS] linter (configured ruleset)             All checks passed!
  [PASS] type checker                            no issues in 39 source files
  [PASS] import check                            37 modules import cleanly
  [PASS] determinism tests                       2 passed
  [PASS] leakage tests                           7 passed
  [PASS] split-integrity tests                   7 passed
  [PASS] checkpoint-recovery tests               4 passed
  [PASS] artifact-hash tests                     15 passed
  [PASS] statistical-analysis tests              16 passed
  [PASS] preregistration-seal test               5 passed
  [PASS] run-record integrity                    0 tampered, 0 corrupt, 0 duplicate
  [PASS] study freeze intact                     no freeze recorded yet
  [PASS] no unreviewed record crosses the blind  0 approved, 0 exposed
  GATE: PASS
```

The gate is all-or-nothing. It has already blocked once, on lint findings in a
file written minutes earlier, which is the behaviour that makes it worth having.

## 4. Deliberately not done

**Reformatting `aryabhata_frugal/`.** It is a working, tested package that
predates this project and uses a compact one-line style. Its statement-layout
rules are scoped off in `[tool.ruff.lint.per-file-ignores]` rather than silenced
globally. One genuine defect in it was fixed: a bare `except:` that masked the
original exception now chains with `raise ... from exc`.

**Retrofitting hashes onto FAF-2026-01 records.** They are archived unsealed and
reported as unsealed. Computing hashes now and calling them seals would be
backdating provenance.

**A seq2seq decoder head.** Required before SCAN can run; specified in
`docs/EXTERNAL_BENCHMARKS.md`, not built. The adapter reports
`runnable: False` rather than silently offering a distorted variant.

## 5. Residual limitations

- `torch_peak_allocated_bytes` is `None` on CPU. Torch does not track a CPU
  allocator peak, so on this hardware the only true per-run memory figure is
  unavailable and the recorded figures are bounds.
- Checkpoints are ~540 KB each; a full 225-run study writes ~120 MB. Not
  committed to git; `results/checkpoints/` is ignored.
- The freeze covers `git_tree_clean` as a hash of `git status --porcelain`,
  which detects that the tree is dirty but not which uncommitted change matters.
- `mypy` runs with `ignore_missing_imports`; torch and scipy stubs are
  incomplete, and `foundry.models.*` suppresses five error codes that
  `nn.Module.__getattr__` makes unavoidable. Those suppressions are scoped to
  model code and declared in `pyproject.toml`.
