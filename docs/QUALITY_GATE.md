# Test and Quality Gate

`scripts/quality_gate.py`. Exit 0 means the repository is eligible to begin
confirmatory experimentation. Any non-zero exit names what blocked it.

## 1. Why all-or-nothing

A partially passing gate is how a study ends up running on code that does not
type-check, against records that cannot be verified, under a preregistration
that has already drifted. The gate has no partial-credit mode. It has already
blocked once — on lint findings in a file written minutes earlier — which is the
behaviour that makes it worth having rather than a formality.

## 2. Checks

| Check | Blocking | Passes when |
|---|---|---|
| unit and integration tests | yes | `pytest tests/` exits 0 |
| test collection | yes | collection succeeds; a suite that cannot be collected is not a passing suite |
| linter (configured ruleset) | yes | `ruff check .` clean under the project config |
| type checker | yes | `mypy` clean over all source files |
| import check | yes | every `foundry.*` module imports |
| determinism tests | yes | present **and** passing — zero collected is a failure |
| leakage tests | yes | present and passing |
| split-integrity tests | yes | present and passing |
| checkpoint-recovery tests | yes | present and passing |
| artifact-hash tests | yes | present and passing |
| statistical-analysis tests | yes | present and passing |
| preregistration-seal test | yes | present and passing |
| run-record integrity | yes | no tampered, corrupt or duplicate records |
| study freeze intact | yes, once a freeze exists | no frozen input changed |
| no unreviewed record crosses the blind | yes | records exposed to the architecture team == records approved |

The "present **and** passing" rule matters: a `-k` selector that matches nothing
would otherwise report success for a suite that does not exist.

## 3. Current state

```
  [PASS] unit and integration tests              341 passed
  [PASS] test collection                         341 tests collected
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

Machine-readable copy at `results/quality_gate.json`.

## 4. Test inventory by concern

| Concern | File | Representative test |
|---|---|---|
| Schema rejection rules | `test_foundry_principles.py` | prior art mandatory; zero effect unfalsifiable |
| Blind boundary | `test_foundry_principles.py` | anonymised view omits fields entirely |
| Seal tamper detection | `test_foundry_principles.py` | preregistration edited after sealing is detected |
| Reviewer integrity | `test_foundry_tracks.py` | five AI reviewer names, all rejected |
| Track B independence | `test_foundry_tracks.py` | Track B imports nothing from Track A |
| Benchmark ground truth | `test_foundry_benchmarks.py` | labels re-derived by an independent evaluator |
| Split integrity | `test_foundry_benchmarks.py` | length-confound gate ≥ 0.90 |
| Planning validity | `test_foundry_benchmarks.py` | optimal moves re-derived by BFS; oracle scores 1.0 |
| Model correctness | `test_foundry_models.py` | log-depth scan equals the sequential recurrence to 1.2e-7 |
| Halting correctness | `test_foundry_models.py` | halting mass sums to 1 at every T |
| Budget matching | `test_foundry_models.py` | search rounds in the baseline's favour |
| Record immutability | `test_foundry_provenance.py` | a failed run cannot be silently replaced |
| Interruption recovery | `test_foundry_provenance.py` | kill after 2 of 4 jobs, resume completes exactly the rest |
| Corruption detection | `test_foundry_provenance.py` | truncated final line counted as corrupt |
| Freeze drift | `test_foundry_provenance.py` | changed input files a fatal deviation |
| Deviation policy | `test_foundry_provenance.py` | fatal kinds cannot be downgraded |
| Statistics | `test_foundry_stats.py` | Holm counts NaN comparisons in family size |
| Success criteria | `test_foundry_stats.py` | significance alone is not enough |
| Analysis driver | `test_foundry_analysis.py` | missing replication blocks support |
| External adapters | `test_foundry_tracks.py` | SCAN reproduces published split properties |

## 5. Reproduction from a clean environment

```bash
git clone <repo> && cd aryabhata-frugal
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev,foundry]"
PYTHONPATH=. python scripts/quality_gate.py
```

Verified components: `pip install torch` from PyPI works in this environment
(the pytorch.org index is blocked); `pip freeze` produces the lockfile shipped
in the reproducibility package. **Not verified:** a genuinely clean-container
run from scratch, because this container already has the dependencies installed.
That verification is outstanding and is listed as such rather than claimed.

## 6. Relationship to the study gates

The quality gate is necessary, not sufficient. FAF-2026-02 additionally requires
a completed pilot, a binding power analysis, an affordable seed count, a Track B
declaration review, and a recorded freeze — see
`docs/FAF-2026-02/PREREGISTRATION_DRAFT.md` §14. Six of those seven gates are
currently unmet; the quality gate is the one that passes.
