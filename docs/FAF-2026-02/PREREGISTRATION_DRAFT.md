# FAF-2026-02 — Preregistration (DRAFT)

**STATUS: DRAFT. NOT FROZEN. NOT SEALED. NO RUNS EXECUTED.**

This document is not a preregistration until every gate in §14 passes and
`foundry.provenance.freeze.create_freeze` records its hash. Until then it is a
plan, and nothing may be run against it.

- Study ID: `FAF-2026-02`
- Predecessor: `FAF-2026-01` — closed **C: inconclusive**, archived read-only at
  `archive/FAF-2026-01/`. **Its runs are not inherited and must never be pooled
  with this study's.**
- Track: **B (source-neutral) only.** See §2.

---

## 1. What changed since FAF-2026-01

| Failure | Repair |
|---|---|
| Confirmatory stage 4/120 complete | Power analysis is binding; a study that cannot afford its own seed count is not run |
| No independent scholarly review | This is a Track B study; it makes no textual claim, so none is required |
| Unreviewed records crossed the blind | Crossing requires a complete `ScholarlyReview`; zero approvals means zero crossings |
| Registry edited after sealing | Freeze covers 11 inputs, not 2; drift files a fatal deviation |
| No external benchmark | SCAN integrated and pinned; still blocked on a decoder — see §5 scope limit |
| Runs not self-verifying | Records hash-sealed, immutable; checkpoints hashed; memory and environment recorded |

## 2. Track declaration

**This study makes no claim of textual, historical or religious derivation.**

It tests operators from the source-neutral catalogue
(`foundry/principles/neutral.py`), each defined mathematically with no
provenance. The reason is stated plainly: no qualified independent scholar is
available to review any Track A extraction, so no Track A record is approved,
so no textual claim is licensed.

Operators under test:

| Operator | Carrier component |
|---|---|
| `OP-RECURSIVE-REFINEMENT` | weight-tied refinement operator |
| `OP-QUIESCENCE-HALTING` | adaptive halting with forced terminal halt |
| `OP-MULTISCALE-LATENT-HIERARCHY` | three-level state stack with level-Markov conditioning |
| `OP-SCOPED-PERSISTENT-STATE` | episode state with learned reset |

**Novelty:** none is claimed. `docs/PRIOR_ART_MATRIX.md` records that recursion
and halting are reimplementations of the Universal Transformer and ACT. What is
tested is a *conjunction* at matched budget, not an invention.

## 3. Architectures

| Role | Spec | Note |
|---|---|---|
| **Primary** | `rhsn` | three levels, tied, halting, consistency |
| **Primary comparator** | `transformer_param_matched` | width searched to ≥ proposal parameters |
| **Parameter-matched comparator** | `universal_transformer_param_matched` | the proposal minus hierarchy, widened to parity — the comparison that decides whether hierarchy earns its place |
| **FLOP-matched comparator** | `transformer_flop_matched` | ≥ proposal FLOPs, ~1.9× its parameters |
| Baselines | `ssm`, `memory_transformer`, `token_mixer` | all ≥ proposal parameters |
| Ablations | `universal_transformer`, `rhsn_no_recursion`, `rhsn_no_halting`, `rhsn_no_episode`, `rhsn_no_reset`, `rhsn_no_consistency` | one flag each |
| Controls | `rhsn_random_segments`, `rhsn_strided_segments` | equal compute, destroyed / wrong structure |

Budget matching rounds **in the baselines' favour** (`prefer="not_less_than"`).

## 4. Benchmark and metric

| | |
|---|---|
| Primary benchmark | NR-10 (`docs/BENCHMARK_NR10.md`) |
| Primary split | `test_ood_deep` — nesting depths 4–5, absent from training |
| Primary metric | `test_ood_deep_accuracy`, percentage points |
| Replication | GPP-12, `test_ood_far` — identical token count for every item, so the depth/length confound is removed by construction |
| Length-confound gate | ≥ 0.90 of OOD items inside the training length range; measured 0.983 |

## 5. Scope limit on any conclusion

> No established external benchmark is runnable in this environment. Any result
> is a statement about NR-10 and GPP-12 and nothing else. No claim about
> reasoning, memory, planning or continual learning in general is permitted,
> whatever the numbers are.

This clause is preregistered so it cannot be softened afterwards.

## 6. Hypotheses

Δ is the difference in mean primary metric, percentage points.

- **H1 (primary).** `Δ(rhsn, transformer_param_matched) > 0`
- **H2 (hierarchy value — the question FAF-2026-01's pilot raised).**
  `Δ(rhsn, universal_transformer_param_matched) > 0`.
  This is the study's real question: does the hierarchy add anything beyond
  flat weight-tied recursion at equal parameters? A negative or null answer
  **withdraws the hierarchy claim** and is a fully reportable result.
- **G1 (parameter gate).** `Δ(rhsn, transformer_param_matched) > 0`
- **G2 (FLOP gate).** `Δ(rhsn, transformer_flop_matched) > 0`

Confirmatory family, Holm-corrected together, **m = 11**:
`rhsn` vs six comparators; `universal_transformer_param_matched` vs five.

Attribution comparisons form a separate family corrected within itself. They
cannot create a positive conclusion.

## 7. Effect thresholds

- Absolute ≥ **5.0 pp** in the predicted direction
- Cliff's δ ≥ **0.474**
- 95% bootstrap CI on the difference excludes zero

## 8. Seeds, data seeds, exclusions

| | |
|---|---|
| Seeds | **set by the pilot's power analysis**, minimum 8. Not chosen to fit the budget |
| Data seed | one, shared by every architecture; disjoint from the pilot range (900 000+) |
| Pilot seeds | 9000+, disjoint from confirmatory seeds |
| Hyper-parameters | identical grid and identical budget for every architecture; selected on `val_id` only, on a tuning seed disjoint from confirmatory seeds |
| Exclusion | non-finite loss, or final training accuracy < 0.15. **Reported, counted, never replaced** |
| Unreliable | > 2 excluded seeds for any architecture → its comparisons are reported as unreliable, not as evidence |

## 9. Statistics

Welch's t on per-seed values (primary); Mann–Whitney U (distribution-free
confirmation); 10 000-resample bootstrap CI on the difference; Hedges-corrected
Cohen's *d* and Cliff's δ; paired item-level permutation test as **secondary
only**; Holm–Bonferroni at α = 0.05 across the declared family.

## 10. Ablation requirements

For any surviving hypothesis, all eight must be run:
exact component removal; equal-parameter neutral replacement; equal-FLOP neutral
replacement; structural randomisation; incorrect-structure control; strength
sweep over applied steps; predicted-failure test (forcing depth to 1); and
interaction analysis between components.

> If the full model wins but the relevant ablation does not support the
> mechanism, the result is reported as an **unexplained architecture gain**, not
> as validation of the operator.

## 11. Protocol-deviation policy

All deviations recorded in `foundry.provenance.deviations` as they occur. Six
kinds are fatal and cannot be downgraded by their author: unreviewed principle
crossing the blind, analysis before the matrix is complete, primary metric
changed after results, comparator removed after results, failed run replaced,
seal broken. **Any fatal deviation forces classification C or D regardless of
the numbers.**

## 12. Stopping rule

The job matrix is fixed by `make_jobs()` before execution. No seed is added
after inspecting results; no run is repeated; no stage is extended. **Test-split
results are not analysed until the matrix is complete or the stopping rule
fires.** If the budget is exhausted first, the study is reported incomplete and
is ineligible for a positive conclusion — as FAF-2026-01 was.

## 13. Outcome rules

Mechanically selected by `evaluate_success`:

- **A. Supported** — every clause in §7–§10 passes, both gates pass, replication
  holds, ablations support the mechanism, no fatal deviation.
- **B. Partially supported** — some component's effect survives every clause
  while others do not; the surviving components are named precisely.
- **C. Inconclusive** — matrix incomplete, underpowered, or a fatal deviation.
- **D. Not supported** — matrix complete, no hypothesis meets the criteria.
- **E. Falsified** — a preregistered prediction is contradicted with the
  significance and effect size required to support it.

Forbidden conversions: inconclusive → partially successful; synthetic-task win →
general reasoning improvement; correlation → mechanism; textual inspiration →
historical derivation; working platform → scientific validation; statistical
significance → commercial viability.

## 14. Freeze gates — none currently passed

Before this document becomes a preregistration:

| # | Gate | Status |
|---|---|---|
| 1 | `scripts/quality_gate.py` exits 0 | **passing** |
| 2 | Pilot run and report exists | **not done** |
| 3 | Power analysis fixes the seed count | **not done** |
| 4 | Seed count affordable within budget | **not assessed** |
| 5 | Track B declaration reviewed for stray textual claims | **not done** |
| 6 | `create_freeze` records all 11 input hashes | **not done** |
| 7 | External timestamp obtained, or its absence stated | **cannot be obtained** — `git push` and the GitHub API both return HTTP 403 here |

Hashes to be recorded at freeze: git commit, working-tree cleanliness, principle
registry, architecture specs, benchmark generators, dataset splits, study
config, analysis implementation, model implementation, runner implementation,
environment lockfile, and this document.

**On gate 7:** no external timestamp is obtainable in this environment. When the
freeze is created it must be labelled *locally attested only*, and the study
must not be described as independently verified. Publishing to a timestamping
service is required before any external claim of priority.

## 15. What would falsify the underlying question

Within this study, the source-neutral question — *does a multiscale hierarchy
plus weight-tied recursion beat matched baselines on held-out composition
depth?* — receives a **negative** answer if `rhsn` fails to beat both
`transformer_param_matched` and `universal_transformer_param_matched` by ≥ 5 pp
with corrected significance. That outcome will be reported as the finding, and
`OP-MULTISCALE-LATENT-HIERARCHY` will be marked **not supported at this scale**
in the neutral catalogue rather than quietly dropped.
