# FAF-2026-02 — Preregistration

**STATUS: CONFIGURATION FINAL. NOT SEALED. NO CONFIRMATORY RUN EXECUTED.**

Every scientific parameter below is fixed and machine-readable in
`foundry/experiments/faf_2026_02.py`. What remains open is **gate G7**, the
external timestamp, which cannot be obtained in this environment. Until G7
closes this document is a locally attested plan, not an independently verifiable
preregistration, and `GateTable.may_start_confirmatory()` returns `False`.

- Study ID: `FAF-2026-02`
- Predecessor: `FAF-2026-01` — closed **C: inconclusive**, archived read-only at
  `archive/FAF-2026-01/`. **Its runs are not inherited and must never be pooled
  with this study's.**
- Track: **B (source-neutral) only.** See §2.
- Supersedes: `PREREGISTRATION_DRAFT.md`. Differences from the draft are listed
  in §16, because a preregistration that quietly changes is not one.

---

## 1. What changed since FAF-2026-01

| Failure | Repair |
|---|---|
| Confirmatory stage 4/120 complete | Power analysis is binding; a study that cannot afford its own seed count is not run |
| No independent scholarly review | Track B study; makes no textual claim, so none is required |
| Unreviewed records crossed the blind | Crossing requires a complete `ScholarlyReview`; zero approvals means zero crossings |
| Registry edited after sealing | Freeze covers 11 inputs; drift files a fatal deviation |
| No external benchmark | **SCAN now integrated, pinned by SHA-256, and the pipeline is validated — see §4** |
| Runs not self-verifying | Records hash-sealed and immutable; checkpoints hashed; memory and environment recorded |

## 2. Track declaration

**This study makes no claim of textual, historical or religious derivation.**

It tests operators from the source-neutral catalogue
(`foundry/principles/neutral.py`), each defined mathematically with no
provenance. The reason is stated plainly: no qualified independent scholar has
reviewed any Track A extraction, so no Track A record is approved, so no textual
claim is licensed. No AI system has been used as a substitute reviewer.

| Operator | Carrier component |
|---|---|
| `OP-RECURSIVE-REFINEMENT` | weight-tied refinement operator |
| `OP-QUIESCENCE-HALTING` | adaptive halting with forced terminal halt |
| `OP-MULTISCALE-LATENT-HIERARCHY` | three-level state stack with level-Markov conditioning |
| `OP-SCOPED-PERSISTENT-STATE` | episode state with learned reset |

**Novelty: none claimed.** `docs/PRIOR_ART_MATRIX.md` records that weight-tied
recursion and adaptive halting are reimplementations of the Universal
Transformer and ACT respectively. What is tested is a *conjunction at matched
budget*, not an invention.

## 3. Architectures

Built by `foundry/archspec/seq2seq_library.py`. Every architecture is an
encoder paired with the **same** decoder (`foundry/models/decoder.py`), so the
comparison isolates the encoder and cannot be confounded by decoder capacity.

| Role | Spec | Note |
|---|---|---|
| **Primary** | `rhsn` | three levels, weight-tied, halting, cross-level consistency |
| **Primary comparator** | `universal_transformer_param_matched` | the proposal *minus the level constraint*, widened back to parameter parity. This is the comparison that decides whether hierarchy earns its place |
| Parameter-matched baseline | `transformer_param_matched` | width searched to ≥ proposal parameters |
| FLOP-matched control | `transformer_flop_matched` | ≥ proposal *measured* training FLOPs |
| Additional baselines | `ssm`, `token_mixer` | both ≥ proposal parameters |

Budget matching is **measured over the whole encoder-decoder**, not assumed from
the encoder, and rounds **in the baselines' favour**
(`prefer="not_less_than"`). FLOPs are counted with
`torch.utils.flop_counter.FlopCounterMode`, not estimated from a formula.

`token_mixer` carries a stated limitation: its token-mixing MLP has one weight
per position and therefore requires fixed-width input. SCAN sources are padded
to a constant width so this is workable here, but it is a real architectural
restriction and is recorded as one rather than hidden.

**Training budget: 3000 steps for every architecture.** This is fixed by the
baseline reproduction — the point at which the validated pipeline reaches the
published ceiling on the simple split — and was committed *before* any proposal
run. It is not tuned per architecture.

## 4. Benchmark and metric

| | |
|---|---|
| **Primary benchmark** | **SCAN, length split** (Lake & Baroni 2018), pinned by SHA-256 in `foundry/benchmarks/external.py` |
| **Primary split** | `test_ood_length` — target sequences longer than any seen in training |
| **Primary metric** | `exact_match_accuracy`, percentage points |
| Validation | `val_id`, carved from **training only** |
| Replication | NR-10, `test_ood_deep`; and GPP-12 `test_ood_far`, which holds token count constant so the depth/length confound is removed by construction |

**The published split is used as published.** It is not re-partitioned,
re-balanced or resampled. Measured integrity of the adapter:

| Property | Value |
|---|---|
| Train / test pairs | 16 990 / 3 920 |
| Duplicate pairs | 0 / 0 |
| Command overlap train↔test | 0 |
| Action-sequence overlap train↔test | 0 |
| Max train target length | 22 |
| Min test target length | 24 |
| Length-disjoint | true |
| Validation rows also in train | 0 |

### Baseline reproduction — the gate that made this benchmark usable

A single-sided smoke test would have accepted a pipeline that cheats. The check
is **two-sided**: the pipeline must reach the published ceiling on the *simple*
split **and** fail the *length* split.

| Check | Threshold | Measured |
|---|---|---|
| Simple split exact match | ≥ 0.90 | **0.9990, 0.9933** |
| Length split exact match | ≤ 0.30 | **0.0000, 0.0000** |

Learning rate was selected on validation only. `pipeline_validated: true`
(`results/FAF-2026-02/baseline_reproduction.json`).

Recorded honestly: the length-split figure of 0.000 sits at the **bottom** of
the published range rather than at its 0.138 best. The pattern is reproduced;
the exact figure is not matched. This is a pipeline-validation number and **is
never reported as a study result**.

## 5. Scope limit on any conclusion

> Any result is a statement about **SCAN's length split**, plus NR-10 and GPP-12
> where replication is run, and nothing else. No claim about reasoning, memory,
> planning or continual learning in general is permitted, whatever the numbers
> are. SCAN is one compositional-generalization benchmark with one systematic
> gap; success on it is not evidence of compositional generalization in
> general.

This clause is preregistered so it cannot be softened afterwards.

### A floor-effect risk, recorded before results exist

The validated transformer scores **0.000** on the primary split. If every
architecture also scores at or near zero, the study will be unable to
discriminate between them, and the correct report is a **null result with a
floor-effect explanation** — not a search for a split or metric on which
something separates. Recording this in advance removes the temptation to treat
a floor as a surprise that justifies changing the target.

## 6. Hypotheses

Δ is the difference in mean primary metric, percentage points.

- **H1 (primary — does the level constraint earn its place?).**
  `Δ(rhsn, universal_transformer_param_matched) > 0`.
  A negative or null answer **withdraws the hierarchy claim** and is a fully
  reportable result.
- **H2 (parameter gate).** `Δ(rhsn, transformer_param_matched) > 0`
- **H3 (compute gate).** `Δ(rhsn, transformer_flop_matched) > 0`
- **H4, H5 (reference baselines).** `Δ(rhsn, ssm) > 0`, `Δ(rhsn, token_mixer) > 0`

**Confirmatory family, Holm-corrected together: m = 5** — `rhsn` against each
of the five comparators, exactly as returned by
`StudyPlan.confirmatory_family()`. The draft's m = 11 counted comparisons the
runnable study does not perform; the family is the set of tests actually run.

A comparison that fails to produce a number (crashed run, excluded seed) is
**counted in the family size as a NaN**, not dropped. Dropping it would shrink
the correction.

Attribution comparisons form a separate family corrected within itself. They
cannot create a positive conclusion.

## 7. Effect thresholds

All three must hold, in the predicted direction:

- Absolute difference ≥ **5.0 pp**
- Cliff's δ ≥ **0.474**
- 95 % bootstrap CI on the difference excludes zero

## 8. Seeds, data seeds, exclusions

| | |
|---|---|
| Confirmatory seeds | **fixed by the power analysis**, floor of 8. `results/FAF-2026-02/power_analysis.json` |
| Confirmatory data seed | `20260202`, shared by every architecture |
| Pilot seeds / data seed | `9000–9002` / `900017` — disjoint from confirmatory by construction, asserted by test |
| Hyper-parameters | identical grid, identical step budget for every architecture; selected on `val_id` only |
| Exclusion | non-finite loss, or best validation exact match below the declared floor. **Reported, counted, never replaced** |
| Unreliable | > 2 excluded seeds for any architecture → its comparisons are reported as unreliable, not as evidence |

**The seed count is not reduced after seeing the power calculation.** If the
requirement exceeds the declared budget, the study does not run. The budget
itself (`compute_budget_seconds`, `storage_budget_bytes`) was committed before
the pilot completed, so it cannot be widened to manufacture feasibility.

**The pilot never scores a test split.** `pilot_eval_splits()` returns
`["val_id"]` and the driver asserts it. No pilot number about `test_ood_length`
exists, so none can be selected on. The consequence is stated in §9.

## 9. Statistics

Welch's t on per-seed values (primary); Mann–Whitney U (distribution-free
confirmation); 10 000-resample bootstrap percentile CI on the difference;
Hedges-corrected Cohen's *d* and Cliff's δ; paired item-level permutation test
as **secondary only**; Holm–Bonferroni at α = 0.05 across the m = 5 family.

**Known limitation of the power calculation.** Because the pilot may not touch
a test split, the variance driving the seed count is measured on `val_id`. It
is a *proxy* for seed variance on `test_ood_length`. If test variance is larger
— which is likely near a floor — the confirmatory study is **less** powered than
the calculation states. This is recorded in `power_analysis.json` under
`variance_measured_on` and must appear in any report of the result.

**Saturation guard (blocking).** The proxy is only usable while it has
headroom. If any architecture reaches `PROXY_SATURATION_PP = 99.0` pp on
`val_id`, or the pooled standard deviation is exactly zero, `power_analysis`
sets `power_established = False` and G5 **fails**. The reasoning: a standard
deviation measured against a ceiling is small because the task ran out of room,
not because the architectures are stable, so it cannot bound the variance of
exact match on `test_ood_length` — where the validated baseline scores 0.000.
Without this guard a saturated pilot would produce a tiny required seed count
and a confident `FEASIBLE`, which is the most favourable-looking error
available in this study and therefore the one most worth blocking.

`power_established` is tracked separately from `within_budget` so a compute
shortfall and an unusable variance estimate yield different verdicts rather
than one message that hides which occurred.

**Remedy if the guard fires.** Re-pilot on a validation split with headroom —
one drawn to be hard enough that architectures separate on it. **Not** by
substituting the test split to obtain a variance estimate; that would destroy
the confirmatory status the gate exists to protect, and it is prohibited by §8.

## 10. Ablation requirements

For any surviving hypothesis, all eight must be run: exact component removal;
equal-parameter neutral replacement; equal-FLOP neutral replacement; structural
randomisation; incorrect-structure control; strength sweep over applied steps;
predicted-failure test (forcing depth to 1); interaction analysis between
components.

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

The job matrix is fixed before execution. No seed is added after inspecting
results; no run is repeated; no stage is extended. **Test-split results are not
analysed until the matrix is complete.** If the budget is exhausted first, the
study is reported incomplete and is ineligible for a positive conclusion — as
FAF-2026-01 was.

## 13. Outcome rules

Mechanically selected by `evaluate_success`:

- **A. Supported** — every clause in §7–§10 passes, both budget gates pass,
  replication holds, ablations support the mechanism, no fatal deviation.
- **B. Partially supported** — some component's effect survives every clause
  while others do not; the surviving components are named precisely.
- **C. Inconclusive** — matrix incomplete, underpowered, or a fatal deviation.
- **D. Not supported** — matrix complete, no hypothesis meets the criteria.
- **E. Falsified** — a preregistered prediction is contradicted with the
  significance and effect size required to have supported it.

Forbidden conversions: inconclusive → partially successful; synthetic-task win →
general reasoning improvement; correlation → mechanism; textual inspiration →
historical derivation; working platform → scientific validation; statistical
significance → commercial viability.

## 14. Freeze gates

Machine-generated into `results/FAF-2026-02/gate_table.json` by
`scripts/faf_2026_02_gates.py`. All seven are blocking; the table's
`may_start_confirmatory` is the conjunction and has no override path.

| # | Gate | Evidence |
|---|---|---|
| G1 | Code quality gate passes | `results/quality_gate.json` |
| G2 | Benchmark adapter validated | `baseline_reproduction.json` → `dataset_integrity` |
| G3 | Baseline reproduction succeeds | `baseline_reproduction.json` → `summary.pipeline_validated` |
| G4 | Pilot completed | `exploratory/FAF-2026-02/pilot_report.json` |
| G5 | Power analysis passes | `power_analysis.json` → `feasible` |
| G6 | Final configuration frozen | `freeze.json` |
| G7 | **External timestamp obtained** | **none — see below** |

**On G7.** `git push` returns HTTP 403 and the GitHub API returns 403
`Resource not accessible by integration`, while reads return 200. This is an
authorization limit, not a network fault, so no retry schedule applies. G7 is
hard-coded `passed=False` in `foundry/experiments/faf_2026_02.py` and a test
asserts it cannot be flipped by configuration. The freeze is **locally attested
only** and the study must not be described as independently verified.
`docs/FAF-2026-02/EXTERNAL_TIMESTAMP_PACKAGE.md` contains the procedures for
closing it, and requires a working verifier to be added alongside — a receipt
that is read but not checked would not close the gate honestly.

## 15. What would falsify the underlying question

Within this study, the source-neutral question — *does an explicitly
level-constrained hierarchical state architecture improve held-out
compositional generalization beyond weight-tied flat recursion at matched
budget?* — receives a **negative** answer if `rhsn` fails to beat
`universal_transformer_param_matched` by ≥ 5 pp with corrected significance.

That outcome is reported as the finding, and `OP-MULTISCALE-LATENT-HIERARCHY`
is marked **not supported at this scale** in the neutral catalogue rather than
quietly dropped.

## 16. Changes from the draft, and why

| Change | Reason |
|---|---|
| Primary benchmark NR-10 → **SCAN length split** | SCAN became runnable and its pipeline is validated; an established external benchmark is a stronger primary than an internal synthetic one. NR-10 moves to replication |
| §5 scope limit rewritten | The draft's claim that "no established external benchmark is runnable" is no longer true |
| Primary comparator `transformer_param_matched` → `universal_transformer_param_matched` | The draft's own §6 already called this "the study's real question"; the code always encoded it this way. The prose now matches |
| Family size m = 11 → **m = 5** | The draft counted comparisons the runnable study does not perform. m is the set of tests actually run |
| `memory_transformer` dropped from baselines | Not in the runnable spec set; listing an architecture that is not run would misstate the family |
| Added: 3000-step budget, compute budget, storage budget | Fixed in advance so they cannot be tuned to a result |
| Added: floor-effect risk (§5), val-proxy power limitation (§9) | Both are real threats to this study's validity and are better recorded before results than discovered after |
| Added: proxy-saturation guard (§9), blocking G5 | The pilot's learning-rate stage showed every architecture at 0.99–1.00 on `val_id`. Without the guard a saturated proxy would have produced a small seed count and a confident `FEASIBLE`. Added while the pilot was still running, before any variance figure existed |

---

*No confirmatory run has been executed against this document. The pilot is
exploratory and is not scientific evidence.*
