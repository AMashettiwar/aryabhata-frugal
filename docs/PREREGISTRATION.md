# Preregistration — Study FAF-2026-01

**Status: FROZEN.** Written and committed before any confirmatory run was
executed. Its SHA-256 is recorded in `foundry/principles/seal.json`; any later
edit breaks the seal and `PrincipleRegistry.check_seal()` will report the study
as exploratory rather than confirmatory.

- Study ID: `FAF-2026-01`
- Platform: Formal Architecture Foundry, this repository
- Primary benchmark: Nested Reduction (NR-10)
- Replication benchmark: Graph Path Planning (GPP-12)
- Compute: single 4-core x86-64 CPU container, no accelerator

---

## 0. Prior disclosure: what was done before freezing

Full disclosure of everything that happened before this document was frozen, so
that a reader can judge what was and was not informed by data.

**A feasibility pilot was run** on the primary benchmark using throwaway data
seed **999** — disjoint from the study's data seed 17. The pilot trained `rhsn`,
`transformer_param_matched` and `universal_transformer_param_matched` for one
seed each. It was used for exactly four decisions:

1. **Training budget.** All models were still improving at 700 steps and had
   largely flattened by 2000. 1500 steps was chosen as the shared budget.
2. **Task calibration.** Confirmed that models land well above chance (10%) and
   well below ceiling at this budget, so the comparison can resolve differences.
3. **A bug fix.** The pilot revealed that the adaptive-halting implementation
   never forced halting at the step limit, so per-step readout weights summed to
   ≈0.48 instead of 1. This was a defect, not a result; it was fixed
   (`foundry/models/rhsn.py`) and is covered by a regression test.
4. **Adding hypothesis H2.** The pilot suggested the flat recurrent
   configuration might outperform the full three-level proposal. H2 was
   therefore added as a **co-primary** hypothesis. This is disclosed because it
   is pilot-informed: H2 is not an independent discovery, it is a hypothesis
   chosen partly because a pilot hinted at it, and it is corrected for within
   the same family as H1.

The pilot did **not** inform: the primary metric, the benchmark design, the
success thresholds, the seed count, the exclusion rule, or the architecture set.
Those were fixed before the pilot ran. No pilot number is reported as a result.

**Bias-blind status.** The Architecture Team received codenamed schemas
(`SCHEMA-*`) with all provenance stripped, mechanically verified free of
source-identifying vocabulary. Provenance is unsealed only after this document is
committed, via `PrincipleRegistry.reveal()`.

---

## 1. Primary architecture

`rhsn` — Recursive Hierarchical State Network, specified in `docs/ARCH_RHSN.md`.
Three state levels (token / segment / episode), one weight-tied refinement
operator applied up to 4 times with adaptive halting, and a cross-level
consistency objective. It claims three principles:

| Principle | Neutral name | Carrier component |
|---|---|---|
| FP-008 | Strict level-ordered conditioning in a generative hierarchy | `hierarchical_state_stack` |
| FP-009 | Scoped context inheritance with explicit scope termination | `scoped_episode_state` |
| FP-010 | Fixed-point iteration of a shared operator with quiescence halting | `recursive_refinement` |

## 2. Primary benchmark and metric

**Benchmark:** NR-10 (`docs/BENCHMARK_NR10.md`). Nested MIN/MAX/SUM-mod-10
expressions over digits. Training draws nesting depths 1–3; the primary
evaluation split `test_ood_deep` draws depths 4–5, which appear nowhere in
training.

**Primary metric:** `test_ood_deep_accuracy`, in percentage points.

**Length-confound gate (declared in advance):** the study is only interpretable
as a *depth*-generalisation result if OOD items are not simply longer than
training items. The fraction of `test_ood_deep` items whose token length falls
inside the training length range must be **≥ 0.90**. If it is below 0.90 the
primary result is reported as confounded and is not eligible for a positive
conclusion. (Measured at generation time and published with the results.)

## 3. Hypotheses

Let `Δ(A, B)` be the difference in mean `test_ood_deep_accuracy` between
architectures A and B, in percentage points.

- **H1 (primary).** `Δ(rhsn, transformer_param_matched) > 0`.
- **G1 (compute gate on H1).** `Δ(rhsn, transformer_flop_matched) > 0`.
- **H2 (co-primary, pilot-informed — see §0).**
  `Δ(universal_transformer_param_matched, transformer_param_matched) > 0`.
  This isolates FP-010 (weight-tied recursion with halting) from FP-008/FP-009:
  the architecture is the proposal with its hierarchy removed and its width
  restored to parameter parity.
- **G2 (compute gate on H2).**
  `Δ(universal_transformer_param_matched, transformer_flop_matched) > 0`.
- **H3 (attribution).** Conditional on H1 or H2 being supported, the gain is
  attributable to the named principle. Specified in §7.

**Secondary comparisons** (same family, same correction): the two primary
architectures against `ssm`, `memory_transformer` and `token_mixer`.

**Confirmatory family** — 11 tests, all Holm-corrected together:

```
rhsn vs {transformer_param_matched, transformer_flop_matched, ssm,
         memory_transformer, token_mixer, universal_transformer_param_matched}   (6)
universal_transformer_param_matched vs {transformer_param_matched,
         transformer_flop_matched, ssm, memory_transformer, token_mixer}         (5)
```

Ablation, control, sweep and intervention comparisons form a **separate**
attribution family, corrected within itself (§7). They are not confirmatory
tests of H1/H2 and cannot create a positive conclusion on their own.

## 4. Minimum meaningful effect

- Absolute: **≥ 5.0 percentage points** on the primary metric, in the predicted
  direction.
- Standardised: **Cliff's δ ≥ 0.474** (conventional "large").

A statistically significant difference smaller than this is reported as
significant-but-below-threshold and does **not** support the hypothesis.

## 5. Seeds, exclusions, stopping

- **Seeds:** 8 independent seeds (0–7) per architecture on the primary
  benchmark; 5 (0–4) for replication; 4 (0–3) for the strength sweep.
- **Data seed:** 17 for every architecture and every seed. All architectures see
  byte-identical splits.
- **Hyper-parameters:** equal budget for every architecture — 3 learning rates
  (7.5e-4, 1.5e-3, 3e-3), 1 tuning seed (900, disjoint from 0–7), selected on
  `val_id` accuracy only. No architecture receives extra tuning.
- **Exclusion criterion (declared in advance, applied identically to all):** a
  run is excluded if its loss becomes non-finite, or if its final running
  training accuracy is below **0.15**. Excluded runs are **reported, counted and
  not replaced**. If more than 2 of 8 seeds are excluded for any architecture in
  the confirmatory family, that architecture's comparisons are reported as
  unreliable rather than as evidence.
- **Stopping rule:** the job list is fixed by `make_jobs()` before execution. No
  seeds are added after inspecting results; no run is repeated; no stage is
  extended. If the compute budget is exhausted before a stage completes, the
  incomplete stage is reported as incomplete with its seed count, and is
  ineligible to support a positive conclusion.

## 6. Statistical tests and correction

Detailed in `docs/STATISTICAL_ANALYSIS_PLAN.md`. In brief:

- **Primary test:** Welch's two-sample t-test on per-seed primary-metric values
  (unequal variances not assumed away).
- **Distribution-free confirmation:** Mann–Whitney U, reported alongside.
- **Interval:** 95% bootstrap CI on the difference of means, 10 000 resamples,
  seeds resampled independently within each group.
- **Effect sizes:** Hedges-corrected Cohen's *d* and Cliff's δ.
- **Secondary item-level test:** paired permutation test over the 1500 shared
  test items, 10 000 sign flips, reported but never substituted for the
  seed-level test.
- **Correction:** Holm–Bonferroni at α = 0.05 across the 11-test confirmatory
  family.

## 7. Attribution requirements (H3)

A positive H1/H2 is reported as **principle-attributed** only if the following
hold for the succeeding architecture, corrected within the attribution family:

1. **Removal.** The ablation that removes the principle (FP-010 → `rhsn_no_recursion`
   for weight tying, `rhsn_no_halting` for halting; FP-008 → `universal_transformer`;
   FP-009 → `rhsn_no_episode`, `rhsn_no_reset`) significantly reduces the primary
   metric relative to the full model.
2. **Equal-compute neutral replacement.** The gain survives against
   `transformer_flop_matched`, which spends the same measured training FLOPs
   without the principle.
3. **Structural randomisation.** `rhsn_random_segments` (fixed random
   position-to-segment map, identical parameters and FLOPs) is significantly
   worse than the intact structure. If it is *not* worse, the hierarchy is not
   doing structural work and any hierarchy claim is withdrawn.
4. **Wrong-but-equally-complex structure.** `rhsn_strided_segments` likewise.
5. **Strength monotonicity.** In the sweep over applied steps T ∈ {1,2,3,4,6,8},
   primary-metric accuracy must increase monotonically in T over the range where
   the principle predicts it should (Spearman ρ > 0 with p < 0.05).
6. **Intervention.** Re-evaluating the *trained* model with its halting policy
   overridden to T = 1 must degrade the primary metric substantially. If
   accuracy is unchanged when depth is forced to 1, the depth mechanism is not
   what produces the model's answers.
7. **Predicted failure mode.** Degradation under (6) must be larger on
   `test_ood_deep` than on `test_id`, since deeper items are the ones that
   require more iterations.

Findings are graded: **correlational** (gain observed, ablations inconclusive),
**necessary** (removal destroys the gain), **sufficient** (adding the component
to a baseline creates the gain), or **unexplained residual** (gain survives every
ablation, i.e. it is not coming from the claimed mechanism).

## 8. Success criteria (all must hold)

1. Holm-corrected p ≤ 0.05 on the primary test.
2. 95% CI on the difference excludes zero.
3. Absolute effect ≥ 5.0 pp in the predicted direction.
4. Cliff's δ ≥ 0.474.
5. ≥ 8 non-excluded seeds in both groups.
6. Replicated in ≥ 2 task families (NR-10 reasoning + GPP-12 planning).
7. The compute gate (G1/G2) passes — no advantage in parameters *or* FLOPs.
8. Attribution evidence per §7 supports the mechanism.
9. The length-confound gate (§2) passes.

**Anything short of all nine is reported as a null or partial result.** A null
result is a valid outcome of this study and will be reported as such, including
if the proposal loses to its own baselines.

## 9. Compute budget

Approximately 3 CPU-hours wall clock across 4 single-threaded workers:
~45 min tuning (45 runs), ~1.5 h primary (120 runs), ~35 min replication
(40 runs), ~25 min sweep (20 runs). If exceeded by more than 50%, remaining
stages are dropped and reported as not run — not shortened silently.

## 10. What would falsify the underlying research question

The foundational question is whether formally specified structural principles
produce architectures that beat matched contemporary baselines. Within this
study, that question receives a **negative** answer if the proposal and its
recursion-isolated variant both fail to beat `transformer_param_matched` by
≥ 5 pp with corrected significance. That outcome will be reported as the study's
finding, and the principles involved will be marked in the registry as
**not supported at this scale** rather than quietly retired.
