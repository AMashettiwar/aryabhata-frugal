# Statistical Analysis Plan

Implementation: `foundry/stats/analysis.py`. Study-specific thresholds:
`docs/PREREGISTRATION.md`.

## 1. Units of analysis

**Seed level (primary).** One run contributes one number. Two architectures are
compared as two small samples of independent runs. This is the primary level
because run-to-run variance from initialisation and batch ordering is the
variance that actually determines whether an architecture difference replicates.

**Item level (secondary).** Two architectures evaluated on byte-identical test
items admit a paired analysis with far more power. It is reported *alongside*,
never *instead of*, the seed-level test: item-level pairing understates seed
variance, which dominates small-model comparisons, and an item-level p-value can
be spectacular for a difference that would vanish on a re-run.

## 2. Tests

| Purpose | Test | Why |
|---|---|---|
| Primary | Welch's two-sample *t* | architectures routinely differ in run-to-run variance; the equal-variance assumption fails exactly where it matters |
| Distribution-free check | Mann–Whitney U | reported always; a large gap between it and Welch signals an outlier-driven result |
| Interval | bootstrap CI on the difference of means, 10 000 resamples | no normality assumption; seeds resampled independently within each group |
| Item level | paired permutation, 10 000 sign flips | exact under the null of exchangeable per-item differences |
| Sweep monotonicity | Spearman ρ | the strength prediction is ordinal, not linear |

## 3. Effect sizes

- **Hedges-corrected Cohen's *d***. The small-sample correction
  `J = 1 − 3/(4(n₁+n₂)−9)` matters at n = 8: uncorrected *d* is biased upward by
  roughly 5% at these sample sizes.
- **Cliff's δ** — non-parametric dominance in [−1, 1], the fraction of
  cross-pairs favouring A minus the fraction favouring B. Robust at tiny n and
  the preregistered effect-size gate (δ ≥ 0.474, conventionally "large").
- **Absolute difference in percentage points** — the effect a reader actually
  cares about, and the one the minimum-effect threshold is stated in.

## 4. Multiple comparisons

Holm–Bonferroni at α = 0.05, step-down, across the **declared confirmatory
family of 11 tests** (`docs/PREREGISTRATION.md` §3).

Two implementation details that are easy to get wrong and are tested:

- **Monotonicity enforcement.** Adjusted p-values are made non-decreasing along
  the sorted order, so a later hypothesis never reports a smaller adjusted p than
  an earlier one.
- **NaN comparisons count toward family size.** A comparison that could not be
  computed (e.g. too few surviving seeds) is carried through as NaN and never
  counted as a rejection — but it still enlarges *m*. Dropping failed
  comparisons from the family would inflate the significance of the rest, which
  is a quiet and common way to manufacture a result.

The attribution family (ablations, controls, sweep, interventions) is corrected
**within itself**, separately. Attribution evidence cannot create a positive
confirmatory conclusion; it can only support or undermine one.

## 5. Exclusions

Declared in advance, applied identically to every architecture:

1. Non-finite loss at any step → excluded.
2. Final running training accuracy < 0.15 → excluded as non-convergent.

Excluded runs are **reported, counted, and not replaced**. Replacing a failed
seed with a fresh one is resampling until the answer is agreeable. If more than 2
of 8 seeds are excluded for any architecture in the confirmatory family, that
architecture's comparisons are reported as unreliable rather than as evidence —
a model that trains only sometimes has told you something, and the something is
not its accuracy.

## 6. What gets reported for every comparison

Every seed's value; mean and median; standard deviation; 95% bootstrap CI for
each group and for the difference; absolute difference; Cohen's *d*; Cliff's δ;
uncorrected p; Mann–Whitney p; Holm-corrected p; item-level paired result; and
per-architecture parameters, training FLOPs and inference FLOPs.

Compute-normalised accuracy (accuracy per training GFLOP, accuracy per inference
MFLOP) is reported alongside raw accuracy, because "better at equal FLOPs" and
"better at equal parameters" are different claims and both are checkable here.

## 7. Success criteria are evaluated mechanically

`evaluate_success()` applies the preregistered thresholds clause by clause and
returns the conjunction plus the list of failed clauses. It is deliberately not a
judgement call: a partial result is reported as partial rather than rounded up to
a finding.

```
corrected_p_below_alpha        Holm-adjusted p ≤ 0.05
ci_excludes_zero               95% CI on the difference does not span 0
meets_minimum_effect           |Δ| ≥ 5.0 pp, in the predicted direction
meets_effect_size              Cliff's δ ≥ 0.474
enough_seeds                   ≥ 8 non-excluded seeds per group
replicated_across_families     ≥ 2 task families
ablation_supports_mechanism    attribution evidence per preregistration §7
no_budget_advantage            wins against both matched baselines
```

**A p-value alone never produces a positive conclusion.** Neither does a
significant result below the effect threshold, nor one that fails to replicate,
nor one whose gain disappears against the FLOP-matched control.

## 8. Attribution grading

| Grade | Meaning |
|---|---|
| correlational | gain observed; ablations inconclusive |
| necessary | removing the component destroys the gain |
| sufficient | adding the component to a baseline creates the gain |
| interaction | the effect exists only in combination with another component |
| **unexplained residual** | the gain survives every ablation |

The last grade is the one that keeps the framework honest. A gain that survives
removal of the mechanism it is attributed to is **not** evidence for that
mechanism — it is evidence that something else is responsible, and it is reported
that way.

## 9. Pre-committed interpretations

To remove wiggle room after the numbers arrive:

- Proposal beats param-matched but loses to FLOP-matched → **the gain is
  compute, not structure.**
- Proposal beats both, but `rhsn_random_segments` matches the intact model →
  **the hierarchy claim is withdrawn**; whatever helped, it was not the
  structural grouping.
- Proposal beats both, ablations support, but replication fails on GPP-12 →
  **task-specific, not a general inductive bias.**
- Nothing beats the transformer → **null result**, reported as the study's
  finding, with FP-008/009/010 marked *not supported at this scale* in the
  registry rather than quietly retired.
- Intervention at `force_steps=1` leaves accuracy unchanged → **the depth
  mechanism is not producing the answers**, whatever the ablations say.
