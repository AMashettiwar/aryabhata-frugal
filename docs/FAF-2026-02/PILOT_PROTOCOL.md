# FAF-2026-02 — Exploratory Pilot Protocol

**Status: specified, not run.** No pilot run for FAF-2026-02 exists. The
quality gate must pass and the preregistration must be frozen before any pilot
executes; this document defines what the pilot is permitted to do when it does.

## 1. Purpose

The pilot exists to make the confirmatory study *possible*, not to make it look
good. Every permitted use is about feasibility, variance or bugs.

**Permitted:**

1. Detect software bugs. (FAF-2026-01's pilot earned its keep here: it found an
   adaptive-halting defect that scaled the proposal's readout by ≈0.48.)
2. Estimate seed-to-seed variance, to compute required sample size.
3. Estimate runtime, to size the compute budget.
4. Select training duration — the point where validation curves flatten.
5. Select a reasonable hyper-parameter grid, *identical across architectures*.
6. Identify numerical instability.
7. Reject architectures that cannot train at all.
8. Calculate power requirements.

**Forbidden:**

1. Selecting the final test benchmark based on favourable results.
2. Changing the primary metric after observing test performance.
3. Removing an unfavourable comparator.
4. Selecting the best-performing seed.
5. Presenting any pilot number as evidence.

## 2. Isolation

All pilot output goes to `exploratory/` and never to `results/`:

```
exploratory/
  FAF-2026-02/
    pilot_<n>/
      *.jsonl          run records, stage tagged "pilot"
      *_items.npz
      checkpoints/
      pilot_report.md
```

Enforced mechanically:

- Pilot jobs carry `stage="pilot"`. `foundry/experiments/analyse.py` selects on
  `stage`, and `"pilot"` is not among the stages it loads, so a pilot record
  cannot reach a confirmatory statistic even if the files are co-located.
- Pilot data seeds are drawn from a **disjoint range** (`900_000+`). A pilot
  never touches the confirmatory splits, so pilot inspection cannot contaminate
  the data the study reports on.
- Pilot seeds are drawn from `9000+`, disjoint from confirmatory seeds `0–N`.
- `scripts/quality_gate.py` fails if any record under `results/` has
  `stage == "pilot"`.

## 3. Design

| | |
|---|---|
| Data seed | 900_017 (disjoint from the confirmatory seed) |
| Seeds | 3 per architecture — enough for a variance estimate, too few for a claim |
| Architectures | all of them; the pilot may not preview a subset |
| Metric inspected | **`val_id` only.** Test splits are not evaluated during the pilot |
| Budget | ≤ 15% of the confirmatory compute budget |

The test-split restriction is the load-bearing rule. A pilot that never
evaluates a test split cannot select a benchmark, a metric or a comparator on
test performance, because it has not seen any.

## 4. Power analysis

From pilot variance $s$ on `val_id`, the seeds needed per group to detect the
preregistered minimum effect $\Delta = 5$ pp at $\alpha = 0.05$ (Holm-corrected
across the declared family, $m$ tests) with power $0.8$:

$$n \ge 2\left(\frac{(z_{1-\alpha/(2m)} + z_{0.8})\,s}{\Delta}\right)^2$$

The result is **binding**. If the pilot says the required $n$ exceeds the
compute budget, the options are: raise the minimum effect, cut the family size,
or declare the study underpowered and not run it. Running anyway and reporting
whatever comes out is how a study ends up classified **C**.

FAF-2026-01 had no power analysis. Its 8 seeds were chosen because they fit the
budget.

## 5. Outputs

`exploratory/FAF-2026-02/pilot_<n>/pilot_report.md`, containing:

- bugs found and their fixes, with commit references;
- per-architecture `val_id` variance and the resulting required seed count;
- measured wall-clock and FLOPs per run, and the projected total;
- the chosen training duration with the curves that justify it;
- the hyper-parameter grid, identical for every architecture;
- architectures that failed to train and the evidence;
- **an explicit statement that no test split was evaluated.**

The report contains no test-split numbers. If one appears, the pilot has
violated §1 and the affected comparison is exploratory permanently.

## 6. Pilot-informed decisions must be disclosed

Any design choice the pilot influenced is declared in the preregistration's
prior-disclosure section, as FAF-2026-01 declared its co-primary hypothesis H2.
Disclosure does not neutralise the influence; it lets a reader weigh it.

## 7. Gate

The pilot may begin only when `scripts/quality_gate.py` exits 0. The
confirmatory study may begin only when the pilot report exists, the power
analysis shows the budget suffices, and the preregistration is frozen and
hashed via `foundry.provenance.freeze.create_freeze`.
