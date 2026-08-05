# NR-10 — Nested Reduction (first synthetic benchmark)

Implementation: `foundry/benchmarks/nested_reduction.py`
Task family: **reasoning**

## 1. Task

Evaluate a nested expression over the digits 0–9 built from three reduction
operators — `MIN`, `MAX`, and `SUM` modulo 10:

```
MIN ( 7 MAX ( 3 SUM ( 2 9 ) ) 4 )   ->   3
MAX ( SUM ( MAX ( MAX ( 4 MIN ( 1 5 ) ) 4 ) 5 8 ) 4 5 )   ->   7
```

10-way classification of the expression's value, read from a `[CLS]` token at
position 0. Chance is 10%; the split's majority-class rate is reported next to
every accuracy, because some splits are not label-balanced and a model can be
above chance while below the constant predictor.

Vocabulary: 17 tokens (pad, cls, 10 digits, 3 operators, 2 parentheses).
Maximum width: 40 tokens.

## 2. Why this task

The primary hypothesis is about **recursion under a fixed compute budget**:
whether iterating one shared operator generalises to compositions deeper than any
seen in training. NR-10 makes that measurable because:

- Its complexity axis (nesting depth) is exactly the number of reduction steps
  the answer requires, so "unseen greater depth" is a literal statement about
  computation, not a proxy.
- Every item has a verifiable ground truth by construction, so there is no
  labelling noise to hide behind.
- It is cheap enough to run 8 seeds × 15 architectures on a CPU, which is what
  makes seed-level statistics affordable at all.

## 3. Splits

| Split | Depth | Arity | OOD | Purpose |
|---|---|---|---|---|
| `train` | 1–3 | 2–6 | – | 20 000 items |
| `val_id` | 1–3 | 2–6 | – | model + hyper-parameter selection (the **only** split either reads) |
| `test_id` | 1–3 | 2–6 | – | in-distribution accuracy |
| `test_ood_deep` | **4–5** | 2–3 | ✔ | **primary metric** — deeper than anything in training |
| `test_ood_wide` | 2–3 | **7–9** | ✔ | discriminating control — wider, not deeper |

Splits are declared as a class attribute, fixed when the task was written. The
protocol forbids selecting an evaluation split after seeing results, and making
the split part of the task is the only way to make that stick.

Exact duplicate token sequences are rejected during generation, so a test item is
never a memorised training item.

## 4. The length confound, and how it is handled

Nesting deeper makes an expression longer. A naive generator therefore produces
an OOD split that is both deeper *and* longer than training — and then a model
that merely fails on long inputs is indistinguishable from a model that fails to
recurse. Depth-generalisation claims built on such a split are not about depth.

Two mitigations:

1. **Linear growth.** Exactly one child of each node recurses; the others are
   leaves. Token count grows linearly in depth rather than exponentially.
2. **Opposed arity ranges.** Training draws arity 2–6 (wide, so training lengths
   span most of the range the task produces); `test_ood_deep` draws arity 2–3
   (deliberately narrow, so deep expressions stay short).

Measured at data seed 17:

| Split | length min–max | mean | fraction inside train length range |
|---|---|---|---|
| `train` | 6–26 | 14.6 | — |
| `test_ood_deep` | 18–27 | 22.3 | **0.983** |
| `test_ood_wide` | 20–35 | 27.0 | 0.501 |

**98.3%** of primary-metric items have a length that occurs in training. The
preregistration sets a gate at ≥ 0.90 and reports the measured value with the
results; below the gate, the primary result is declared confounded.

`test_ood_wide` deliberately *fails* the length gate. That is its job: it is the
split where length and arity are out of distribution but depth is not, so the
two splits' relative degradation is informative about mechanism rather than
about difficulty alone.

## 5. Metrics

- `test_ood_deep_accuracy` — **primary**
- `test_id_accuracy`, `test_ood_wide_accuracy`
- per-depth accuracy on every split (`per_difficulty`)
- expected calibration error, 10 equal-width confidence bins
- `steps_to_val_threshold` — optimiser steps to first reach 80% validation
  accuracy; `-1` when never reached, so "never" stays visible instead of
  silently becoming the training budget
- accuracy per training GFLOP and per inference MFLOP (compute-normalised)
- `intervention_T{k}_accuracy` — the trained model re-evaluated with its halting
  policy overridden to *k* steps

## 6. Known limitations

- 40-token contexts and ~135k-parameter models. Nothing here licenses a claim
  about behaviour at scale.
- Depth 4–5 only. The generalisation gap is one to two steps beyond training, not
  an asymptotic claim.
- `SUM` mod 10 is order-insensitive, as are `MIN` and `MAX`. The task tests
  compositional *depth*, not order sensitivity; a benchmark for order would need
  non-commutative operators.
- The label distribution is not uniform (`MIN`/`MAX` over many digits concentrate
  on extremes), which is why the majority-class rate is reported alongside every
  accuracy rather than assuming a 10% floor.
