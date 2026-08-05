# Matched Baselines and Controls

Implementation: `foundry/models/baselines.py`, assembled by
`foundry/archspec/library.py::build_study_specs`.

## 1. The matching problem

A weight-tied model has fewer parameters than an untied one at the same FLOPs,
and fewer FLOPs than an untied one at the same parameters. **The two budgets
cannot be equalised simultaneously**, so any single "matched baseline" hands the
proposal an advantage on whichever axis was not matched.

The protocol's answer is to build both and require the proposal to beat both:

| Spec | Matched on | Consequence |
|---|---|---|
| `transformer_param_matched` | parameters | fewer FLOPs than the proposal |
| `transformer_flop_matched` | measured training FLOPs | **more** parameters than the proposal |

If a proposal beats the parameter-matched baseline but loses to the
FLOP-matched one, the honest reading is that it bought its gain with compute.

## 2. How matching is done

`match_budget()` binary-searches an integer knob (here `d_model`, quantised to
the head count) and records every evaluation in a published trace.

Three properties make the search trustworthy:

- **Budgets are measured, not estimated.** `count_parameters` de-duplicates
  shared tensors by identity — necessary because weight tying is the mechanism
  under test — and `measure_flops` uses `torch.utils.flop_counter` on the
  compiled module through a real forward *and backward* pass.
- **Rounding favours the baseline.** `prefer="not_less_than"` picks the smallest
  knob whose budget is **at least** the target. A proposal that still wins cannot
  be accused of having been handed an advantage by quantisation.
- **The residual is published.** Relative error and a `within_tolerance` flag
  (5%) are in the match report and reproduced in the results table.

## 3. Achieved budgets on NR-10

Proposal: `rhsn`, 134 603 parameters, 4.95 GFLOP per training step at batch 32.

| Spec | Role | d_model | params | ×prop | GFLOP/step | ×prop |
|---|---|---|---|---|---|---|
| `rhsn` | proposal | 64 | 134 603 | 1.00 | 4.95 | 1.00 |
| `transformer_param_matched` | baseline | 52 | 136 302 | 1.01 | ~2.8 | 0.57 |
| `transformer_flop_matched` | compute-matched control | 72 | 257 842 | 1.92 | ~5.2 | 1.04 |
| `ssm` | baseline | 56 | 154 250 | 1.15 | — | — |
| `memory_transformer` | baseline | 52 | 136 718 | 1.02 | — | — |
| `token_mixer` | baseline | 60 | 147 830 | 1.10 | — | — |
| `universal_transformer_param_matched` | baseline | 104 | 138 643 | 1.03 | ~10.8 | 2.18 |
| `universal_transformer` | ablation (FP-008) | 64 | 54 603 | 0.41 | ~4.1 | 0.82 |
| `rhsn_no_recursion` | ablation (FP-010) | 64 | 522 059 | 3.88 | 4.95 | 1.00 |

Every baseline holds **at least** the proposal's parameter count. Two controls
are strictly advantaged on both axes at once (`transformer_flop_matched`:
1.92× parameters and 1.04× FLOPs; `universal_transformer_param_matched`: 1.03×
parameters and 2.18× FLOPs). `rhsn_no_recursion` — the untied ablation — has
3.88× the parameters at identical FLOPs, so if the tied model wins there it wins
with fewer parameters, which is the strongest form of that comparison.

## 4. The baselines

### `Transformer` — standard pre-LN encoder
Four blocks, shared embedding/normalisation/readout with every other model.
Doubles as both matched controls via `d_model`.

### `SelectiveSSM` — Mamba-family state-space baseline
Selective (input-dependent) `Δ`, `B`, `C`; depthwise causal convolution; gated
output. **Bidirectional**, because the suite reads out at position 0 and a causal
scan would have seen nothing there — the resulting number would describe the
readout convention rather than state-space models.

The recurrence is evaluated by an associative Hillis–Steele scan in
`ceil(log2 N)` rounds rather than `N` sequential Python steps. This is a pure
speed change, verified against an explicit loop to 1.2e-7. It matters for
*fairness*, not only throughput: a baseline ten times slower than the proposal
because of interpreter overhead is a baseline that quietly gets fewer seeds, or
gets dropped from the study.

**Disclosed handicap.** `d_state=4, expand=1` — smaller than the Mamba default
(`d_state=16, expand=2`). At the default the baseline cost ~4× the proposal per
step and would have consumed most of the CPU budget. The reduced state is
compensated by width during parameter matching, but this is a weaker SSM
configuration than a GPU study would use, and any SSM result here should be read
with that in mind.

### `MemoryTransformer` — memory-augmented baseline
Eight learned persistent slots prepended to the sequence, participating in joint
attention so that every layer both reads from and writes to them.

### `TokenMixer` — parameter-matched neutral architecture
All-MLP mixer: alternating token-mixing and channel-mixing MLPs. No attention, no
recurrence, no hierarchy. Present so any reported gain can be checked against a
model with the same parameters and the same data but none of the structural
machinery under discussion.

## 5. Equal treatment

Every model shares: embedding and learned absolute positions; pre-LN residual
blocks with 4× GELU feed-forward; initialisation (`init_weights`); `[CLS]`
readout at position 0; AdamW with identical betas, weight decay, warmup fraction,
cosine schedule and gradient clipping; identical batch size and number of
optimiser steps; identical data from `data_seed=17`; and the same loss, since
auxiliary terms exist for all models and baselines return zero for them.

**Hyper-parameter budget is identical:** three learning rates × one tuning seed
(900, disjoint from the final seeds 0–7), selected on `val_id` accuracy only. No
architecture receives extra tuning. This is the rule most often broken in
architecture papers, and it is the one that most reliably manufactures a result.

## 6. Structural controls

Not baselines, but the load-bearing part of the attribution argument:

- **`rhsn_random_segments`** — a fixed random position-to-segment map. Identical
  parameters, identical FLOPs, identical everything except that the hierarchy no
  longer corresponds to anything in the input. If this matches the intact model,
  the hierarchy is not doing structural work and the hierarchy claim is
  withdrawn regardless of how the baselines went.
- **`rhsn_strided_segments`** — interleaved assignment: a wrong but equally
  complex grouping, distinguishing "structure matters" from "*this* structure
  matters".
