# RHSN — Recursive Hierarchical State Network

Implementation: `foundry/models/rhsn.py`. Spec: `foundry/archspec/library.py`.

## 1. Claim

RHSN instantiates three registered principles. The mapping is declared in the
spec and validated: a proposal that claims a principle with no carrier component
fails `ArchSpec.validate()`, because an unablatable claim is not a claim.

| Principle | Neutral name | Carrier component | Ablated by |
|---|---|---|---|
| FP-008 | Strict level-ordered conditioning in a generative hierarchy | `hierarchical_state_stack` | `universal_transformer`, `rhsn_no_consistency` |
| FP-009 | Scoped context inheritance with explicit scope termination | `scoped_episode_state` | `rhsn_no_episode`, `rhsn_no_reset` |
| FP-010 | Fixed-point iteration of a shared operator with quiescence halting | `recursive_refinement` | `rhsn_no_recursion`, `rhsn_no_halting` |

**Primary hypothesis.** A nested multiscale state combined with recursive
refinement improves generalisation to composition depths not seen in training,
at matched parameters and matched compute.

## 2. State

Three levels, in increasing granularity:

| State | Shape | Meaning |
|---|---|---|
| `H` token | (B, N, d) | one vector per position |
| `G` segment | (B, M, d) | one per block of `S = 8` consecutive positions |
| `e` episode | (B, d) | one per example, persistent across refinement steps |

`G` is initialised by masked mean-pooling `H` within each segment; `e` by pooling
`G`. With N = 40 and S = 8 there are M = 5 segments.

## 3. The refinement operator

One operator `Φ` is applied `T = 4` times. Under weight tying, all four
applications share a single parameter set, so parameter count is independent of
`T`.

```
# downward: a token sees its own segment's tokens, its segment state, and e
H ← TransformerBlock(H_seg, key_padding_mask, extra=[G_seg, e])

# upward: a segment absorbs a pooled summary of its own tokens, then mixes
G ← G + Absorb(pool(H_seg))
G ← TransformerBlock(G, extra=[e])

# episode: gated update with an explicit learned scope reset
e ← (1 − r) · U(e, pool(G)) + r · e₀
```

**The level-Markov constraint is the content of FP-008, and it is a constraint on
what is *absent*:** a token never attends to another segment's tokens, and the
episode state never reads tokens directly. Long-range dependencies must traverse
`token → segment → episode → segment → token`. That restriction is the
hypothesis; it is not an addition to the hypothesis class but a restriction of
it, which is what makes it capable of helping or hurting rather than merely
adding capacity.

Block-local attention also makes the token level cost `O(N·S·d)` rather than
`O(N²·d)`, but that is a consequence, not the claim.

## 4. Adaptive halting (FP-010)

Per-example Adaptive Computation Time. At each step a halting probability
`p_t = σ(w·H[:,0])` accumulates; the readout is the halting-weighted sum of the
per-step states; the ponder cost `(updates + remainder)` is penalised at weight
`1e-3`.

An example still running at the step limit is **forced to halt and receives its
entire remaining probability mass.** Omitting this is a subtle and damaging bug:
the per-step weights then sum to less than one and the readout is a fractionally
scaled state. It trains, but badly. The feasibility pilot caught exactly this
(halting weights summing to ≈0.48), the fix is in `_apply_step`'s caller, and
`tests/test_foundry_models.py` asserts the weights sum to 1.

**Honest limitation.** Halting is per example and the batch is dense, so a halted
example still costs a full step of wall-clock and FLOPs. `T` steps of compute are
spent regardless, and the FLOP accounting reflects that. Halting is under test as
an *inductive bias* and as a measure of expected depth — **not** as a compute
saving. Claiming the latter would need a gather-based implementation and is out
of scope for this phase.

## 5. Cross-level consistency

An auxiliary loss ties each level to a pooled summary of the level below:

```
L_cons = MSE(LN(G), LN(pool(H_seg)).detach()) + MSE(LN(e), LN(pool(G)).detach())
```

weighted at 0.1. Layer-norming both sides keeps the term scale-free. The target
is detached so the objective pulls the coarse level toward the fine summary and
not the reverse, which would let the model satisfy the constraint by collapsing
the fine level.

`rhsn_no_consistency` sets the weight to zero and is otherwise bit-identical.

## 6. Budget

At `d_model = 64`, `n_heads = 4`, `T = 4`, `S = 8` on NR-10:

| | params | train GFLOP/step (batch 32) |
|---|---|---|
| `rhsn` | 134 603 | 4.95 |

Every baseline is width-searched to **at least** this parameter count (§
`docs/ARCH_BASELINES.md`), and a second transformer is width-searched to at least
these FLOPs. Weight tying means the two cannot be matched simultaneously, so the
proposal must beat both.

## 7. Variants

Each is a flag on the same class, so the compiled graphs differ in exactly the
named component — an ablation built from a separate code path ablates two things
at once and reports whichever the second one was.

| Spec | Flag | Role | Removes |
|---|---|---|---|
| `rhsn` | — | proposal | — |
| `universal_transformer` | `n_levels=1` | ablation | FP-008 |
| `universal_transformer_param_matched` | `n_levels=1`, width ↑ | baseline | — |
| `rhsn_no_recursion` | `tie_weights=False` | ablation | FP-010 (tying) |
| `rhsn_no_halting` | `halting=False` | ablation | FP-010 (halting) |
| `rhsn_no_episode` | `n_levels=2` | ablation | FP-009 |
| `rhsn_no_reset` | `episode_reset=False` | ablation | FP-009 (scope termination) |
| `rhsn_no_consistency` | `consistency_weight=0` | ablation | FP-008 (consistency) |
| `rhsn_random_segments` | `segment_mode="random"` | random-structure control | — |
| `rhsn_strided_segments` | `segment_mode="strided"` | lesion control | — |
| `rhsn_T{1,2,3,6,8}` | `n_steps=k` | strength sweep | — |

`universal_transformer` is simultaneously the FP-008 ablation and the required
recurrent-transformer baseline. Declaring it once, as the ablation, avoids
running the same configuration twice under two names. Because removing hierarchy
also removes parameters (54 603 vs 134 603), the narrow ablation alone cannot
separate "hierarchy helps" from "parameters help" —
`universal_transformer_param_matched` widens it back to parity and closes that
gap.

## 8. Interventions

`forward(ids, force_steps=k)` overrides the halting policy on a *trained* model.
This is the direct intervention required by the attribution protocol: if depth is
what produces a gain, forcing `k = 1` must destroy it, and the degradation must
be larger on deep items than on in-distribution items. If accuracy is unchanged
when depth is forced to 1, the depth mechanism is not what produces the model's
answers, whatever the ablations say.

Two mechanics worth stating: `force_steps` also bypasses halting, so
`intervention_T4` is "fixed 4 steps, halting bypassed" rather than the model's
own policy; and for untied variants, steps beyond the parameter count reuse the
last step's weights.
