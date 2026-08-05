# Prior-Art and Novelty Audit

Every proposed operator and architecture component compared against established
work. The question each row answers is: **if you strip the textual framing, is
anything left that is new?**

The honest headline: **most of it is not new.** Two components are
reimplementations of published methods under different names, three are
recombinations, and one narrow thing — the specific conjunction tested — is
arguably novel but is a *study design*, not an architecture.

Difference types: **A** architectural (different computation), **T** training
(different objective or schedule), **N** nominal (same thing, different name).

## 1. Component-level audit

| Component | Closest existing method | Exact similarity | Exact difference | Type | Implemented? | Novel without textual framing? |
|---|---|---|---|---|---|---|
| Weight-tied refinement operator (`OP-RECURSIVE-REFINEMENT`) | Universal Transformer (Dehghani et al. 2019) | Identical: one block applied T times with shared parameters | **None.** With `n_levels=1` the RHSN *is* a Universal Transformer, and the study says so — `universal_transformer` is registered as the FP-008 ablation | **N** | yes | **No** |
| Quiescence halting (`OP-QUIESCENCE-HALTING`) | Adaptive Computation Time (Graves 2016); PonderNet (Banino et al. 2021) | Identical ACT formulation: accumulated halting probability, weighted state sum, ponder penalty | Per-example rather than per-position (UT uses per-position). A simplification, not an advance | **N** | yes | **No** |
| Three-level state stack (`OP-MULTISCALE-LATENT-HIERARCHY`) | Hierarchical multiscale RNN (Chung et al. 2017); Hourglass/U-Net transformers; Set Transformer inducing points | Multi-resolution states with bottom-up pooling and top-down conditioning | Level-Markov **prohibition**: tokens may not attend across segments, and the episode state may not read tokens. Most multiscale transformers permit cross-scale shortcuts | **A** | yes — block-local attention with `[G_seg, e]` as extra keys | **Marginal.** The restriction is a real architectural difference, but "restrict attention to a block plus summaries" is BigBird/Longformer-adjacent |
| Scoped episode state with learned reset (`OP-SCOPED-PERSISTENT-STATE`) | GRU reset gate; Transformer-XL segment recurrence; recurrent memory tokens | Gated persistent state updated from a pooled summary | Reset is *toward the initial state* `e_0` rather than toward zero or a decay. Minor | **A**, small | yes — `_EpisodeUpdate` | **No** |
| Cross-level consistency loss | Deep supervision; ladder-network reconstruction losses; self-distillation | Auxiliary loss tying a coarse representation to a pooled fine one | Applied between adjacent hierarchy levels with the target detached, at every refinement step | **T** | yes | **No** |
| Binary-lifting composition (`OP-LOGARITHMIC-COMPOSITION`) | Binary lifting; exponentiation by squaring; Blelloch scan; associative-scan SSMs | Log-depth composition of a shared operator | Learned per-level gate selecting participation | **A** | **no** — specified only | Untestable as stated |
| Priority-override routing (`OP-PRIORITY-OVERRIDE-ROUTING`) | Switch Transformer top-1 routing; decision lists (Rivest 1987); default logic | Hard single-expert selection | Two-level order: specificity dominates priority. MoE routers have no specificity notion | **A** | **no** | **Possibly** — specificity-ordered hard routing is not standard MoE, but is close to decision lists |
| Mixed-radix position code (`OP-MIXED-RADIX-PERIODIC-CODE`) | Sinusoidal/RoPE encodings; residue number systems; grid cells | Multi-frequency phase encoding of position | Integer-ratio periods giving exact finite periodicity and separable digits, vs. geometric irrational ladders | **A**, small | **no** | **Marginal** — residue/grid codes cover most of it |
| Stratified visibility (`OP-STRATIFIED-VISIBILITY`) | Stratified negation in Datalog; Lexical Phonology level ordering; double buffering | Ordered blocks with one-way visibility | Applied to differentiable layers with stop-gradient at boundaries | **A** | **no** | **No** |
| Selective SSM baseline | Mamba (Gu & Dao 2023) | Selective Δ/B/C, depthwise conv, gating | Bidirectional; log-depth Hillis–Steele scan instead of a fused kernel; `d_state=4, expand=1` | **N** | yes | Not claimed as novel — it is a baseline |

## 2. Family-level check against the required list

| Required comparison | Overlap with what is proposed | Verdict |
|---|---|---|
| Universal / recurrent Transformers | **Total** for the recursion component | Not novel |
| Adaptive computation time | **Total** for halting | Not novel |
| Hierarchical recurrent networks | High for the state stack | Recombination |
| State-space models | None (baseline only) | — |
| Memory-augmented networks | Moderate — episode state is a single memory slot | Weaker than existing memory architectures |
| Graph neural networks | Low — the hierarchy is a fixed tree, not learned graph structure | — |
| Factor-graph message passing | **None implemented.** The "Cyclic Constraint Memory Network" family was specified and never built | Cannot claim |
| Equivariant networks | **None implemented.** FP-001/FP-003 name invariances; no equivariant layer exists | Cannot claim |
| Multiscale / hierarchical latent-variable models | High | Recombination |
| Iterative refinement networks | **Total** | Not novel |
| Neural algorithmic reasoning | Task-level overlap (NR-10, GPP-12 resemble CLRS-style probes); no architectural overlap | — |

## 3. What is actually being contributed

Stripped of provenance, the architecture is:

> a Universal Transformer with block-local attention, a two-level summary
> hierarchy, a persistent per-example state with a learned reset, and an
> auxiliary consistency loss.

Every clause names published work. The defensible contributions are **not
architectural**:

1. **A matched-budget, ablation-backed test of a specific conjunction.** Whether
   hierarchy adds anything *on top of* weight-tied recursion at equal parameters
   and equal FLOPs is not, as far as this audit found, cleanly answered in the
   literature — UT papers do not ablate against a hierarchical variant at
   matched budget, and hierarchical-transformer papers do not ablate weight
   tying. That is a study, not an architecture.
2. **The apparatus**: measured budget matching that rounds in the baseline's
   favour, ablations as flags on one implementation, mechanical success criteria,
   hash-sealed immutable records. Engineering, and reusable independently.

## 4. Renaming check

The prohibition is: *do not rename a known technique and present the renamed
version as a new architecture.*

Against it:

- `universal_transformer` is named after the method it is. It is registered as
  an ablation of the proposal, so its identity is visible in the results table
  rather than buried.
- Track B operator ids are functional (`OP-RECURSIVE-REFINEMENT`), and every one
  carries a mandatory `closest_prior_art` list naming what it duplicates.
- The proposal is called RHSN, which names its structure, not a source.
- **A prior violation is on record and corrected.** FP-006 proposed
  "hierarchical block-sparse attention with a global summary token" — BigBird
  and Longformer, renamed. It was caught before use, marked `challenged`, and
  its own objection reads: *"the operator it proposes is standard hierarchical
  sparse attention that was developed without reference to any of this.
  Attribution here would be decorative."*

## 5. Consequences for FAF-2026-02

1. **No novelty claim is preregistered.** The hypotheses are about *effects*
   (does hierarchy help at matched budget?), not about having invented anything.
2. **The Universal Transformer is a first-class comparator**, at matched
   parameters, not a footnote — because it is what the proposal reduces to.
3. **Unimplemented operators cannot be cited.** Binary lifting, priority
   routing, mixed-radix codes and stratified visibility have no implementation
   and are excluded from the study rather than described as if they existed.
4. **Any positive result is reported as "this conjunction, at this scale, beats
   these baselines"** — never as a new architecture.
