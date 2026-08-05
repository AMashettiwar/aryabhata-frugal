# Twelve-Week Implementation Roadmap

Status legend: **[done]** shipped in this repository · **[next]** specified, not
built · **[later]** specified at interface level only.

## Phase 1 — Weeks 1–3: research core and first study **[done]**

| Week | Deliverable | Status |
|---|---|---|
| 1 | Formal principle schema, falsifiability validation, registry, bias-blind boundary, seal | done |
| 1 | Principle library: 10 records with provenance, dissent, one challenged extraction | done |
| 2 | Architecture spec format, typed composition validation, measured budget accounting, matched-baseline generator | done |
| 2 | RHSN + transformer / SSM / memory-augmented / all-MLP baselines; ablation matrix as flags on one implementation | done |
| 2 | NR-10 synthetic recursion benchmark with length-decoupled depth split | done |
| 3 | Seeded, sharded, resumable runner with FLOP accounting and per-item outputs | done |
| 3 | Statistics package: Welch, Mann–Whitney, bootstrap CI, Cohen's *d*, Cliff's δ, Holm | done |
| 3 | Preregistration frozen and hashed into the seal; study executed; results reported | done |
| 3 | Reproducibility package export | done |

**Exit criterion (met):** a researcher can specify a principle, connect it to an
operator, compile an architecture, generate a matched baseline, run both across
seeds, view compute-normalised results, run an ablation, produce a statistical
comparison, export a repro package, and trace every claim to its hypothesis and
provenance.

## Phase 2 — Weeks 4–6: benchmark breadth and attribution automation **[next]**

| Week | Deliverable |
|---|---|
| 4 | **Memory track**: associative recall, copy-with-interference, retention-over-time, recall-by-context-length curves |
| 4 | **Continual-learning track**: task sequences with shared latent structure; forward/backward transfer, forgetting, adaptation speed |
| 5 | Second and third candidate families: Symmetry-Constrained Routing Network (FP-001, FP-003), Cyclic Constraint Memory Network (FP-007 + differentiable factor graph) |
| 5 | Constraint-satisfaction metrics reported **separately from task accuracy**, per protocol |
| 6 | Automated ablation runner: derive the ablation matrix from `is_principle_carrier` rather than hand-listing specs |
| 6 | Scaling curves and Pareto frontiers (accuracy vs parameters, vs training FLOPs, vs inference FLOPs) |
| 6 | Hosted project dashboard (read-only) over the JSONL/NPZ record format |

**Exit criterion:** all four benchmark tracks runnable; the ablation matrix
generated from spec metadata; at least one non-RHSN family evaluated under the
same protocol.

## Phase 3 — Weeks 7–9: platform **[later]**

| Week | Deliverable |
|---|---|
| 7 | PostgreSQL schema migration from `docs/DATA_MODEL.md`; API backend; role-based access with `researcher` denied corpus reads at the DB layer |
| 7 | Object storage for checkpoints and per-item arrays; queue-based execution; containerised experiment images |
| 8 | Corpus studio: ingestion, licensing metadata, passage annotation, parallel translations, version history, disagreement tracking |
| 8 | Independent textual-review workflow: reviewers can challenge or reject an extraction, and the challenge is durable |
| 9 | Architecture studio UI: modular graph editor, shape validation, parameter and FLOP estimators, PyTorch **and JAX** export adapters |
| 9 | Cluster execution adapter; public reproducibility registry |

**Exit criterion:** a textual scholar and an architecture researcher can work in
the same project without the researcher ever seeing provenance before reveal.

## Phase 4 — Weeks 10–12: the preregistered research program **[later]**

| Week | Deliverable |
|---|---|
| 10 | Preregister the full program across reasoning, memory, planning and continual learning; power analysis from Phase 1–2 variance estimates |
| 10 | Scale step: ~10–50M parameters on real GPUs; re-run the Phase 1 comparison at scale to test whether small-scale conclusions hold |
| 11 | Execute; automated attribution matrix for every positive result |
| 11 | Benchmark contamination checks; failure analysis |
| 12 | Reproducibility packages, model cards, public report — **including null results** |

**Exit criterion:** every principle in the registry is marked supported, not
supported at the tested scale, or untested — with evidence attached to each.

## Explicitly not on this roadmap

- Billion-parameter language-model training. The protocol requires validating
  inductive biases on small interpretable tasks first, where mechanisms and
  failure modes can be measured.
- Any milestone whose success is defined as confirming the textual hypothesis. A
  null result completes Phase 4 exactly as well as a positive one, and the
  business model is built so that this is true commercially too.

## Risks

| Risk | Mitigation |
|---|---|
| Small-scale results do not transfer | Phase 4 scale step is a test, not a formality; small-scale claims are labelled as such |
| Attribution is inconclusive | "unexplained residual" is a reportable grade, not a failure state |
| Exoticism bias survives the blind | blind is machine-checked; provenance sealed until preregistration; reviewers can reject extractions (FP-006 already was) |
| The principle set is post-hoc rationalisation of standard methods | `related_modern_methods` is mandatory and non-empty — a principle with no declared prior art is presumed to be undeclared prior art |
| Compute budget drives design | budgets are declared in the preregistration; concessions (e.g. the reduced SSM state) are disclosed in `docs/ARCH_BASELINES.md` rather than buried |
