# Product Requirements — Formal Architecture Foundry

## 1. What this is

An open-core research operating system for a specific, repeatable workflow:
turn a **formally specified structural principle** into an **executable
architecture**, compare it against **matched baselines** under a
**preregistered protocol**, and establish whether any gain is **caused by the
principle** rather than by extra parameters, compute, tuning or luck.

The platform was built around a study that draws candidate structures from
selected Vedic and Tantric textual traditions. That provenance is *one input
path*, and a deliberately quarantined one. The core product — spec format,
budget matcher, seeded runner, ablation matrix, statistics, reproducibility
export — has no dependency on it and is useful to a researcher who never opens
the corpus module.

## 2. What this is not

- Not a claim that historical texts anticipated, described or predicted machine
  learning, neural networks or modern mathematics.
- Not an implementation of religious, metaphysical or cosmological claims.
- Not a source of authority for an architecture. A principle can *motivate* a
  design; only experiments can support it. Every architecture in the platform
  must stand as a mathematical and computational contribution on its own terms.
- Not a benchmark leaderboard. A working dashboard is not scientific validation.

## 3. Users

| Role | Uses | Needs |
|---|---|---|
| Architecture researcher | archspec, models, runner, stats, attribution | matched baselines without hand-rolling them; ablations that differ in exactly one thing |
| Statistician / methods reviewer | preregistration, analysis plan, run records | every seed, every excluded run, the correction family declared in advance |
| Textual scholar | corpus + principle registry | provenance, licence status, the ability to record disagreement and to *reject* an extraction |
| Reproducibility reviewer | repro package | rebuild the result from a commit, a lockfile and a seed |
| Research lead | dashboards, evidence grading | to see what is supported, what is unsupported, and what was never run |

## 4. Core requirements

### 4.1 Principle registry (`foundry.principles`)
- R1. Every principle carries the full 14-field schema (`docs/PRINCIPLE_SCHEMA.md`).
- R2. A principle that cannot be reduced to a machine-checkable falsifiable
  prediction is **rejected at validation time**, not flagged for later.
- R3. Four epistemic layers stay separated: observation, interpretation,
  abstraction, implementation.
- R4. Multiple interpretations are stored when scholars disagree; an
  interpretation with no named holder is invalid.
- R5. Source passage, edition, translator, language, date and licence status are
  mandatory. Openly licensed source text may be stored inline; copyrighted
  translation and commentary may not.
- R6. Reviewers can challenge or reject an extraction, and the challenge is part
  of the record (see FP-006, retained in a `challenged` state with the reviewer
  objection stored verbatim).
- R7. Sacred terminology is not used for product, module or architecture names.

### 4.2 Bias-blind boundary
- R8. The Architecture Team receives codenamed, source-independent schemas.
- R9. Source-independence is enforced **mechanically**: blind-crossing fields are
  scanned against a provenance vocabulary and a hit fails validation.
- R10. Provenance is unsealed only after a preregistration exists, and the seal
  detects post-hoc edits to that preregistration.

### 4.3 Architecture studio (`foundry.archspec`)
- R11. Specs are declarative, hashable, and the only thing an experiment
  references — a result must be replayable from JSON.
- R12. Typed component signatures are validated for composition before build.
- R13. Parameter and FLOP budgets are **measured** on the compiled module, not
  estimated from a formula.
- R14. The baseline generator *searches* for matched baselines and publishes the
  search trace, rounding in the baseline's favour.
- R15. A proposal must name a carrier component for every principle it claims —
  an unablatable claim fails validation.

### 4.4 Experiment manager (`foundry.experiments`)
- R16. Data seeds are independent of model seeds; all architectures see
  identical data.
- R17. Stages are sharded, resumable and append-only, so a crashed worker loses
  one run, not a stage.
- R18. Model selection and hyper-parameter selection read in-distribution
  validation only.
- R19. Every run records measured FLOPs, wall time, per-seed metrics,
  per-difficulty breakdowns, calibration and per-item correctness.

### 4.5 Attribution studio
- R20. Ablations are generated as flag variants of one implementation, so an
  ablation differs in exactly the named component.
- R21. The matrix covers removal, equal-compute replacement, structural
  randomisation, wrong-but-equally-complex lesion, strength sweep and direct
  intervention on the trained model.
- R22. Evidence is graded: correlational / necessary / sufficient / interaction /
  unexplained residual.

### 4.6 Evaluation and reporting (`foundry.stats`, `foundry.repro`)
- R23. Success criteria are evaluated mechanically against preregistered
  thresholds; the verdict is a conjunction of clauses, each reported separately.
- R24. Failed, divergent and excluded runs are reported, never dropped.
- R25. A p-value alone never produces a positive conclusion.
- R26. The reproducibility package contains commit, lockfile, dataset versions,
  configs, seeds, logs, evaluation outputs, analysis, model card, report and a
  limitations section.

## 5. Definition of done (first release)

A researcher can, end to end:

1. Write a formal principle specification — `foundry/principles/seed_library.py`
2. Connect it to a mathematical operator — `ComponentSpec.principle_ids`
3. Generate a small executable architecture — `compile_spec`
4. Generate a parameter-matched baseline — `build_study_specs` / `match_budget`
5. Run both across multiple seeds — `study.py --stage main`
6. View compute-normalised results — `analyse.py` accuracy-per-GFLOP columns
7. Run at least one automated ablation — the ablation matrix in the spec set
8. Produce a statistical comparison — `foundry.stats.analysis`
9. Export a reproducibility package — `foundry.repro.package`
10. Trace every architectural claim back to its formal hypothesis and, where
    applicable, its textual provenance — `spec.principle_ids` →
    `registry.reveal()`

All ten are implemented and exercised by `tests/` and by the study in
`docs/RESULTS.md`.

## 6. Business model (open core)

**Free and open (MIT):** principle schema and registry, research SDK, core
architecture components, benchmark adapters, local experiment runner,
statistics package, reproducibility export, published reproducibility reports.

**Paid hosted:** managed experiment execution, private team workspaces, large
artefact storage, distributed sweeps, advanced attribution analysis, private
benchmark integration, enterprise identity and governance, priority support.

**Other revenue:** research partnerships, sponsored benchmark studies,
independent architecture evaluation.

**Constraint.** No revenue line depends on the textual hypothesis being correct.
The hosted product's value is matched-budget experimentation and reproducible
attribution — worth the same to a customer who reports a null result. The study
in this repository currently reports the honest outcome of its own hypothesis,
whatever that is, and the platform is sold on the workflow, not the finding.

## 7. Out of scope for phase 1

Multi-tenant web application, PostgreSQL deployment, object storage, queue-based
execution, cluster adapters, JAX backend, corpus ingestion UI. These are
specified in `docs/SYSTEM_ARCHITECTURE.md` and `docs/DATA_MODEL.md` and
scheduled in `docs/ROADMAP.md`; none is built. What is built is the research core
and the study that exercises it.
