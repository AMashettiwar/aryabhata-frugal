# System Architecture

## 1. Separation of concerns

Six deployable units. The boundary that matters most is the last one: **the web
server never runs a training job.**

```
┌──────────────────┐   HTTPS    ┌──────────────────┐
│  Web frontend    │───────────▶│  API backend     │
│  TypeScript      │            │  Python (FastAPI)│
└──────────────────┘            └────────┬─────────┘
                                         │ enqueue
                                ┌────────▼─────────┐      ┌────────────────┐
                                │  Job queue       │─────▶│ Compute worker │
                                │                  │      │  (container)   │
                                └──────────────────┘      └───────┬────────┘
        ┌─────────────────┐              │                        │
        │  PostgreSQL     │◀─────────────┴────────────────────────┤
        │  metadata       │                                       │
        └─────────────────┘                                       │
        ┌─────────────────┐                                       │
        │  Object storage │◀──────────────────────────────────────┘
        │  artefacts      │   checkpoints, per-item arrays, logs
        └─────────────────┘
```

| Unit | Responsibility | Never does |
|---|---|---|
| Web frontend | corpus studio, principle registry, architecture editor, dashboards | compute |
| API backend | auth, validation, job submission, result queries | training |
| Research SDK (`foundry`) | specs, models, benchmarks, runner, stats, repro | network I/O |
| Compute worker | executes one stage shard in a pinned container | schema migration |
| PostgreSQL | structured metadata (`docs/DATA_MODEL.md`) | large arrays |
| Object storage | checkpoints, per-item correctness, raw logs | queries |

The SDK is the product's substance and is installable standalone. Everything
above it is orchestration. A researcher running `python -m
foundry.experiments.study --stage main` on a laptop gets the same results the
hosted product would produce, because the hosted product runs the same code path.

## 2. Layering inside the SDK

```
foundry.principles ──┐   (no downward dependencies)
                     │
foundry.archspec ────┼── spec format, budget matcher, compiler
                     │        ▲
foundry.models ──────┘        │ registers kinds
                              │
foundry.benchmarks ── task generators, splits, overlap reports
                              │
foundry.experiments ── runner, study stages, ablation matrix
                              │
foundry.stats ── significance, effect sizes, correction
                              │
foundry.repro ── reproducibility package export
```

**Nothing below `foundry.principles` imports it.** `ArchSpec.principle_ids` is a
list of opaque strings. This is what makes the platform useful to a researcher
with no interest in the textual material: delete `foundry/principles/` and the
architecture, benchmark, experiment and statistics layers still work, minus the
traceability field.

## 3. Plugin seams

**Framework backends.** `foundry.archspec.compiler` keys its registry on
`(framework, kind)`. `register_arch("rhsn", framework="jax")` adds a JAX builder
without touching the spec, runner or statistics layers. Only `torch` is
implemented.

**Architecture kinds.** A new model registers a builder and is immediately
available to every stage, the budget matcher and the ablation matrix.

**Benchmarks.** A subclass of `Benchmark` implementing `generate()` gains split
management, length/difficulty overlap reporting and the runner's whole metric
suite. `ood_splits` is a class attribute so that the held-out split is fixed at
authoring time and cannot be chosen after seeing results.

**Execution adapters.** `run_jobs()` takes a job list and a shard index. Local
execution shards across processes; a cluster adapter would shard across nodes
with no change to job semantics, because a job's seed and data seed are
properties of the job, not of the worker.

## 4. Reproducibility mechanics

- **Seeds are structured.** `data_seed` selects the dataset; `seed` selects
  initialisation and batch ordering. Distinct architectures at the same `seed`
  train on identical batches in identical order.
- **Specs are hashable.** `spec.content_hash()` goes into every run record, so a
  result can be matched to the exact configuration that produced it.
- **Budgets are measured.** `torch.utils.flop_counter` measures the compiled
  module, so the reported compute is what ran, not what a formula predicted.
- **Runs are append-only.** `results/*.jsonl` is written a line at a time and
  flushed. Resumption skips completed `job_key`s.
- **The environment is captured.** Torch version, Python version and platform go
  into every run record; the lockfile and commit go into the repro package.

## 5. Failure handling

| Failure | Behaviour |
|---|---|
| Worker crash mid-stage | completed runs survive in JSONL; re-running resumes |
| Non-finite loss | run marked `diverged`, reason recorded, **kept in the record** |
| Under-trained run | excluded by the preregistered training-accuracy floor, reported and not replaced |
| Budget match outside tolerance | published in the match report with its relative error |
| Seal broken | `check_seal()` reports the problem; the study is labelled exploratory |
| Stage not completed within budget | reported as incomplete with its seed count; ineligible to support a positive conclusion |

Every one of these is *reported* rather than repaired silently. A study whose
failures are invisible is a study whose successes cannot be trusted.

## 6. Security and tenancy (hosted, not built)

Row-level security keyed on `org_id`; the `researcher` role is denied corpus
access at the database layer so the bias-blind boundary is a permission rather
than a convention; workers receive scoped, short-lived credentials for one
study's artefact prefix; experiment containers run without egress; audit trail
via the append-only `review_event`, `preregistration` and `experiment_run`
tables.

## 7. What exists today

Implemented: the entire SDK (`foundry/`), the study driver, the analysis
pipeline, tests. Local multi-process execution via shell-level sharding.

Not implemented: web frontend, API backend, PostgreSQL deployment, object
storage, queue, cluster adapters, JAX backend. The data model and these
interfaces are specified so the research core does not have to be reworked to
sit behind them; see `docs/ROADMAP.md`.
