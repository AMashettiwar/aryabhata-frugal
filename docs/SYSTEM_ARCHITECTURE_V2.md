# Revised System Architecture (v2)

Supersedes `docs/SYSTEM_ARCHITECTURE.md`. The change is one new layer and one
new rule.

## 1. Layers

```
foundry.provenance   ← NEW. hashing, environment, immutable records,
                       deviations, study freeze. Depends on nothing in foundry.
        ▲
foundry.principles   Track A (textual, review-gated) │ Track B (neutral)
        │                                            │  no dependency A→B or B→A
foundry.archspec     specs, budget matcher, compiler
        ▲
foundry.models       proposals and baselines (register kinds)
        │
foundry.benchmarks   synthetic generators │ external adapters (pinned, licensed)
        │
foundry.experiments  runner, scheduler, study stages, analysis, report
        │
foundry.stats        significance, effect sizes, correction
        │
foundry.repro        reproducibility package export
```

**The new rule:** `foundry.provenance` is the bottom layer and imports nothing
else from the package. Everything above may depend on it. This is what makes
hashing, environment capture and record integrity available to the benchmark
layer (split hashes at generation) and the experiment layer (sealed records)
without a cycle.

**The preserved rule:** nothing below `foundry.principles` imports it, and
Track B (`principles.neutral`) imports nothing from Track A. A test asserts the
latter structurally, not just by convention.

## 2. Track separation

```
Track A  corpus → annotation → FormalPrinciple → ScholarlyReview → approved?
                                                         │
                                                         ├─ yes → blind_view()
                                                         └─ no  → stays draft
Track B  NeutralOperator ──────────────────────────────────────→ always available
                                                         │
                                    ArchSpec.principle_ids (opaque strings)
```

An `ArchSpec` cites principle ids as opaque strings. It cannot tell whether an
id refers to a Track A record or a Track B operator, and does not need to. The
consequence that matters: **deleting Track A entirely leaves the experiment
system fully functional.**

## 3. Data flow with integrity points

```
StudyConfig ──► build_all() ──► Split + content_sha256          [hash at source]
                                   │
ArchSpec ──► compile_spec ──► Module
                                   │
                     run_experiment()
                       ├─ capture_environment()                 [hardware, precision]
                       ├─ MemoryTracker                         [3 named figures]
                       ├─ measure_flops()                       [one documented method]
                       ├─ CosineWithWarmup.state_dict()         [resumable]
                       ├─ torch.save(...) → hash_file()         [checkpoint + hash]
                       └─ RunResult
                                   │
                     RecordStore.append() ──► hash_json + fsync  [sealed, immutable]
                                   │
                     verify_records() ──► valid|tampered|unsealed|corrupt
                                   │
                     analyse() ──► only verified records         [integrity gate]
                                   │
                     evaluate_success() ──► A|B|C|D|E            [mechanical]
```

Every arrow that crosses a process or time boundary carries a hash.

## 4. Freeze and drift

`create_freeze()` hashes eleven inputs before a confirmatory study: git commit,
tree cleanliness, principle registry, architecture specs, benchmark generators,
dataset splits, study config, analysis implementation, model implementation,
runner implementation, environment lockfile — plus the preregistration.

`enforce_freeze()` recomputes them and files a **fatal** deviation for anything
that moved. v1 hashed two inputs (preregistration, registry), which is why
FAF-2026-01 could have had its benchmark generator change without notice.

## 5. Execution

Unchanged in shape, corrected in one respect: the previous stage driver used a
shell barrier between stages, and when the launching task was reaped the workers
died with it. Stages are now driven by harness-tracked processes with the
resumability guarantee doing the real work — a killed worker loses at most one
run, and re-running the stage skips completed `job_key`s.

`RecordStore` makes resumption safe rather than merely convenient: a retried
worker that re-appends an identical record is a no-op, and one that tries to
append a *different* record under an existing key raises.

## 6. Failure handling

| Failure | v1 | v2 |
|---|---|---|
| Worker crash | JSONL survives | + fsync per record, `INTERRUPTED` status |
| Non-finite loss | `diverged` flag | `DIVERGED` status, reason recorded |
| Exception in a run | crashed the worker | caught → `FAILED` record with traceback |
| Record edited | undetectable | hash mismatch, excluded and reported |
| Duplicate job key | last write won | raises |
| Frozen input changed | undetectable | fatal deviation |
| Seal broken | reported | reported + fatal deviation |
| Stage incomplete | reported | reported; ineligible for a positive conclusion |

## 7. Hosted product (still not built)

TypeScript frontend, FastAPI backend, PostgreSQL (`docs/DATA_MODEL_V2.md`),
object storage for checkpoints and per-item arrays, queue-based execution,
containerised workers. The web server never runs a training job.

Two v2 additions to the hosted design:

- **Role-enforced blind.** `researcher` is denied corpus access at the database
  layer, and every layer access writes to `blind_access_log`. The blind becomes
  a permission and an audit trail rather than a convention — which is the one
  threat (`T8`) the current single-operator implementation cannot control.
- **Immutability at the database layer.** `experiment_run` carries `DO INSTEAD
  NOTHING` rules for UPDATE and DELETE, so the guarantee does not depend on
  application code.

## 8. What exists today

Implemented: the whole SDK including `foundry.provenance`, Track A/B separation,
the SCAN adapter, the study driver, analysis, report generation, quality gate,
341 tests, clean lint and types.

Not implemented: web frontend, API, PostgreSQL, object storage, queue, cluster
adapters, JAX backend, blind access log, seq2seq decoder head.
