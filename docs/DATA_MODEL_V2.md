# Revised Data Model (v2)

Supersedes `docs/DATA_MODEL.md`. Changes are driven by what FAF-2026-01 could
not answer about itself.

## 1. What v1 got wrong

| v1 | Consequence | v2 |
|---|---|---|
| `experiment_run` had no record hash | A record could be edited undetectably | `record_sha256`, verified on read |
| `diverged` boolean | Could not distinguish "trained but bad" from "crashed" from "killed" | `completion_status` enum with four states |
| No memory columns | Peak memory unrecoverable | three separately-named memory fields |
| `per_item_uri` only | Checkpoints discarded; metrics not recomputable | `checkpoint_uri` + `checkpoint_sha256` |
| Split hash absent | Recomputed later from possibly-changed code | `dataset_split.content_sha256`, stored at generation |
| Optimiser implicit | Not reconstructible | `optimizer_config`, `scheduler_state` JSON |
| `principle.status` settable by author | Self-approval | `review` table with mandatory reviewer fields |
| Seal covered 2 inputs | Silent drift in benchmarks, models, analysis | `study_freeze` over 11 inputs |
| Deviations unrecorded | Remembered at write-up time, i.e. not | `protocol_deviation` table, append-only |
| One track | Textual rejection would void the science | `neutral_operator` table, no FK to any textual table |

## 2. New and changed tables

```sql
-- ── run records: immutable and self-verifying ──────────────────────────
CREATE TYPE completion_status AS ENUM
  ('completed','diverged','failed','interrupted');

CREATE TABLE experiment_run (              -- append-only
  id                    uuid PRIMARY KEY,
  study_id              uuid NOT NULL REFERENCES study(id),
  spec_id               uuid NOT NULL REFERENCES arch_spec(id),
  job_key               text NOT NULL,
  stage                 text NOT NULL,
  status                completion_status NOT NULL,
  failure_reason        text NOT NULL DEFAULT '',

  seed                  integer NOT NULL,
  data_seed             integer NOT NULL,
  dataset_split_hashes  jsonb   NOT NULL,   -- taken at generation, not recomputed
  optimizer_config      jsonb   NOT NULL,
  scheduler_state       jsonb   NOT NULL,

  params                bigint  NOT NULL,
  train_flops_per_step  bigint  NOT NULL,
  train_flops_total     bigint  NOT NULL,
  inference_flops_per_example bigint NOT NULL,
  flop_methodology      text    NOT NULL,   -- verbatim, so figures are readable
  training_examples_drawn bigint NOT NULL,
  wall_time_s           double precision NOT NULL,

  -- Three figures, named for what they are. One number here would be a lie:
  -- ru_maxrss is a process high-water mark, not a per-run peak.
  process_peak_rss_bytes      bigint,
  run_rss_delta_bytes         bigint,
  torch_peak_allocated_bytes  bigint,       -- CUDA only; NULL on CPU

  checkpoint_uri        text,
  checkpoint_sha256     char(64),
  per_item_uri          text,
  environment           jsonb   NOT NULL,   -- cpu model, threads, precision, versions
  code_commit           text    NOT NULL,
  record_sha256         char(64) NOT NULL,
  created_at            timestamptz NOT NULL DEFAULT now(),

  UNIQUE (study_id, job_key),               -- no silent replacement
  CHECK (status <> 'completed' OR checkpoint_sha256 IS NOT NULL),
  CHECK (status = 'completed' OR failure_reason <> '')
);

-- Immutability is enforced, not requested.
CREATE RULE experiment_run_no_update AS ON UPDATE TO experiment_run DO INSTEAD NOTHING;
CREATE RULE experiment_run_no_delete AS ON DELETE TO experiment_run DO INSTEAD NOTHING;

-- ── dataset splits, hashed where they are made ─────────────────────────
CREATE TABLE dataset_split (
  id             uuid PRIMARY KEY,
  benchmark_id   text NOT NULL,
  split_name     text NOT NULL,
  data_seed      integer NOT NULL,
  n_items        integer NOT NULL,
  content_sha256 char(64) NOT NULL,
  is_ood         boolean NOT NULL DEFAULT false,
  generated_at   timestamptz NOT NULL DEFAULT now(),
  UNIQUE (benchmark_id, split_name, data_seed)
);

-- ── external benchmarks ────────────────────────────────────────────────
CREATE TABLE external_benchmark (
  id                          uuid PRIMARY KEY,
  benchmark_id                text NOT NULL UNIQUE,
  citation                    text NOT NULL,
  dataset_version             text NOT NULL,
  license_name                text NOT NULL,
  license_url                 text NOT NULL,
  redistribution_allowed      boolean NOT NULL,
  split_definition            text NOT NULL,
  contamination_notes         text NOT NULL,
  evaluation_metric           text NOT NULL,
  baseline_reproduction_check text NOT NULL,
  dataset_sha256              char(64) NOT NULL,
  runnable                    boolean NOT NULL DEFAULT false,
  blocked_on                  text NOT NULL DEFAULT '',
  CHECK (runnable OR blocked_on <> '')      -- an unrunnable adapter says why
);

CREATE TABLE external_source (
  id             uuid PRIMARY KEY,
  benchmark_id   uuid NOT NULL REFERENCES external_benchmark(id),
  name           text NOT NULL,
  url            text NOT NULL,
  expected_sha256 char(64) NOT NULL         -- the hash is the version
);

-- ── scholarly review: approval is a person and a process ───────────────
CREATE TYPE review_decision AS ENUM
  ('approve','approve_abstraction_only','revise','reject');

CREATE TABLE scholarly_review (
  id                     uuid PRIMARY KEY,
  principle_id           uuid NOT NULL REFERENCES principle(id),
  reviewer_name          text NOT NULL,
  reviewer_affiliation   text NOT NULL,
  qualifications         text[] NOT NULL,
  qualification_evidence text NOT NULL,
  review_date            date NOT NULL,
  procedure              text NOT NULL,
  decision               review_decision NOT NULL,
  rationale              text NOT NULL,
  author_response        text NOT NULL,
  conflicts_of_interest  text NOT NULL,
  sources_inspected      text[] NOT NULL,
  material_disagreement  text NOT NULL DEFAULT '',
  is_human_reviewer      boolean NOT NULL DEFAULT true,
  created_at             timestamptz NOT NULL DEFAULT now(),
  CHECK (cardinality(qualifications) > 0),
  CHECK (cardinality(sources_inspected) > 0),
  -- An AI may assist; it may not be the reviewer that opens the blind.
  CHECK (is_human_reviewer)
);

ALTER TABLE principle ADD COLUMN authored_by text NOT NULL DEFAULT '';
ALTER TABLE principle ADD CONSTRAINT approval_requires_review CHECK (
  status <> 'approved' OR approving_review_id IS NOT NULL);

-- Author cannot review own work: enforced by trigger, since it spans tables.
CREATE FUNCTION reject_self_review() RETURNS trigger AS $$
BEGIN
  IF EXISTS (SELECT 1 FROM principle p WHERE p.id = NEW.principle_id
             AND btrim(p.authored_by) = btrim(NEW.reviewer_name)) THEN
    RAISE EXCEPTION 'an author cannot be their own independent reviewer';
  END IF;
  RETURN NEW;
END $$ LANGUAGE plpgsql;
CREATE TRIGGER no_self_review BEFORE INSERT ON scholarly_review
  FOR EACH ROW EXECUTE FUNCTION reject_self_review();

-- ── Track B: no foreign key to any textual table, by design ────────────
CREATE TABLE neutral_operator (
  id                      uuid PRIMARY KEY,
  operator_id             text NOT NULL UNIQUE,
  name                    text NOT NULL,
  definition              text NOT NULL,
  invariant               text NOT NULL,
  expected_inductive_bias text NOT NULL,
  falsifiable_prediction  text NOT NULL,
  applicable_task_families text[] NOT NULL,
  closest_prior_art       text[] NOT NULL,
  no_advantage_conditions text[] NOT NULL,
  CHECK (cardinality(closest_prior_art) > 0)   -- undeclared prior art is prior art
);

-- ── deviations and freeze ──────────────────────────────────────────────
CREATE TYPE deviation_severity AS ENUM ('minor','material','fatal');

CREATE TABLE protocol_deviation (          -- append-only
  id              uuid PRIMARY KEY,
  study_id        uuid NOT NULL REFERENCES study(id),
  kind            text NOT NULL,
  severity        deviation_severity NOT NULL,
  description     text NOT NULL,
  detected_at     timestamptz NOT NULL DEFAULT now(),
  detected_by     text NOT NULL,
  affected_stage  text NOT NULL DEFAULT '',
  affected_specs  text[] NOT NULL DEFAULT '{}',
  remediation     text NOT NULL DEFAULT '',
  predeclared     boolean NOT NULL DEFAULT false,
  -- Fatal kinds cannot be filed at a lower severity.
  CHECK (severity = 'fatal' OR kind NOT IN (
    'unreviewed_principle_crossed_blind','analysis_before_matrix_complete',
    'primary_metric_changed_after_results','comparator_removed_after_results',
    'failed_run_replaced','seal_broken','frozen_input_changed'))
);

CREATE TABLE study_freeze (
  study_id     uuid PRIMARY KEY REFERENCES study(id),
  created_at   timestamptz NOT NULL DEFAULT now(),
  hashes       jsonb NOT NULL,             -- 11 named inputs
  externally_timestamped boolean NOT NULL DEFAULT false,
  timestamp_authority    text NOT NULL DEFAULT '',
  CHECK (jsonb_typeof(hashes) = 'object' AND
         (SELECT count(*) FROM jsonb_object_keys(hashes)) >= 11)
);

-- ── blind access log (specified; see BLIND_THREAT_MODEL.md T9) ─────────
CREATE TABLE blind_access_log (            -- append-only
  id            uuid PRIMARY KEY,
  study_id      uuid NOT NULL REFERENCES study(id),
  actor_id      uuid NOT NULL,
  actor_role    member_role NOT NULL,
  layer         text NOT NULL CHECK (layer IN
                  ('observation','interpretation','abstraction','implementation')),
  object_id     text NOT NULL,
  action        text NOT NULL CHECK (action IN ('read','write','reveal')),
  justification text NOT NULL DEFAULT '',
  occurred_at   timestamptz NOT NULL DEFAULT now()
);
```

## 3. Invariants the schema enforces

1. A completed run has a checkpoint hash.
2. A non-completed run has a failure reason.
3. A run record cannot be updated or deleted.
4. One record per `(study, job_key)` — no silent replacement.
5. An approved principle has an approving review.
6. A reviewer is not the author (trigger).
7. A reviewer is human (`CHECK (is_human_reviewer)`).
8. A neutral operator declares prior art.
9. An unrunnable external benchmark says what blocks it.
10. Fatal deviation kinds cannot be filed as minor.
11. A freeze covers at least 11 inputs.

## 4. File-backed equivalents (what exists today)

| Entity | Location | Enforced by |
|---|---|---|
| run record | `results/{stage}_{shard}.jsonl` | `RecordStore.append` — hash-sealed, fsynced, no replacement |
| record integrity | — | `verify_records` → valid / tampered / unsealed / corrupt |
| dataset split hash | `Split.meta["content_sha256"]` | stamped in `build_all` |
| checkpoint | `results/checkpoints/*.pt` | `hash_file` → `checkpoint_sha256` |
| review | `FormalPrinciple.reviewer_identity` + `ScholarlyReview` | `validate()` |
| neutral operator | `foundry/principles/neutral.py` | test asserts no Track A import |
| external benchmark | `foundry/benchmarks/external.py` | `metadata_complete()` |
| deviation | `results/deviations.jsonl` | `DeviationRegistry`, fatal kinds forced |
| freeze | `results/freeze.json` | `StudyFreeze.check` / `enforce_freeze` |
| blind access log | — | **not implemented** |

## 5. Migration from v1

FAF-2026-01 records stay in the archive **unmigrated**. They lack hashes,
memory, checkpoints and status enums, and back-filling those would be
manufacturing provenance. `verify_records` classifies them as `unsealed`, which
is the truthful description, and the analysis reports the count rather than
hiding it.
