# Data Model

Two representations of the same entities: the **file-backed** model implemented
today (JSON records, JSONL run logs, NPZ per-item arrays), and the **relational**
model for the hosted product. The relational schema is specified here and is not
yet deployed — see `docs/ROADMAP.md`.

## 1. Entity overview

```
organization
 └── project ────────── study ─────────── preregistration (immutable, hashed)
      │                   │
      │                   ├── arch_spec ──── component ──┐
      │                   ├── experiment_run ────────────┼── principle_link
      │                   └── analysis                   │
      │                                                  │
      ├── corpus ── source_text ── passage ── annotation ┘
      │                              │
      │                              └── interpretation (n per passage)
      └── principle ── falsifiable_prediction
                    └── review_event
```

## 2. Immutability rules

Three tables are append-only; a correction is a new row, never an update:

- `preregistration` — carries `content_hash`; a study that edits it is
  downgraded to exploratory
- `experiment_run` — a result is never revised in place
- `review_event` — a challenge is part of the permanent record

Everything else is versioned with `created_at` / `superseded_by`.

## 3. Relational schema (PostgreSQL)

```sql
-- ── tenancy ────────────────────────────────────────────────────────────
CREATE TABLE organization (
  id            uuid PRIMARY KEY,
  name          text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);

CREATE TYPE project_visibility AS ENUM ('private', 'org', 'public');

CREATE TABLE project (
  id            uuid PRIMARY KEY,
  org_id        uuid NOT NULL REFERENCES organization(id),
  name          text NOT NULL,
  visibility    project_visibility NOT NULL DEFAULT 'private',
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (org_id, name)
);

CREATE TYPE member_role AS ENUM
  ('owner','maintainer','researcher','textual_scholar','reviewer','viewer');

CREATE TABLE membership (
  org_id        uuid NOT NULL REFERENCES organization(id),
  user_id       uuid NOT NULL,
  role          member_role NOT NULL,
  PRIMARY KEY (org_id, user_id)
);

-- ── corpus (provenance-bearing; access gated by role) ──────────────────
CREATE TYPE license_status AS ENUM
  ('public_domain','cc_by','cc_by_sa','copyrighted_not_redistributable','unknown');

CREATE TABLE source_text (
  id                  uuid PRIMARY KEY,
  project_id          uuid NOT NULL REFERENCES project(id),
  work_title          text NOT NULL,
  tradition           text NOT NULL,
  source_language     text NOT NULL,
  approximate_date    text NOT NULL,
  edition             text NOT NULL,
  editor_or_translator text NOT NULL,
  license             license_status NOT NULL,
  -- Copyrighted editions are referenced, never stored. Enforced, not advised.
  body                text,
  CONSTRAINT no_copyrighted_body CHECK (
    body IS NULL OR license IN ('public_domain','cc_by','cc_by_sa'))
);

CREATE TABLE passage (
  id            uuid PRIMARY KEY,
  source_id     uuid NOT NULL REFERENCES source_text(id),
  reference     text NOT NULL,          -- e.g. '1.4.2'
  quoted_text   text,                   -- only when the edition permits
  UNIQUE (source_id, reference)
);

-- Translations are separated from source text so that a copyrighted
-- translation can be cited without being redistributed.
CREATE TABLE translation (
  id            uuid PRIMARY KEY,
  passage_id    uuid NOT NULL REFERENCES passage(id),
  language      text NOT NULL,
  translator    text NOT NULL,
  license       license_status NOT NULL,
  body          text,
  CONSTRAINT no_copyrighted_translation CHECK (
    body IS NULL OR license IN ('public_domain','cc_by','cc_by_sa'))
);

CREATE TABLE interpretation (
  id            uuid PRIMARY KEY,
  passage_id    uuid NOT NULL REFERENCES passage(id),
  summary       text NOT NULL,
  held_by       text NOT NULL,          -- attribution is mandatory
  is_primary    boolean NOT NULL DEFAULT false,
  is_contested  boolean NOT NULL DEFAULT false,
  dissent       text NOT NULL DEFAULT '',
  created_by    uuid NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);

-- ── principle registry ─────────────────────────────────────────────────
CREATE TYPE confidence_level AS ENUM ('high','medium','low','speculative');
CREATE TYPE review_status AS ENUM
  ('draft','under_review','approved','challenged','rejected');

CREATE TABLE principle (
  id                       uuid PRIMARY KEY,
  project_id               uuid NOT NULL REFERENCES project(id),
  principle_id             text NOT NULL,            -- 'FP-010'
  codename                 text NOT NULL,            -- 'SCHEMA-D74F38'
  neutral_name             text NOT NULL,
  passage_id               uuid REFERENCES passage(id),
  primary_interpretation   uuid REFERENCES interpretation(id),
  confidence               confidence_level NOT NULL,
  mathematical_definition  text NOT NULL,
  invariance_or_constraint text NOT NULL,
  computational_operator   text NOT NULL,
  expected_inductive_bias  text NOT NULL,
  applicable_task_families text[] NOT NULL,
  related_modern_methods   text[] NOT NULL,
  no_advantage_conditions  text[] NOT NULL,
  status                   review_status NOT NULL DEFAULT 'draft',
  content_hash             text NOT NULL,
  CHECK (cardinality(related_modern_methods) > 0),
  CHECK (cardinality(no_advantage_conditions) > 0),
  UNIQUE (project_id, principle_id)
);

CREATE TYPE effect_direction AS ENUM ('increase','decrease','no_change');

CREATE TABLE falsifiable_prediction (
  id             uuid PRIMARY KEY,
  principle_id   uuid NOT NULL REFERENCES principle(id),
  metric         text NOT NULL,
  direction      effect_direction NOT NULL,
  versus         text NOT NULL,
  minimum_effect double precision NOT NULL,
  units          text NOT NULL DEFAULT 'absolute',
  condition      text NOT NULL,
  CHECK (direction = 'no_change' OR minimum_effect > 0)
);

CREATE TABLE review_event (               -- append-only
  id            uuid PRIMARY KEY,
  principle_id  uuid NOT NULL REFERENCES principle(id),
  reviewer_id   uuid NOT NULL,
  new_status    review_status NOT NULL,
  rationale     text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now()
);

-- ── study, preregistration, seal ───────────────────────────────────────
CREATE TABLE study (
  id            uuid PRIMARY KEY,
  project_id    uuid NOT NULL REFERENCES project(id),
  slug          text NOT NULL,            -- 'FAF-2026-01'
  title         text NOT NULL,
  created_at    timestamptz NOT NULL DEFAULT now(),
  UNIQUE (project_id, slug)
);

CREATE TABLE preregistration (            -- append-only
  id             uuid PRIMARY KEY,
  study_id       uuid NOT NULL REFERENCES study(id),
  body           text NOT NULL,
  content_hash   text NOT NULL,
  primary_spec   text NOT NULL,
  primary_task   text NOT NULL,
  primary_metric text NOT NULL,
  minimum_effect double precision NOT NULL,
  alpha          double precision NOT NULL,
  correction     text NOT NULL,
  n_seeds        integer NOT NULL,
  frozen_at      timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE registry_seal (
  study_id             uuid PRIMARY KEY REFERENCES study(id),
  registry_hash        text NOT NULL,
  preregistration_hash text NOT NULL,
  codenames            jsonb NOT NULL,
  created_at           timestamptz NOT NULL DEFAULT now()
);

-- ── architecture specs ─────────────────────────────────────────────────
CREATE TYPE arch_role AS ENUM
  ('proposal','baseline','compute_matched_control',
   'random_structure_control','ablation','lesion_control');

CREATE TABLE arch_spec (
  id                 uuid PRIMARY KEY,
  study_id           uuid NOT NULL REFERENCES study(id),
  name               text NOT NULL,
  kind               text NOT NULL,
  role               arch_role NOT NULL,
  dims               jsonb NOT NULL,
  hparams            jsonb NOT NULL DEFAULT '{}',
  controls_for       text,
  removes_principle  text,
  content_hash       text NOT NULL,
  UNIQUE (study_id, name),
  -- A control with nothing to control for is a configuration error.
  CHECK (role IN ('proposal','baseline') OR controls_for IS NOT NULL),
  CHECK (role <> 'ablation' OR removes_principle IS NOT NULL)
);

CREATE TABLE component (
  id                   uuid PRIMARY KEY,
  spec_id              uuid NOT NULL REFERENCES arch_spec(id),
  ordinal              integer NOT NULL,
  kind                 text NOT NULL,
  name                 text NOT NULL,
  input_signature      text[] NOT NULL,
  output_signature     text[] NOT NULL,
  config               jsonb NOT NULL DEFAULT '{}',
  is_principle_carrier boolean NOT NULL DEFAULT false,
  UNIQUE (spec_id, ordinal)
);

CREATE TABLE principle_link (
  component_id uuid NOT NULL REFERENCES component(id),
  principle_id uuid NOT NULL REFERENCES principle(id),
  PRIMARY KEY (component_id, principle_id)
);

-- ── runs ───────────────────────────────────────────────────────────────
CREATE TABLE experiment_run (             -- append-only
  id                          uuid PRIMARY KEY,
  study_id                    uuid NOT NULL REFERENCES study(id),
  spec_id                     uuid NOT NULL REFERENCES arch_spec(id),
  stage                       text NOT NULL,
  task_name                   text NOT NULL,
  seed                        integer NOT NULL,
  data_seed                   integer NOT NULL,
  learning_rate               double precision NOT NULL,
  metrics                     jsonb NOT NULL,
  per_difficulty              jsonb NOT NULL,
  history                     jsonb NOT NULL,
  params                      bigint NOT NULL,
  train_flops_per_step        bigint NOT NULL,
  train_flops_total           bigint NOT NULL,
  inference_flops_per_example bigint NOT NULL,
  wall_time_s                 double precision NOT NULL,
  diverged                    boolean NOT NULL,
  divergence_reason           text NOT NULL DEFAULT '',
  per_item_uri                text,       -- object storage; too large for a row
  environment                 jsonb NOT NULL,
  code_commit                 text NOT NULL,
  created_at                  timestamptz NOT NULL DEFAULT now(),
  UNIQUE (study_id, stage, spec_id, task_name, seed, learning_rate)
);

CREATE INDEX ON experiment_run (study_id, stage, task_name);

CREATE TABLE analysis (
  id             uuid PRIMARY KEY,
  study_id       uuid NOT NULL REFERENCES study(id),
  family         text NOT NULL,          -- 'confirmatory' | 'attribution'
  comparisons    jsonb NOT NULL,
  correction     text NOT NULL,
  verdict        text NOT NULL,
  created_at     timestamptz NOT NULL DEFAULT now()
);
```

## 4. File-backed model (implemented)

| Entity | Location | Format |
|---|---|---|
| principle | `foundry/principles/library/FP-*.json` | one JSON object per record |
| seal | `foundry/principles/seal.json` | hashes + codename map |
| preregistration | `docs/PREREGISTRATION.md` | markdown, hashed into the seal |
| arch_spec | generated by `build_study_specs()` | `ArchSpec.to_dict()` |
| experiment_run | `results/{stage}_{shard}.jsonl` | one JSON object per line, append-only |
| per-item outputs | `results/{stage}_{shard}_items.npz` | `uint8` array per (job, split) |
| analysis | `results/analysis.json` + `docs/RESULTS.md` | JSON + report |

Append-only JSONL is a deliberate choice, not a placeholder: a worker killed
mid-stage leaves a valid, usable file, and re-running the stage skips completed
jobs by `job_key` rather than redoing or duplicating them.

## 5. Access control

| Role | Corpus | Principles | Provenance before reveal | Specs / runs |
|---|---|---|---|---|
| textual_scholar | read/write | read/write | yes | read |
| researcher | **none** | `blind_view()` only | **no** | read/write |
| reviewer | read | read + `review_event` | yes | read |
| maintainer | read/write | read/write | yes | read/write |
| viewer | none | public records | no | read (public studies) |

The `researcher` role's corpus blindness is the bias-reduction protocol
expressed as a permission, which is why it belongs in the data model rather than
in a process document.
