# Twelve-Week Roadmap (v2)

Supersedes `docs/ROADMAP.md`. Rewritten after FAF-2026-01 closed inconclusive.

Status: **[done]** shipped and verifiable · **[next]** specified, not built ·
**[blocked]** cannot proceed in this environment.

## Weeks 1–2 — Recovery and repair **[done]**

| Deliverable | Status |
|---|---|
| FAF-2026-01 frozen read-only, 167 files, inventory + hashes, false-approval history preserved | done |
| Protocol-deviation record for the closed study (8 deviations, 2 fatal) | done |
| Type checker clean (30 → 0), linter configured and clean (573 → 0) | done |
| Memory, checkpoint, hash, optimiser, scheduler, hardware, FLOP-methodology instrumentation | done |
| Immutable hash-sealed records; analysis admits only verified records | done |
| Protocol-deviation registry; 11-input study freeze with drift detection | done |
| Quality gate; 308 tests | done |

**Exit criterion (met):** `scripts/quality_gate.py` exits 0.

## Week 3 — Track separation and prior art **[done]**

| Deliverable | Status |
|---|---|
| `ScholarlyReview` with all required reviewer fields; AI and self-review refused | done |
| All ten records demoted to `draft`; blind exposes zero | done |
| Track B neutral catalogue, structurally independent of Track A | done |
| Prior-art matrix — recursion and halting recorded as **not novel** | done |
| Blind-boundary threat model — 12 threats, 2 uncontrolled and named | done |

## Week 4 — Unblock an external benchmark **[next]**

| Deliverable | Blocking? |
|---|---|
| Shared autoregressive decoder head (same decoder for every architecture) | **yes — gates every external reasoning claim** |
| Teacher forcing in training; greedy decode at eval; exact-match scoring | yes |
| SCAN baseline reproduction check as a test: ceiling on simple split, floor on length split | yes |
| Set `ScanLengthSplit.runnable = True` only once that test passes | yes |

Without this week, FAF-2026-02 can say nothing about reasoning in general. The
adapter, licence, pins and split verification are already done; only the model
side is missing.

## Weeks 5–6 — Pilot and preregistration **[next]**

| Deliverable |
|---|
| Pilot per `docs/FAF-2026-02/PILOT_PROTOCOL.md`: 3 seeds, `val_id` only, `exploratory/` namespace, disjoint data seeds |
| Power analysis fixing the seed count — **binding**; if unaffordable, raise the minimum effect or do not run |
| Blind access log (threat T9) |
| Spec-name leak check extended over `ArchSpec.name` and `description` (threat T10) |
| Freeze the preregistration; record all 11 hashes |

**Exit criterion:** all seven gates in the draft preregistration §14 pass. Six
are currently unmet.

## Weeks 7–9 — Confirmatory execution **[next]**

| Deliverable |
|---|
| Full matrix: proposal, 3 matched comparators, 3 baselines, 6 ablations, 2 structural controls |
| NR-10 primary, GPP-12 replication, SCAN if week 4 landed |
| **No test-split analysis until the matrix is complete or the stopping rule fires** |
| Full attribution battery (8 interventions) for any surviving hypothesis |
| Mechanical outcome selection: A / B / C / D / E |

The single most important scheduling decision: weeks 7–9 are three weeks for
what FAF-2026-01 attempted in three hours. The previous study failed on compute
budget, not on method.

## Weeks 10–11 — Second task family and scale check **[next]**

| Deliverable |
|---|
| CLRS-30 adapter (JAX dependency, torch bridge) for the planning track |
| Scale step on real accelerators: ~10–50M parameters, re-running the week 7–9 comparison |
| Explicit test of whether the small-scale conclusion survives scale |

## Week 12 — Publication and reproducibility **[next]**

| Deliverable |
|---|
| Reproducibility package: commit, lockfile, dataset hashes, configs, seeds, logs, checkpoints + hashes, analysis, model card, limitations |
| External timestamp of the freeze — **[blocked]** |
| Public report including null results |
| Registry updated: every operator marked supported / not supported at tested scale / untested |

## Blocked in this environment

| Item | Reason |
|---|---|
| External timestamp / remote publication | `git push` and the GitHub API both return HTTP 403 |
| Independent scholarly review | no qualified human reviewer available; **this is why FAF-2026-02 is Track B only** |
| Long-range / memory benchmarks | LRA, bAbI, HuggingFace and Zenodo all unreachable |
| GPU scale step | CPU-only container |

None of these is worked around. Each is stated, and the claims that depend on
them are withheld.

## Explicitly not on this roadmap

- Billion-parameter training.
- Any milestone whose success is defined as confirming the textual hypothesis.
  A null result completes week 12 exactly as well as a positive one.
- Billing, before the hosted workflow works end to end.

## Risk register

| Risk | Mitigation |
|---|---|
| Compute budget defeats the study again | Power analysis is binding before week 7; an unaffordable study is not started |
| Hierarchy turns out to add nothing over flat recursion | That is H2, preregistered, and a negative answer is a reportable finding that withdraws the claim |
| Single operator holds both blind roles | Uncontrolled (threat T8). Sidestepped by running Track B, where there is no provenance to be blind to |
| Results are synthetic-only | Preregistered scope-limit clause forbids generalising past NR-10 and GPP-12 |
| The platform is mistaken for the finding | Outcome rules forbid converting a working platform into scientific validation |
