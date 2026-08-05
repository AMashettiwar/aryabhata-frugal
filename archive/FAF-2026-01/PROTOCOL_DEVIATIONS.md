# FAF-2026-01 — Known Protocol Deviations

Every item here is a deviation from the study's own preregistered protocol.
They are recorded because the study is closed as inconclusive, and a closed
study's deviations are part of its result.

## D1 — Confirmatory stage not executed (fatal)
The preregistration required 8 seeds x 15 architectures on NR-10, 5 seeds on
GPP-12, and a 4-point strength sweep. Delivered: 4 of 120 confirmatory runs,
0 of 40 replication runs, 0 of 20 sweep runs. No confirmatory statistic was
computable. Cause: compute budget exhausted; workers stopped to freeze a
verifiable state.

## D2 — No qualified independent scholarly review (fatal for Track A claims)
All ten principle records were authored by an Anthropic model and initially
carried review_status values (approved / under_review / challenged) that no
human scholar had granted. No Sanskritist, historian of mathematics, or
textual scholar reviewed any record at any point.

## D3 — Unreviewed material crossed the bias blind
Because records were self-marked approved, `blind_view(only_approved=True)`
exposed eight schemas to the architecture stage. Under the protocol's own rule
that only approved records cross the blind, nothing should have crossed. The
architecture under test was therefore designed against unreviewed material.

## D4 — Registry edited after sealing
The false approval statuses were corrected after the preregistration seal was
created. `check_seal()` correctly reports `valid: false`. Any result from this
study is exploratory regardless of the other deviations.

## D5 — No external benchmark
Only repository-authored synthetic generators (NR-10, GPP-12) were used. No
established public benchmark was run, so no claim about reasoning, memory,
planning or continual learning in general is supported.

## D6 — No external timestamp
`git push` and the GitHub API both return HTTP 403 in this environment. The
history exists locally only and has no independent attestation of its date.

## D7 — Incomplete run instrumentation
Peak memory and checkpoint hashes were never recorded; dataset-split hashes
were recomputed after the fact rather than stored at generation time. The runs
are therefore not fully self-verifying.

## D8 — Pilot informed a co-primary hypothesis
Disclosed in the preregistration at the time: a feasibility pilot on a
throwaway data seed suggested the flat recurrent variant might outperform the
proposal, and hypothesis H2 was added partly for that reason. Disclosed, but
still a pilot-informed hypothesis.
