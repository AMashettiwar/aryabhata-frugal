# External-Benchmark Integration Plan

FAF-2026-01 ran only benchmarks this repository authored, so nothing it found
could extend past those two synthetic tasks. This plan adds established
benchmarks and states honestly which are obtainable here.

## 1. Network reality in this environment

Measured, not assumed:

| Host | Status |
|---|---|
| `raw.githubusercontent.com` | **reachable** (verified: downloaded SCAN, 16 990 + 3 920 examples) |
| PyPI / `files.pythonhosted.org` | **reachable** |
| `huggingface.co` | unreachable |
| `zenodo.org` | unreachable |
| `storage.googleapis.com` | unreachable |
| `github.com` (API, HTML) | blocked; `raw.` subdomain works |

This determines everything below: GitHub-hosted datasets are integrable now;
HuggingFace-, Zenodo- and GCS-hosted ones are not, in this environment.

## 2. Required adapter metadata

Enforced by `ExternalBenchmarkAdapter.metadata_complete()`; an adapter missing
any field cannot be used in a study.

- dataset source and **version pinned by content SHA-256** — a URL is not a
  version; upstream files move
- licensing information and whether redistribution is permitted
- split definition, taken from the original publication, never re-derived
- contamination considerations
- the evaluation metric the original work used
- a **baseline reproduction check**: a published qualitative result the adapter
  must reproduce before any number from it is trusted
- dataset hash over all pinned files

## 3. Status

### Implemented and verified: SCAN length split — compositional reasoning

`foundry/benchmarks/external.py::ScanLengthSplit`

| | |
|---|---|
| Citation | Lake & Baroni (2018), ICML |
| Licence | BSD 3-Clause (CommAI-env, Facebook Inc.), redistribution permitted |
| Version | `brendenlake/SCAN @ master`, three files pinned by SHA-256 |
| Split | the authors' published length split, verbatim |
| Metric | exact-match sequence accuracy |
| Dataset hash | `fa0e246401fdbd55…` |

Verified on load against the published description:

```
n_train                        16990
n_test                          3920
max_train_action_len              22
min_test_action_len               24   (strictly greater — disjoint)
train_command_overlap_in_test      0
```

**Contamination.** SCAN has been public since 2018 and appears in pretraining
corpora. Irrelevant here: every model is trained from random initialisation on
this data alone, so there is no channel by which the test split could have been
seen. The live risk is train/test overlap *within* the split, which the adapter
checks and which is zero.

**Baseline reproduction check.** Before any comparison is trusted, a standard
seq2seq baseline must show the published pattern: near-ceiling on the simple
split, near-floor (published figures under ~20% exact match) on the length
split. A baseline that succeeds on the length split indicates a bug, not a
finding.

**Blocked.** `runnable: False`. SCAN is sequence-to-sequence; the model suite
has a classification readout only. Required work:

1. A shared autoregressive decoder head — same decoder for every architecture,
   so the comparison stays about the encoder.
2. Teacher forcing in training, greedy decoding at evaluation.
3. Exact-match scoring with per-token accuracy reported alongside.
4. The baseline reproduction check above, as a test.

Until that exists, reporting a SCAN number would mean reporting a distorted
variant under SCAN's name.

### Planned: long-range / memory track

| Candidate | Host | Obtainable here | Note |
|---|---|---|---|
| **LRA ListOps** | GCS | **no** | canonical long-range compositional task |
| ListOps (Nangia & Bowman 2018) generator | GitHub | **yes** | generator, not the LRA split — a *generated* dataset is not the published benchmark and must be labelled as such |
| **bAbI** | Facebook AI | **no** | |
| **Long Range Arena** (full) | GCS | **no** | |

**Honest position:** no established long-range/memory benchmark is obtainable in
this environment. The memory track therefore cannot be claimed. Implementing the
ListOps *generator* would produce a task resembling a published benchmark
without being it, and would be reported as a synthetic task, not as ListOps.

### Planned: planning / neural algorithmic reasoning

| Candidate | Host | Obtainable here | Note |
|---|---|---|---|
| **CLRS-30** | pip (`dm-clrs`) | **partially** — package installs; requires JAX | the closest fit; needs a JAX dependency and a torch adapter |
| PCFG SET | GitHub | likely | compositional generalisation |
| COGS | GitHub | likely | semantic-parsing generalisation |

CLRS is the right target for the planning track: it is an established neural
algorithmic reasoning benchmark with published baselines and per-algorithm
out-of-distribution size generalisation, which is the same axis GPP-12 probes
synthetically.

### Not planned: continual learning

Per the instruction, continual learning is added **only after** a
continual-learning architecture and evaluation protocol genuinely exist. Neither
does. No continual-learning benchmark is integrated and no continual-learning
claim is available.

## 4. Rule on claims

> Do not claim general improvements in reasoning, memory, planning or continual
> learning unless the corresponding established benchmark was actually run.

Current entitlement:

| Track | Established benchmark run? | Claim permitted |
|---|---|---|
| Reasoning | **no** (SCAN integrated, not runnable) | none |
| Memory | **no** (none obtainable) | none |
| Planning | **no** (CLRS not adapted) | none |
| Continual learning | **no** (nothing implemented) | none |

NR-10 and GPP-12 remain in the suite for **mechanistic diagnosis only**. They
are well-controlled — GPP-12 removes the length confound entirely by holding
token count constant — and that makes them good instruments for asking *why* an
architecture behaves as it does. It does not make them evidence about reasoning
or planning in general, and FAF-2026-02's preregistration says so in its
conclusion-scope clause.

## 5. Order of work

1. Shared seq2seq decoder head → unblocks SCAN. **Prerequisite for any external
   reasoning claim.**
2. Baseline reproduction check for SCAN, as a test.
3. CLRS adapter (JAX dependency, torch bridge) → unblocks the planning track.
4. Re-examine long-range hosting; if unreachable, state the memory track as
   permanently out of scope for this environment rather than substituting a
   look-alike.
