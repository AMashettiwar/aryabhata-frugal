# aryabhata-frugal

Two things live in this repository.

**`aryabhata_frugal`** — lightweight interpretable math approximations for edge
AI, inspired by Aryabhata's *Aryabhatiya* (499 CE).

**`foundry`** — the Formal Architecture Foundry: a research platform for turning
formally specified structural principles into executable architectures and
running preregistered, matched-budget, ablation-backed comparisons against
contemporary baselines.

---

## aryabhata-frugal

```bash
pip install aryabhata-frugal
```

```python
from aryabhata_frugal import AryabhataSine, EpicyclicForecaster, sqrt

s = AryabhataSine()
print(s.sin(45))   # 0.70710678

model = EpicyclicForecaster(n_cycles=3)
model.fit(my_time_series)
print(model.explain())
```

---

## Formal Architecture Foundry

```bash
pip install -e ".[foundry]"      # adds torch + scipy
```

A research operating system for one repeatable workflow: take a **formally
specified structural principle**, turn it into an **executable architecture**,
compare it against **matched baselines** under a **preregistered protocol**, and
determine whether any gain is **caused by the principle** rather than by extra
parameters, compute, tuning or luck.

The platform was built around a study drawing candidate structures from selected
Vedic and Tantric textual traditions. That provenance is one deliberately
quarantined input path. **Nothing below `foundry.principles` imports it** — the
spec format, budget matcher, seeded runner, ablation matrix, statistics and
reproducibility export are useful to a researcher who never opens the corpus.

### What it does not claim

Not that historical texts anticipated, described or predicted machine learning.
Not that any architecture is validated by its provenance. A principle can
*motivate* a design; only experiments can support it. Mathematical models here
are contemporary constructions inspired by selected structural readings, and
every architecture must stand on its own as a computational contribution.

### Quick tour

```bash
python -m foundry.cli principles list          # the registry, with review status
python -m foundry.cli principles blind         # what the Architecture Team sees
python -m foundry.cli principles check         # is the preregistration seal intact?
python -m foundry.cli specs                    # architectures, roles, controls
python -m foundry.cli budget                   # measured params and FLOPs per spec

python -m foundry.cli run --stage tune  --shard 0 --n-shards 4
python -m foundry.cli run --stage main  --shard 0 --n-shards 4
python -m foundry.cli analyse
python -m foundry.cli repro out/repro_package
```

### Layout

| Module | Responsibility |
|---|---|
| `foundry.principles` | 14-field principle schema, falsifiability validation, registry, bias-blind boundary, preregistration seal |
| `foundry.archspec` | declarative specs, typed composition checks, measured budget accounting, matched-baseline generator |
| `foundry.models` | RHSN proposal + transformer / selective-SSM / memory-augmented / all-MLP baselines |
| `foundry.benchmarks` | task generators with declared out-of-distribution splits and confound reports |
| `foundry.experiments` | seeded, sharded, resumable runner; analysis driver |
| `foundry.stats` | Welch, Mann–Whitney, bootstrap CIs, Cohen's *d*, Cliff's δ, Holm correction |
| `foundry.repro` | reproducibility package export |

### What makes it a protocol rather than a script

- **Falsifiability is validated, not requested.** A principle whose prediction
  has no metric, direction, comparison target and minimum effect is rejected at
  load time.
- **The bias blind is machine-checked.** Fields that cross to the Architecture
  Team are scanned for provenance vocabulary; a hit fails validation. Provenance
  unseals only after a preregistration is committed, and the seal detects
  post-hoc edits to it.
- **Budgets are measured, not asserted.** Parameters and FLOPs come from the
  compiled module, baseline widths are *searched*, and the search rounds in the
  baseline's favour.
- **Ablations are flags on one implementation**, so a variant differs in exactly
  the component it names.
- **Success is evaluated mechanically** against preregistered thresholds —
  corrected p, CI, absolute effect, effect size, seed count, replication, budget
  gate, ablation support — and a p-value alone never suffices.
- **Failures are reported.** Divergent runs, excluded seeds, unmatched budgets
  and broken seals go into the record and the reproducibility package.

### Documents

| | |
|---|---|
| [PRD](docs/PRD.md) | product requirements, users, definition of done, business model |
| [Scientific protocol](docs/SCIENTIFIC_PROTOCOL.md) | binding rules for any study on the platform |
| [Principle schema](docs/PRINCIPLE_SCHEMA.md) | the 14 fields, rejection rules, the blind, sealing |
| [Data model](docs/DATA_MODEL.md) | file-backed (built) and relational (specified) schemas |
| [System architecture](docs/SYSTEM_ARCHITECTURE.md) | six units, plugin seams, failure handling |
| [NR-10 benchmark](docs/BENCHMARK_NR10.md) | the primary synthetic reasoning task |
| [RHSN](docs/ARCH_RHSN.md) | the proposed architecture and its ablation matrix |
| [Baselines](docs/ARCH_BASELINES.md) | matched transformers, SSM, memory, neutral MLP |
| [Statistical analysis plan](docs/STATISTICAL_ANALYSIS_PLAN.md) | tests, corrections, attribution grading |
| [Preregistration](docs/PREREGISTRATION.md) | **frozen** before the study ran; hashed into the seal |
| [Roadmap](docs/ROADMAP.md) | twelve weeks, phases 1–4 |
| [Results](docs/RESULTS.md) | what the study actually found |

## License
MIT © Ankith Mashettiwar
