"""Formal Architecture Foundry — a research operating system for turning
formally specified structural principles into executable architectures and
reproducible comparative experiments.

The package is organised as six independent layers, mirroring the deployment
separation described in ``docs/SYSTEM_ARCHITECTURE.md``:

    foundry.principles   formal principle schema, registry, bias-blind boundary
    foundry.archspec     typed architecture specifications, estimators, compiler
    foundry.models       PyTorch implementations of proposals and baselines
    foundry.benchmarks   task generators with held-out complexity splits
    foundry.experiments  seeded runner, budget accounting, ablation matrix
    foundry.stats        significance testing, effect sizes, corrections
    foundry.repro        reproducibility package export

Nothing below ``foundry.principles`` imports from it: the architecture and
experiment layers are usable with no textual material at all.
"""

__version__ = "0.1.0"
