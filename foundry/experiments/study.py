"""The preregistered study: job definition, sharded execution, result storage.

Stages, in the order the protocol requires them to run:

``tune``       equal hyper-parameter budget for every architecture, selected on
               in-distribution validation only, on seeds disjoint from the final
               ones. Run first so no architecture is tuned against results.
``main``       the primary seeded comparison on the primary benchmark.
``replicate``  the same comparison in a second task family.
``sweep``      principle-strength sweep over the number of applied steps.

Each stage is a flat list of jobs, so a stage can be sharded across processes
with ``--shard i --n-shards k`` and the shards' outputs concatenated. Sharding
does not change any result: a job's seed and data seed are properties of the
job, not of the worker that happens to run it.
"""
from __future__ import annotations

__all__ = ["StudyConfig", "build_task", "load_results", "make_jobs", "run_jobs"]

import argparse
import json
import time
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import torch

import foundry.models  # noqa: F401  (registers architecture kinds)
from foundry.archspec.library import build_study_specs, principle_sweep_specs
from foundry.archspec.spec import ArchSpec
from foundry.benchmarks.base import Benchmark
from foundry.benchmarks.nested_reduction import NestedReduction
from foundry.benchmarks.path_planning import GraphPathPlanning
from foundry.experiments.runner import TrainConfig, run_experiment
from foundry.provenance.records import RecordStore

RESULTS_DIR = Path("results")

#: Architectures carried into the replication task. The full matrix is run on
#: the primary benchmark; replication covers the proposal, the two matched
#: transformers, the strongest non-transformer baselines and the three controls
#: that carry the attribution argument.
REPLICATION_SUBSET = (
    "rhsn",
    "transformer_param_matched",
    "transformer_flop_matched",
    "ssm",
    "universal_transformer_param_matched",
    "rhsn_no_recursion",
    "rhsn_random_segments",
    "rhsn_no_episode",
)


@dataclass
class StudyConfig:
    """Everything fixed before the study runs. Serialised into the seal."""

    data_seed: int = 17
    seeds: Sequence[int] = tuple(range(8))
    tuning_seeds: Sequence[int] = (900,)
    tuning_lrs: Sequence[float] = (7.5e-4, 1.5e-3, 3e-3)
    replication_seeds: Sequence[int] = tuple(range(5))
    sweep_seeds: Sequence[int] = tuple(range(4))
    sweep_steps: Sequence[int] = (1, 2, 3, 6, 8)
    train_steps: int = 1500
    batch_size: int = 32
    split_sizes: dict[str, int] = field(default_factory=lambda: {
        "train": 20000, "val_id": 1000, "test_id": 1500,
        "test_ood_deep": 1500, "test_ood_wide": 1500})
    planning_split_sizes: dict[str, int] = field(default_factory=lambda: {
        "train": 20000, "val_id": 1000, "test_id": 1500, "test_ood_far": 1500})
    max_seq_len: int = 40

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("seeds", "tuning_seeds", "tuning_lrs", "replication_seeds",
                  "sweep_seeds", "sweep_steps"):
            d[k] = list(d[k])
        return d


def build_task(name: str, cfg: StudyConfig) -> tuple[Benchmark, dict[str, Any]]:
    """Materialise a benchmark and its splits from the study's data seed."""
    if name == "nested_reduction":
        bench: Benchmark = NestedReduction(max_seq_len=cfg.max_seq_len)
        sizes = cfg.split_sizes
    elif name == "path_planning":
        bench = GraphPathPlanning()
        sizes = cfg.planning_split_sizes
    else:
        raise KeyError(f"unknown task {name!r}")
    return bench, bench.build_all(sizes, data_seed=cfg.data_seed)


# ----------------------------------------------------------------------
@dataclass(frozen=True)
class Job:
    stage: str
    task: str
    spec_name: str
    seed: int
    lr: float

    def key(self) -> str:
        return f"{self.stage}|{self.task}|{self.spec_name}|{self.seed}|{self.lr:g}"


def make_jobs(stage: str, cfg: StudyConfig,
              selected_lr: dict[str, float] | None = None) -> list[Job]:
    """Enumerate every job in a stage, in a deterministic order."""
    nr_task = NestedReduction(max_seq_len=cfg.max_seq_len).meta
    specs, _ = build_study_specs(nr_task)

    fallback = sorted(cfg.tuning_lrs)[len(cfg.tuning_lrs) // 2]

    def lr_for(name: str) -> float:
        if selected_lr is None:
            raise ValueError(
                f"stage {stage!r} requires tuning results; run the tune stage "
                f"first and pass its selection")
        if name not in selected_lr:
            # Tuning did not cover this architecture. Fall back to the middle of
            # the declared grid rather than dropping it from the study — a
            # missing architecture is a silent change to the comparison set,
            # whereas an untuned one is visible and reportable. Which
            # architectures fell back is recorded by the analysis.
            print(f"warning: no tuned learning rate for {name!r}; falling back "
                  f"to {fallback:g}", flush=True)
            return fallback
        return selected_lr[name]

    jobs: list[Job] = []
    if stage == "tune":
        for name in specs:
            for lr in cfg.tuning_lrs:
                for seed in cfg.tuning_seeds:
                    jobs.append(Job(stage, "nested_reduction", name, seed, lr))
    elif stage == "main":
        for name in specs:
            for seed in cfg.seeds:
                jobs.append(Job(stage, "nested_reduction", name, seed, lr_for(name)))
    elif stage == "replicate":
        for name in REPLICATION_SUBSET:
            for seed in cfg.replication_seeds:
                jobs.append(Job(stage, "path_planning", name, seed, lr_for(name)))
    elif stage == "sweep":
        base = specs["rhsn"]
        for name in principle_sweep_specs(list(cfg.sweep_steps)):
            for seed in cfg.sweep_seeds:
                jobs.append(Job(stage, "nested_reduction", name, seed,
                                lr_for(base.name)))
    else:
        raise KeyError(f"unknown stage {stage!r}")
    return jobs


def _all_specs(cfg: StudyConfig) -> dict[str, ArchSpec]:
    nr_task = NestedReduction(max_seq_len=cfg.max_seq_len).meta
    specs, _ = build_study_specs(nr_task)
    specs.update(principle_sweep_specs(list(cfg.sweep_steps)))
    return specs


def run_jobs(jobs: Sequence[Job], cfg: StudyConfig, out_dir: Path,
             tag: str, threads: int = 1, verbose: bool = True) -> Path:
    """Run a list of jobs, appending each result as it completes.

    Results are appended one JSON line at a time and flushed, so a worker that
    dies partway through leaves a valid, usable file rather than nothing. Jobs
    already present in the output are skipped, making the stage resumable.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tag}.jsonl"
    items_path = out_dir / f"{tag}_items.npz"

    # Append-only, hash-sealed, resumable. Re-running a stage skips completed
    # jobs; appending a *different* record under an existing job key raises.
    store = RecordStore(out_path)
    done = store.completed_job_keys()

    specs = _all_specs(cfg)
    per_item_store: dict[str, np.ndarray] = {}
    if items_path.exists():
        with np.load(items_path) as z:
            per_item_store = {k: z[k] for k in z.files}

    cache: dict[str, tuple[Benchmark, dict[str, Any]]] = {}
    t_start = time.time()
    for i, job in enumerate(jobs):
        if job.key() in done:
            continue
        if job.task not in cache:
            cache[job.task] = build_task(job.task, cfg)
        bench, splits = cache[job.task]
        train_cfg = TrainConfig(
            steps=cfg.train_steps, batch_size=cfg.batch_size, lr=job.lr,
            eval_every=max(cfg.train_steps // 5, 1), threads=threads,
            checkpoint_dir=str(out_dir / "checkpoints"),
            intervention_split=("test_ood_deep" if job.task == "nested_reduction"
                                else "test_ood_far"))
        res = run_experiment(specs[job.spec_name], bench, splits, train_cfg,
                             seed=job.seed, data_seed=cfg.data_seed,
                             run_tag=job.key().replace("|", "__").replace("/", "_"))
        rec = res.to_dict()
        rec["job_key"] = job.key()
        rec["stage"] = job.stage
        rec["lr"] = job.lr
        store.append(rec)          # seals the record and fsyncs it
        for split_name, correct in res.per_item.items():
            per_item_store[f"{job.key()}|{split_name}"] = (
                correct.to(torch.uint8).numpy())
        # numpy's stub types savez_compressed's **kwargs as bool; the
        # runtime signature accepts arrays.
        np.savez_compressed(items_path, **per_item_store)  # type: ignore[arg-type]
        if verbose:
            acc = res.metrics.get("test_ood_deep_accuracy",
                                  res.metrics.get("test_ood_far_accuracy", float("nan")))
            el = time.time() - t_start
            print(f"[{tag}] {i+1}/{len(jobs)} {job.spec_name} seed={job.seed} "
                  f"lr={job.lr:g} "
                  f"id={res.metrics.get('test_id_accuracy', float('nan')):.3f} "
                  f"ood={acc:.3f} {res.wall_time_s:.0f}s elapsed={el/60:.1f}m "
                  f"[{res.completion_status}]"
                  + (f" {res.failure_reason.splitlines()[0]}"
                     if res.failure_reason else ""),
                  flush=True)
    return out_path


def load_results(paths: Iterable[Path]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for p in paths:
        if not Path(p).exists():
            continue
        with open(p) as fh:
            for line in fh:
                if line.strip():
                    out.append(json.loads(line))
    return out


def select_learning_rates(tune_records: Sequence[dict[str, Any]]) -> dict[str, float]:
    """Pick each architecture's learning rate by in-distribution validation.

    Selection never reads a test or out-of-distribution split. Divergent runs are
    excluded by the same rule for every architecture; an architecture whose every
    tuning run diverged keeps the middle learning rate rather than being dropped,
    so a fragile model appears in the results as a fragile model instead of
    disappearing from the comparison.
    """
    by_spec: dict[str, dict[float, list[float]]] = {}
    for r in tune_records:
        acc = 0.0 if r.get("diverged") else r["metrics"].get("best_val_id_accuracy", 0.0)
        by_spec.setdefault(r["spec_name"], {}).setdefault(r["lr"], []).append(acc)
    out: dict[str, float] = {}
    for spec, by_lr in by_spec.items():
        best = max(by_lr.items(), key=lambda kv: sum(kv[1]) / len(kv[1]))
        out[spec] = best[0] if best[1] and max(best[1]) > 0 else 1.5e-3
    return out


# ----------------------------------------------------------------------
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run a stage of the preregistered study")
    ap.add_argument("--stage", required=True,
                    choices=["tune", "main", "replicate", "sweep"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)

    cfg = StudyConfig()
    selected = None
    if args.stage != "tune":
        tune = load_results(sorted(args.out.glob("tune_*.jsonl")))
        if not tune:
            print("no tuning results found; run --stage tune first")
            return 1
        selected = select_learning_rates(tune)

    jobs = make_jobs(args.stage, cfg, selected)
    mine = [j for i, j in enumerate(jobs) if i % args.n_shards == args.shard]
    print(f"stage={args.stage} shard {args.shard}/{args.n_shards}: "
          f"{len(mine)}/{len(jobs)} jobs", flush=True)
    run_jobs(mine, cfg, args.out, tag=f"{args.stage}_{args.shard}",
             threads=args.threads)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
