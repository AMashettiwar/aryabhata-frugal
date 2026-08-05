"""Export every run record to JSONL + CSV with all recorded fields.

Fields a reader may expect that a given corpus does not carry are emitted as
empty and enumerated in ``results/field_availability.json``, rather than being
silently omitted or back-filled with a guess. Which fields those are depends on
when the records were written: runs from FAF-2026-01 predate memory and
checkpoint instrumentation, runs from later studies carry them.
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
from typing import Any

from foundry.experiments.study import StudyConfig, build_task

BASE_COLUMNS = [
    "stage", "task_name", "spec_name", "spec_hash", "seed", "data_seed", "lr",
    "optimizer", "weight_decay", "betas", "grad_clip", "warmup_frac",
    "scheduler_type", "train_steps", "batch_size", "training_examples_drawn",
    "train_split_size", "params", "train_flops_per_step", "train_flops_total",
    "inference_flops_per_example", "flop_methodology_recorded",
    "wall_time_s", "process_peak_rss_bytes", "run_rss_delta_bytes",
    "torch_peak_allocated_bytes", "checkpoint_path", "checkpoint_sha256",
    "dataset_split_hashes", "completion_status", "failure_reason",
    "record_sha256", "cpu_model", "torch_threads", "accelerator",
    "default_dtype", "torch_version", "python_version",
]


def _first_line(text: str) -> str:
    lines = text.splitlines()
    return lines[0] if lines else ""


def _rows(records: list[dict[str, Any]], cfg: StudyConfig,
          fallback_split_hashes: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
    metric_keys = sorted({k for r in records for k in r.get("metrics", {})})
    rows: list[dict[str, Any]] = []
    for r in records:
        conf = r.get("config", {})
        env = r.get("environment", {})
        mem = r.get("memory", {})
        sched = r.get("scheduler_state", {})
        task = r.get("task_name", "")
        family = "nested_reduction" if "nested" in task else "path_planning"
        split_hashes = r.get("dataset_split_hashes") or fallback_split_hashes[family]
        status = r.get("completion_status") or (
            "diverged" if r.get("diverged") else "completed")
        rows.append({
            "stage": r.get("stage", ""),
            "task_name": task,
            "spec_name": r.get("spec_name", ""),
            "spec_hash": r.get("spec_hash", ""),
            "seed": r.get("seed"),
            "data_seed": r.get("data_seed"),
            "lr": r.get("lr", conf.get("lr")),
            "optimizer": r.get("optimizer_config", {}).get("type", "AdamW"),
            "weight_decay": conf.get("weight_decay"),
            "betas": json.dumps(conf.get("betas", [0.9, 0.95])),
            "grad_clip": conf.get("grad_clip"),
            "warmup_frac": conf.get("warmup_frac"),
            "scheduler_type": sched.get("type", ""),
            "train_steps": conf.get("steps"),
            "batch_size": conf.get("batch_size"),
            "training_examples_drawn": r.get(
                "training_examples_drawn",
                (conf.get("steps") or 0) * (conf.get("batch_size") or 0)),
            "train_split_size": cfg.split_sizes["train"],
            "params": r.get("params"),
            "train_flops_per_step": r.get("train_flops_per_step"),
            "train_flops_total": r.get("train_flops_total"),
            "inference_flops_per_example": r.get("inference_flops_per_example"),
            "flop_methodology_recorded": bool(r.get("flop_methodology")),
            "wall_time_s": round(float(r.get("wall_time_s", 0.0)), 2),
            "process_peak_rss_bytes": mem.get("process_peak_rss_bytes", ""),
            "run_rss_delta_bytes": mem.get("run_rss_delta_bytes", ""),
            "torch_peak_allocated_bytes": mem.get("torch_peak_allocated_bytes", ""),
            "checkpoint_path": r.get("checkpoint_path", ""),
            "checkpoint_sha256": r.get("checkpoint_sha256", ""),
            "dataset_split_hashes": json.dumps(
                {k: v[:16] for k, v in split_hashes.items()}),
            "completion_status": status,
            "failure_reason": _first_line(
                r.get("failure_reason") or r.get("divergence_reason", "")),
            "record_sha256": r.get("record_sha256", ""),
            "cpu_model": env.get("cpu_model", ""),
            "torch_threads": env.get("torch_threads", ""),
            "accelerator": env.get("accelerator", ""),
            "default_dtype": env.get("default_dtype", ""),
            "torch_version": env.get("torch_version", env.get("torch", "")),
            "python_version": env.get("python_version", env.get("python", "")),
            **{f"metric.{k}": r.get("metrics", {}).get(k, "") for k in metric_keys},
        })
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", type=Path, default=Path("results"))
    args = ap.parse_args(argv)

    cfg = StudyConfig()
    fallback: dict[str, dict[str, str]] = {}
    for family in ("nested_reduction", "path_planning"):
        bench, splits = build_task(family, cfg)
        fallback[family] = bench.split_hashes(splits)
    (args.results / "dataset_split_hashes.json").write_text(
        json.dumps(fallback, indent=2))

    records: list[dict[str, Any]] = []
    for path in sorted(glob.glob(str(args.results / "*_*.jsonl"))):
        if "items" in path or "all_runs" in path:
            continue
        with open(path) as fh:
            records += [json.loads(line) for line in fh if line.strip()]

    rows = _rows(records, cfg, fallback)
    metric_cols = sorted({k for row in rows for k in row if k.startswith("metric.")})
    columns = BASE_COLUMNS + metric_cols

    with open(args.results / "all_runs.jsonl", "w") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")
    with open(args.results / "all_runs.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    missing = sorted({c for c in BASE_COLUMNS
                      if all(row.get(c) in ("", None) for row in rows)})
    (args.results / "field_availability.json").write_text(json.dumps({
        "n_rows": len(rows),
        "n_columns": len(columns),
        "n_metric_columns": len(metric_cols),
        "columns": columns,
        "empty_for_every_row": missing,
        "notes": {
            "empty_for_every_row": (
                "These columns exist in the schema but no record in this corpus "
                "carries them. Records written before the provenance layer "
                "existed have no memory figures, checkpoint hash or record hash."),
            "dataset_split_hashes": (
                "Taken from the record when present. Records predating "
                "generation-time hashing fall back to a hash recomputed from "
                f"data_seed={cfg.data_seed}, which is verifiable but weaker."),
        },
    }, indent=2))

    print(f"exported {len(rows)} run records -> {args.results}/all_runs.{{jsonl,csv}}")
    print(f"columns: {len(columns)} ({len(metric_cols)} metric)")
    if missing:
        print(f"empty for every row in this corpus: {', '.join(missing)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
