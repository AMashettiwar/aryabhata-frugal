"""Export every run record to JSONL + CSV with all recorded fields.

Fields the requester asked for that this runner never recorded are emitted as
empty and listed in results/field_availability.json rather than silently
omitted or back-filled with a guess.
"""
from __future__ import annotations
import csv, glob, hashlib, json
from pathlib import Path
import torch
from foundry.experiments.study import StudyConfig, build_task

cfg = StudyConfig()

# Dataset-split hashes are recomputed from the study's data seed. They were not
# stored per run, but the generators are deterministic, so the hash is
# verifiable rather than asserted.
split_hashes = {}
for task in ("nested_reduction", "path_planning"):
    bench, splits = build_task(task, cfg)
    for name, sp in splits.items():
        h = hashlib.sha256()
        h.update(sp.x.numpy().tobytes()); h.update(sp.y.numpy().tobytes())
        split_hashes[f"{task}|{name}"] = h.hexdigest()
json.dump(split_hashes, open("results/dataset_split_hashes.json","w"), indent=2)

recs = []
for f in sorted(glob.glob("results/*_*.jsonl")):
    if "items" in f or "all_runs" in f: continue
    with open(f) as fh:
        recs += [json.loads(l) for l in fh if l.strip()]

metric_keys = sorted({k for r in recs for k in r["metrics"]})
BASE = ["stage","task_name","spec_name","spec_hash","seed","data_seed","lr",
        "optimizer","weight_decay","betas","grad_clip","warmup_frac",
        "train_steps","batch_size","training_examples_drawn","train_split_size",
        "params","train_flops_per_step","train_flops_total",
        "inference_flops_per_example","wall_time_s","peak_memory_bytes",
        "checkpoint_sha256","dataset_split_hashes","completion_status",
        "failure_message","torch_version","python_version"]
rows = []
for r in recs:
    c = r.get("config", {})
    task = r["task_name"]
    tkey = "nested_reduction" if "nested" in task else "path_planning"
    rows.append({
        "stage": r.get("stage",""), "task_name": task,
        "spec_name": r["spec_name"], "spec_hash": r["spec_hash"],
        "seed": r["seed"], "data_seed": r["data_seed"], "lr": r.get("lr", c.get("lr")),
        "optimizer": "AdamW", "weight_decay": c.get("weight_decay"),
        "betas": "(0.9, 0.95)", "grad_clip": c.get("grad_clip"),
        "warmup_frac": c.get("warmup_frac"),
        "train_steps": c.get("steps"), "batch_size": c.get("batch_size"),
        "training_examples_drawn": (c.get("steps") or 0) * (c.get("batch_size") or 0),
        "train_split_size": cfg.split_sizes["train"],
        "params": r["params"],
        "train_flops_per_step": r["train_flops_per_step"],
        "train_flops_total": r["train_flops_total"],
        "inference_flops_per_example": r["inference_flops_per_example"],
        "wall_time_s": round(r["wall_time_s"], 2),
        "peak_memory_bytes": "",          # NOT RECORDED
        "checkpoint_sha256": "",          # NOT RECORDED (checkpoints not persisted)
        "dataset_split_hashes": json.dumps(
            {k.split("|")[1]: v[:16] for k, v in split_hashes.items()
             if k.startswith(tkey)}),
        "completion_status": "diverged" if r["diverged"] else "completed",
        "failure_message": r.get("divergence_reason",""),
        "torch_version": r.get("environment",{}).get("torch",""),
        "python_version": r.get("environment",{}).get("python",""),
        **{f"metric.{k}": r["metrics"].get(k, "") for k in metric_keys},
    })

with open("results/all_runs.jsonl","w") as fh:
    for row in rows: fh.write(json.dumps(row)+"\n")
cols = BASE + [f"metric.{k}" for k in metric_keys]
with open("results/all_runs.csv","w",newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)

json.dump({
  "recorded": [c for c in cols if c not in ("peak_memory_bytes","checkpoint_sha256")],
  "requested_but_NOT_recorded": {
    "peak_memory_bytes": "The runner never instrumented peak RSS or torch memory. "
                         "Not recoverable from existing artifacts; would require re-running.",
    "checkpoint_sha256": "Best-validation weights are held in memory and discarded "
                         "at process exit; no checkpoint file is written, so no hash exists.",
  },
  "recomputed_not_stored": {
    "dataset_split_hashes": "Recomputed deterministically from data_seed=%d via "
                            "build_task(); verifiable by re-running this script." % cfg.data_seed,
  },
  "n_rows": len(rows), "n_metric_columns": len(metric_keys),
}, open("results/field_availability.json","w"), indent=2)

print(f"exported {len(rows)} run records -> results/all_runs.jsonl, results/all_runs.csv")
print(f"columns: {len(cols)} ({len(metric_keys)} metric columns)")
print(f"\nby stage/spec:")
from collections import Counter
c = Counter((r['stage'], r['spec_name']) for r in rows)
for (st, sp), n in sorted(c.items()):
    print(f"  {st:<10} {sp:<38} {n}")
