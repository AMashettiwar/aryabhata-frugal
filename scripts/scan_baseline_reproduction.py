"""Baseline reproduction check for the SCAN pipeline.

Validates the *pipeline*, not an architecture. A standard transformer
encoder-decoder must show the published qualitative pattern:

* **simple split** — train on ``tasks_train_simple.txt``, evaluate on
  ``tasks_test_simple.txt``. Lake & Baroni report ~99% exact match for their
  best seq2seq here. A pipeline that cannot reach near-ceiling is broken.
* **length split** — train on ``tasks_train_length.txt``, evaluate on
  ``tasks_test_length.txt``. Published figures are under ~20% exact match. A
  pipeline that *succeeds* here has a bug, not a finding.

Both directions matter. Only checking the ceiling would pass a pipeline that
leaks test data; only checking the floor would pass a pipeline that cannot
learn at all.

Learning rates come from a small grid selected on validation exact match, with
validation carved from training data. No test split is consulted for selection.

Run: ``PYTHONPATH=. python3 scripts/scan_baseline_reproduction.py``
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

import foundry.models  # noqa: F401  (registers kinds)
from foundry.archspec.spec import ArchRole, ArchSpec
from foundry.benchmarks.scan import ScanSeq2Seq
from foundry.experiments.seq2seq_runner import Seq2SeqTrainConfig, run_seq2seq
from foundry.provenance.hashing import hash_json

#: Published reference points (Lake & Baroni 2018, "Generalization without
#: systematicity", ICML). Used as the qualitative target, not as a number to
#: match exactly — their models and budgets differ from these.
PUBLISHED = {
    "simple_split_best_seq2seq_exact_match": 0.99,
    "length_split_best_seq2seq_exact_match": 0.138,
    "length_split_typical_range": [0.0, 0.20],
}
CEILING_THRESHOLD = 0.90   # simple split must exceed this
FLOOR_THRESHOLD = 0.30     # length split must fall below this


def _baseline_spec(d_model: int, n_layers: int) -> ArchSpec:
    return ArchSpec(
        name="transformer_baseline", kind="transformer", role=ArchRole.BASELINE,
        dims={"d_model": d_model, "n_heads": 4, "n_layers": n_layers,
              "ff_mult": 4},
        description="Standard pre-LN transformer encoder + the shared decoder.")


def _run(spec, bench, splits, cfg, seed, tag, eval_splits):
    return run_seq2seq(spec, bench, splits, cfg, seed=seed,
                       data_seed=bench.data_seed, eval_splits=eval_splits,
                       run_tag=tag)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", type=Path,
                    default=Path("results/FAF-2026-02/baseline_reproduction.json"))
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    bench = ScanSeq2Seq()
    splits = bench.build_splits()
    integrity = bench.integrity_report(splits)
    spec = _baseline_spec(64, 3)
    t_start = time.time()

    report: dict[str, Any] = {
        "purpose": "pipeline validation only; never a study metric",
        "published_reference": PUBLISHED,
        "thresholds": {"simple_ceiling": CEILING_THRESHOLD,
                       "length_floor": FLOOR_THRESHOLD},
        "spec": spec.to_dict(),
        "dataset_integrity": integrity,
        "training_config": {},
        "lr_selection": {},
        "runs": [],
    }

    # ── learning-rate selection on validation only ─────────────────────
    grid = [1e-3, 3e-3]
    lr_scores = {}
    for lr in grid:
        cfg = Seq2SeqTrainConfig(steps=max(args.steps // 3, 500), lr=lr,
                                 threads=args.threads, save_checkpoints=False,
                                 eval_every=max(args.steps // 6, 250),
                                 checkpoint_dir="results/FAF-2026-02/checkpoints")
        res = _run(spec, bench, splits, cfg, seed=9000, tag=f"lrsel_{lr:g}",
                   eval_splits=["val_id"])
        lr_scores[lr] = res.metrics.get("best_val_id_exact_match", 0.0)
        print(f"  lr={lr:g}: val exact match {lr_scores[lr]:.4f}", flush=True)
    best_lr = max(lr_scores, key=lambda k: lr_scores[k])
    report["lr_selection"] = {
        "grid": grid, "selection_metric": "val_id exact match (from train data)",
        "scores": {str(k): v for k, v in lr_scores.items()},
        "selected": best_lr,
        "note": "no test split was consulted during selection",
    }
    print(f"selected lr = {best_lr:g}", flush=True)

    cfg = Seq2SeqTrainConfig(steps=args.steps, lr=best_lr, threads=args.threads,
                             eval_every=max(args.steps // 6, 250),
                             checkpoint_dir="results/FAF-2026-02/checkpoints")
    report["training_config"] = cfg.to_dict()

    # ── condition A: simple split, expect ceiling ──────────────────────
    simple_splits = {"train": splits["simple_train"], "val_id": splits["val_id"],
                     "simple_test": splits["simple_test"]}
    # Validation for the simple condition is carved from its own training data.
    n_val = 800
    simple_splits["val_id"] = type(splits["simple_train"])(
        name="val_id", src=splits["simple_train"].src[-n_val:],
        tgt_in=splits["simple_train"].tgt_in[-n_val:],
        tgt_out=splits["simple_train"].tgt_out[-n_val:],
        src_len=splits["simple_train"].src_len[-n_val:],
        tgt_len=splits["simple_train"].tgt_len[-n_val:],
        meta={"content_sha256": "carved_from_simple_train"})

    for seed in range(args.seeds):
        res = _run(spec, bench, simple_splits, cfg, seed=seed,
                   tag=f"simple_s{seed}", eval_splits=["simple_test"])
        report["runs"].append({
            "condition": "simple_split", "seed": seed,
            "status": res.completion_status,
            "exact_match": res.metrics.get("simple_test_exact_match_accuracy"),
            "token_accuracy": res.metrics.get("simple_test_token_accuracy"),
            "nontermination": res.metrics.get("simple_test_nontermination_rate"),
            "invalid_token": res.metrics.get("simple_test_invalid_token_rate"),
            "premature": res.metrics.get("simple_test_premature_termination_rate"),
            "history": res.history, "params": res.params,
            "train_flops_per_step": res.train_flops_per_step,
            "inference_flops_per_example": res.inference_flops_per_example,
            "checkpoint_sha256": res.checkpoint_sha256,
            "wall_time_s": res.wall_time_s,
            "peak_rss_bytes": res.memory.get("process_peak_rss_bytes"),
        })
        print(f"  simple seed {seed}: exact {report['runs'][-1]['exact_match']:.4f} "
              f"({res.wall_time_s:.0f}s)", flush=True)

    # ── condition B: length split, expect floor ────────────────────────
    length_splits = {k: splits[k] for k in ("train", "val_id", "test_ood_length")}
    for seed in range(args.seeds):
        res = _run(spec, bench, length_splits, cfg, seed=seed,
                   tag=f"length_s{seed}", eval_splits=["val_id", "test_ood_length"])
        report["runs"].append({
            "condition": "length_split", "seed": seed,
            "status": res.completion_status,
            "val_id_exact_match": res.metrics.get("val_id_exact_match_accuracy"),
            "exact_match": res.metrics.get("test_ood_length_exact_match_accuracy"),
            "token_accuracy": res.metrics.get("test_ood_length_token_accuracy"),
            "nontermination": res.metrics.get("test_ood_length_nontermination_rate"),
            "invalid_token": res.metrics.get("test_ood_length_invalid_token_rate"),
            "premature": res.metrics.get("test_ood_length_premature_termination_rate"),
            "wrong_content": res.metrics.get("test_ood_length_wrong_content_rate"),
            "history": res.history, "params": res.params,
            "train_flops_per_step": res.train_flops_per_step,
            "inference_flops_per_example": res.inference_flops_per_example,
            "checkpoint_sha256": res.checkpoint_sha256,
            "wall_time_s": res.wall_time_s,
            "peak_rss_bytes": res.memory.get("process_peak_rss_bytes"),
        })
        r = report["runs"][-1]
        print(f"  length seed {seed}: val {r['val_id_exact_match']:.4f} "
              f"test {r['exact_match']:.4f} ({res.wall_time_s:.0f}s)", flush=True)

    simple = [r["exact_match"] for r in report["runs"]
              if r["condition"] == "simple_split" and r["exact_match"] is not None]
    length = [r["exact_match"] for r in report["runs"]
              if r["condition"] == "length_split" and r["exact_match"] is not None]
    ceiling_ok = bool(simple) and min(simple) >= CEILING_THRESHOLD
    floor_ok = bool(length) and max(length) <= FLOOR_THRESHOLD

    report["summary"] = {
        "simple_split_exact_match": simple,
        "length_split_exact_match": length,
        "ceiling_check_passed": ceiling_ok,
        "floor_check_passed": floor_ok,
        "pipeline_validated": ceiling_ok and floor_ok,
        "total_wall_time_s": time.time() - t_start,
        "interpretation": (
            "Pipeline reproduces the published qualitative pattern: it learns "
            "SCAN in distribution and fails to generalise to longer targets."
            if ceiling_ok and floor_ok else
            "Pipeline NOT validated. " + (
                "" if ceiling_ok else "It cannot learn the simple split, so it "
                "cannot be used to interpret any architecture comparison. ") + (
                "" if floor_ok else "It succeeds on the length split, which "
                "contradicts published results and indicates a leak or a bug.")),
    }
    report["report_sha256"] = hash_json(report)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"\nsimple split exact match: {simple}")
    print(f"length split exact match: {length}")
    print(f"ceiling >= {CEILING_THRESHOLD}: {ceiling_ok}")
    print(f"floor   <= {FLOOR_THRESHOLD}: {floor_ok}")
    print(f"PIPELINE VALIDATED: {report['summary']['pipeline_validated']}")
    print(f"written to {args.out}")
    return 0 if report["summary"]["pipeline_validated"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
