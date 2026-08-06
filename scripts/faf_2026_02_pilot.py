"""FAF-2026-02 exploratory pilot.

Answers only feasibility questions: does each model train, what is the seed
variance, how long does a run take, which learning rate is reasonable, are
there numerical failures, and is the confirmatory study affordable.

Isolation, enforced rather than intended:

* pilot seeds 9000+, confirmatory seeds 0-7 — disjoint;
* pilot data seed distinct from the confirmatory one, so the pilot never
  touches the splits the study will report on;
* ``eval_splits=pilot_eval_splits(plan)`` returns ``["val_id"]``, so **no test
  split is scored during the pilot at all**;
* records are written under ``exploratory/``, which the confirmatory analysis
  never reads.

Nothing produced here is scientific evidence, and the report says so.

Run: ``PYTHONPATH=. python3 scripts/faf_2026_02_pilot.py``
"""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch

from foundry.archspec.seq2seq_library import BASE, build_seq2seq_specs
from foundry.benchmarks.scan import ScanSeq2Seq
from foundry.experiments.faf_2026_02 import StudyPlan, pilot_eval_splits
from foundry.experiments.seq2seq_runner import Seq2SeqTrainConfig, run_seq2seq
from foundry.provenance.hashing import hash_json
from foundry.provenance.records import RecordStore

LR_GRID = (1e-3, 3e-3)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    # Default is the plan's declared confirmatory budget, so the pilot's
    # variance estimate describes the setting the study will actually run in.
    ap.add_argument("--steps", type=int, default=StudyPlan.train_steps)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--seeds", type=int, default=3)
    args = ap.parse_args(argv)

    torch.set_num_threads(args.threads)
    plan = StudyPlan()
    out_dir = Path(plan.pilot_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    store = RecordStore(out_dir / "pilot_runs.jsonl")

    # Pilot data seed, not the confirmatory one.
    bench = ScanSeq2Seq(data_seed=plan.pilot_data_seed)
    splits = bench.build_splits(include_simple=False)
    eval_splits = pilot_eval_splits(plan)
    assert eval_splits == ["val_id"], "pilot must not evaluate a test split"

    specs, match_report = build_seq2seq_specs(bench.meta)
    architectures = [plan.primary_architecture, plan.primary_comparator,
                     plan.parameter_matched_comparator,
                     plan.flop_matched_comparator, *plan.additional_baselines]

    def cfg_for(lr: float) -> Seq2SeqTrainConfig:
        return Seq2SeqTrainConfig(
            steps=args.steps, lr=lr, threads=args.threads,
            eval_every=max(args.steps // 4, 200), val_generate_limit=256,
            decoder_layers=BASE["decoder_layers"],
            checkpoint_dir=str(out_dir / "checkpoints"))

    report: dict[str, Any] = {
        "study_id": plan.study_id,
        "status": "EXPLORATORY — NOT SCIENTIFIC EVIDENCE",
        "plan": plan.to_dict(),
        "budget_match_report": match_report,
        "dataset_integrity": bench.integrity_report(splits),
        "eval_splits_permitted": eval_splits,
        "train_steps": args.steps,
        "train_steps_matches_plan": args.steps == plan.train_steps,
        "lr_grid": list(LR_GRID),
        "lr_selection": {},
        "variance": {},
        "timing": {},
        "failures": [],
    }
    t_start = time.time()

    # ── equal learning-rate budget for every architecture ──────────────
    selected: dict[str, float] = {}
    for name in architectures:
        scores = {}
        for lr in LR_GRID:
            res = run_seq2seq(specs[name], bench, splits, cfg_for(lr),
                              seed=plan.pilot_seeds[0],
                              data_seed=plan.pilot_data_seed,
                              eval_splits=eval_splits,
                              run_tag=f"lrsel_{name}_{lr:g}")
            rec = res.to_dict()
            rec.update(job_key=f"pilot|lrsel|{name}|{plan.pilot_seeds[0]}|{lr:g}",
                       stage="pilot", lr=lr)
            store.append(rec)
            scores[lr] = res.metrics.get("best_val_id_exact_match", 0.0)
            if res.completion_status != "completed":
                report["failures"].append(
                    {"arch": name, "lr": lr, "status": res.completion_status,
                     "reason": res.failure_reason.splitlines()[:1]})
            print(f"  [lr] {name:38s} lr={lr:g} val_exact={scores[lr]:.4f} "
                  f"{res.wall_time_s:.0f}s", flush=True)
        selected[name] = max(scores, key=lambda k: scores[k])
        report["lr_selection"][name] = {
            "scores": {str(k): v for k, v in scores.items()},
            "selected": selected[name]}

    # ── variance and timing across pilot seeds ─────────────────────────
    for name in architectures:
        vals, times, mems, flops = [], [], [], []
        for seed in plan.pilot_seeds[: args.seeds]:
            res = run_seq2seq(specs[name], bench, splits, cfg_for(selected[name]),
                              seed=seed, data_seed=plan.pilot_data_seed,
                              eval_splits=eval_splits,
                              run_tag=f"var_{name}_s{seed}")
            rec = res.to_dict()
            rec.update(job_key=f"pilot|variance|{name}|{seed}|{selected[name]:g}",
                       stage="pilot", lr=selected[name])
            store.append(rec)
            if res.completion_status == "completed":
                vals.append(100.0 * res.metrics["best_val_id_exact_match"])
            else:
                report["failures"].append(
                    {"arch": name, "seed": seed, "status": res.completion_status,
                     "reason": res.failure_reason.splitlines()[:1]})
            times.append(res.wall_time_s)
            mems.append(res.memory.get("process_peak_rss_bytes", 0))
            flops.append(res.train_flops_per_step)
            print(f"  [var] {name:38s} seed={seed} "
                  f"val_exact={res.metrics.get('best_val_id_exact_match', 0):.4f} "
                  f"{res.wall_time_s:.0f}s", flush=True)
        report["variance"][name] = {
            "val_exact_match_pp": vals,
            "mean_pp": statistics.mean(vals) if vals else None,
            "sd_pp": statistics.stdev(vals) if len(vals) > 1 else None,
            "n_seeds": len(vals),
        }
        report["timing"][name] = {
            "mean_seconds_per_run": statistics.mean(times) if times else None,
            "peak_rss_bytes": max(mems) if mems else None,
            "train_flops_per_step": flops[0] if flops else None,
        }

    report["completed"] = True
    report["total_wall_time_s"] = time.time() - t_start
    report["trains"] = {k: (v["mean_pp"] or 0) > 2.0
                        for k, v in report["variance"].items()}
    report["numerical_failures"] = len(report["failures"])
    report["report_sha256"] = hash_json(report)

    path = out_dir / "pilot_report.json"
    path.write_text(json.dumps(report, indent=2))
    print(f"\npilot complete in {report['total_wall_time_s']/60:.1f} min")
    for name in architectures:
        v = report["variance"][name]
        print(f"  {name:38s} mean={v['mean_pp']} sd={v['sd_pp']} n={v['n_seeds']}")
    print(f"failures: {report['numerical_failures']}")
    print(f"written to {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
