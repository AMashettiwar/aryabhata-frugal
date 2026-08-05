"""Analysis driver: turn run records into the preregistered verdict.

Reads ``results/*.jsonl`` and ``results/*_items.npz``, applies the exclusion
rule, builds the declared comparison families, corrects within each family, runs
the attribution battery, and writes ``results/analysis.json`` plus a markdown
report.

The analysis makes no choices. Every comparator list, threshold and family
membership is fixed in ``docs/PREREGISTRATION.md`` and mirrored here as module
constants, so re-running it on the same records must produce the same verdict.
"""
from __future__ import annotations

__all__ = ["H1_COMPARATORS", "H2_COMPARATORS", "PRIMARY_METRIC", "analyse"]

import argparse
import json
import math
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from foundry.experiments.study import (
    StudyConfig,
    select_learning_rates,
)
from foundry.provenance.records import verify_records
from foundry.stats.analysis import (
    Comparison,
    SuccessCriteria,
    compare_seeds,
    describe,
    evaluate_success,
    holm_correction,
    paired_item_permutation,
    spearman_monotonicity,
)

# ── preregistered constants (docs/PREREGISTRATION.md §2–§4) ────────────
PRIMARY_METRIC = "test_ood_deep_accuracy"
REPLICATION_METRIC = "test_ood_far_accuracy"
H1_ARCH = "rhsn"
H2_ARCH = "universal_transformer_param_matched"

H1_COMPARATORS = (
    "transformer_param_matched", "transformer_flop_matched", "ssm",
    "memory_transformer", "token_mixer", "universal_transformer_param_matched",
)
H2_COMPARATORS = (
    "transformer_param_matched", "transformer_flop_matched", "ssm",
    "memory_transformer", "token_mixer",
)
PRIMARY_COMPARATOR = "transformer_param_matched"
COMPUTE_GATE_COMPARATOR = "transformer_flop_matched"

#: Ablations and controls, keyed by the architecture whose mechanism they probe.
ATTRIBUTION_VARIANTS = {
    "rhsn": [
        ("rhsn_no_recursion", "FP-010", "removal: untie the shared operator"),
        ("rhsn_no_halting", "FP-010", "removal: fixed depth instead of quiescence"),
        ("universal_transformer", "FP-008", "removal: collapse the hierarchy"),
        ("rhsn_no_consistency", "FP-008", "removal: drop cross-level consistency"),
        ("rhsn_no_episode", "FP-009", "removal: drop the episode level"),
        ("rhsn_no_reset", "FP-009", "removal: drop scope termination"),
        ("rhsn_random_segments", "FP-008", "randomised structure, equal compute"),
        ("rhsn_strided_segments", "FP-008", "wrong but equally complex structure"),
    ],
    "universal_transformer_param_matched": [
        ("transformer_flop_matched", "FP-010",
         "equal-compute neutral replacement: untied stack, no halting"),
    ],
}

CRITERIA = SuccessCriteria(
    alpha=0.05, minimum_effect_absolute=5.0, minimum_cliffs_delta=0.474,
    minimum_seeds=8, require_ci_excludes_zero=True,
    require_replication_task_families=2, require_ablation_support=True,
)
MAX_EXCLUDED_SEEDS = 2


# ── record handling ────────────────────────────────────────────────────
def _load_stage(results_dir: Path, stage: str
                ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load a stage's records, admitting only those whose hash verifies.

    A record whose ``record_sha256`` does not recompute has been edited since it
    was written. It is excluded from analysis *and reported*, because a silently
    dropped record is indistinguishable from one that never ran.

    Legacy records written before hash sealing carry no ``record_sha256``.
    They are admitted, but counted and reported as unsealed, so a mixed corpus
    cannot pass itself off as fully verified.
    """
    paths = sorted(p for p in results_dir.glob(f"{stage}_*.jsonl")
                   if "items" not in p.name)
    report = verify_records(paths)
    admitted = [r for r in report.valid + report.unsealed
                if r.get("stage") == stage]
    return admitted, report.to_dict()


def _by_spec(records: Sequence[dict[str, Any]], metric: str
             ) -> tuple[dict[str, list[float]], dict[str, Any]]:
    """Group the metric by architecture, applying the exclusion rule.

    Percentage points, so that the preregistered 5.0 threshold reads in the same
    units as the reported effect.
    """
    kept: dict[str, list[float]] = defaultdict(list)
    seeds: dict[str, list[int]] = defaultdict(list)
    excluded: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        name = r["spec_name"]
        if r["diverged"] or metric not in r["metrics"]:
            excluded[name].append({
                "seed": r["seed"],
                "reason": r.get("divergence_reason") or f"missing metric {metric}"})
            continue
        kept[name].append(100.0 * r["metrics"][metric])
        seeds[name].append(r["seed"])
    report = {
        "excluded": {k: v for k, v in excluded.items() if v},
        "n_kept": {k: len(v) for k, v in kept.items()},
        "seeds_kept": {k: sorted(v) for k, v in seeds.items()},
        "unreliable": sorted(k for k, v in excluded.items()
                             if len(v) > MAX_EXCLUDED_SEEDS),
    }
    return dict(kept), report


def _item_vectors(results_dir: Path, stage: str, spec: str, split: str,
                  lr_by_spec: dict[str, float], seeds: Sequence[int]
                  ) -> list[np.ndarray]:
    """Per-item correctness vectors for one architecture, ordered by seed."""
    out: list[np.ndarray] = []
    lr = lr_by_spec.get(spec)
    if lr is None:
        return out
    task = "nested_reduction" if stage != "replicate" else "path_planning"
    for path in sorted(results_dir.glob(f"{stage}_*_items.npz")):
        with np.load(path) as z:
            for seed in seeds:
                key = f"{stage}|{task}|{spec}|{seed}|{lr:g}|{split}"
                if key in z.files:
                    out.append(z[key].astype(float))
    return out


# ── comparison construction ────────────────────────────────────────────
def _family(values: dict[str, list[float]], pairs: Sequence[tuple[str, str]],
            metric: str, alpha: float) -> list[Comparison]:
    comps: list[Comparison] = []
    for a, b in pairs:
        comps.append(compare_seeds(
            values.get(a, []), values.get(b, []),
            metric=metric, a_name=a, b_name=b, alpha=alpha))
    adjusted, rejected = holm_correction([c.p_value for c in comps], alpha)
    for c, p, rej in zip(comps, adjusted, rejected):
        c.p_corrected = p
        c.correction = f"holm(m={len(comps)})"
        if not rej and not math.isnan(p):
            c.notes.append("not rejected after Holm correction")
    return comps


def _find(comps: Sequence[Comparison], a: str, b: str) -> Comparison | None:
    for c in comps:
        if c.a_name == a and c.b_name == b:
            return c
    return None


# ── main analysis ──────────────────────────────────────────────────────
def analyse(results_dir: Path = Path("results"),
            out_json: Path = Path("results/analysis.json")) -> dict[str, Any]:
    cfg = StudyConfig()
    out: dict[str, Any] = {
        "study_id": "FAF-2026-01",
        "primary_metric": PRIMARY_METRIC,
        "criteria": CRITERIA.to_dict(),
        "stages_present": {},
    }

    tune, tune_integrity = _load_stage(results_dir, "tune")
    main, main_integrity = _load_stage(results_dir, "main")
    repl, repl_integrity = _load_stage(results_dir, "replicate")
    sweep, sweep_integrity = _load_stage(results_dir, "sweep")
    out["record_integrity"] = {
        "tune": tune_integrity, "main": main_integrity,
        "replicate": repl_integrity, "sweep": sweep_integrity,
    }
    out["all_records_hash_valid"] = all(
        r["clean"] for r in out["record_integrity"].values())
    for name, recs in (("tune", tune), ("main", main),
                       ("replicate", repl), ("sweep", sweep)):
        out["stages_present"][name] = len(recs)

    lr_by_spec = select_learning_rates(tune) if tune else {}
    out["selected_learning_rates"] = lr_by_spec
    if tune:
        out["tuning_grid"] = sorted({r["lr"] for r in tune})
        expected = len(cfg.tuning_lrs) * len(cfg.tuning_seeds)
        # Architectures whose tuning was incomplete used a fallback learning
        # rate. That is a real asymmetry in the comparison and is published.
        counts: dict[str, int] = defaultdict(int)
        for r in tune:
            counts[r["spec_name"]] += 1
        out["undertuned_architectures"] = sorted(
            name for name, spec_runs in counts.items() if spec_runs < expected)
        out["untuned_architectures"] = sorted(
            {r["spec_name"] for r in main} - set(counts))

    if not main:
        out["verdict"] = "not_run"
        out["note"] = ("The primary stage produced no records. No conclusion is "
                       "available; this is reported as an incomplete study, not "
                       "as a null result.")
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(out, indent=2))
        return out

    # ── descriptive tables ─────────────────────────────────────────────
    values, excl = _by_spec(main, PRIMARY_METRIC)
    id_values, _ = _by_spec(main, "test_id_accuracy")
    wide_values, _ = _by_spec(main, "test_ood_wide_accuracy")
    out["exclusions"] = excl

    budgets: dict[str, dict[str, float]] = {}
    for r in main:
        budgets.setdefault(r["spec_name"], {
            "params": r["params"],
            "train_flops_per_step": r["train_flops_per_step"],
            "train_flops_total": r["train_flops_total"],
            "inference_flops_per_example": r["inference_flops_per_example"],
        })

    out["architectures"] = {}
    for name in sorted(values):
        d = describe(values[name])
        b = budgets.get(name, {})
        gflops = b.get("train_flops_total", 0) / 1e9 or float("nan")
        out["architectures"][name] = {
            "primary": d.to_dict(),
            "test_id": describe(id_values.get(name, [])).to_dict() if id_values.get(name) else None,
            "test_ood_wide": describe(wide_values.get(name, [])).to_dict() if wide_values.get(name) else None,
            "budget": b,
            "accuracy_per_train_tflop": d.mean / (gflops / 1e3) if gflops == gflops else None,
            "mean_expected_depth": float(np.mean([
                r["metrics"].get(f"{PRIMARY_METRIC.replace('_accuracy','')}_mean_expected_depth", float("nan"))
                for r in main if r["spec_name"] == name and not r["diverged"]] or [float("nan")])),
        }

    # ── confirmatory family (11 tests, one Holm correction) ────────────
    pairs = ([(H1_ARCH, c) for c in H1_COMPARATORS if c != H1_ARCH]
             + [(H2_ARCH, c) for c in H2_COMPARATORS if c != H2_ARCH])
    confirmatory = _family(values, pairs, PRIMARY_METRIC, CRITERIA.alpha)

    # Item-level paired tests, secondary, on the same shared evaluation set.
    for c in confirmatory:
        a_items = _item_vectors(results_dir, "main", c.a_name, "test_ood_deep",
                                lr_by_spec, cfg.seeds)
        b_items = _item_vectors(results_dir, "main", c.b_name, "test_ood_deep",
                                lr_by_spec, cfg.seeds)
        if a_items and b_items and a_items[0].shape == b_items[0].shape:
            c.item_level = paired_item_permutation(a_items, b_items)
    out["confirmatory_family"] = [c.to_dict() for c in confirmatory]

    # ── replication ────────────────────────────────────────────────────
    replication_support: dict[str, bool] = {}
    if repl:
        rvalues, rexcl = _by_spec(repl, REPLICATION_METRIC)
        out["replication"] = {
            "metric": REPLICATION_METRIC,
            "exclusions": rexcl,
            "architectures": {k: describe(v).to_dict() for k, v in sorted(rvalues.items())},
        }
        rpairs = [(a, PRIMARY_COMPARATOR) for a in (H1_ARCH, H2_ARCH)
                  if a in rvalues and PRIMARY_COMPARATOR in rvalues]
        rcomps = _family(rvalues, rpairs, REPLICATION_METRIC, CRITERIA.alpha)
        out["replication"]["comparisons"] = [c.to_dict() for c in rcomps]
        for c in rcomps:
            replication_support[c.a_name] = (
                c.absolute_difference >= CRITERIA.minimum_effect_absolute
                and not math.isnan(c.p_corrected)
                and c.p_corrected <= CRITERIA.alpha)
    else:
        out["replication"] = {"status": "not_run"}

    # ── attribution family ─────────────────────────────────────────────
    attribution: dict[str, Any] = {}
    for arch, variants in ATTRIBUTION_VARIANTS.items():
        if arch not in values:
            continue
        vpairs = [(arch, v) for v, _, _ in variants if v in values]
        vcomps = _family(values, vpairs, PRIMARY_METRIC, CRITERIA.alpha)
        rows: list[dict[str, Any]] = []
        for (variant, principle, description) in variants:
            comp: Comparison | None = _find(vcomps, arch, variant)
            if comp is None:
                rows.append({"variant": variant, "status": "not_run"})
                continue
            rows.append({
                "variant": variant, "principle": principle,
                "intervention": description,
                "delta_pp": comp.absolute_difference,
                "ci": [comp.diff_ci_low, comp.diff_ci_high],
                "cliffs_delta": comp.cliffs_delta,
                "p_corrected": comp.p_corrected,
                # "Removal hurts" is the evidence: the intact model must be
                # significantly better than the variant with the piece removed.
                "removal_hurts": (comp.absolute_difference > 0
                                  and not math.isnan(comp.p_corrected)
                                  and comp.p_corrected <= CRITERIA.alpha),
            })
        attribution[arch] = {"comparisons": rows}
    out["attribution"] = attribution

    # ── principle-strength sweep ───────────────────────────────────────
    if sweep:
        svalues, sexcl = _by_spec(sweep, PRIMARY_METRIC)
        svalues.setdefault("rhsn_T4", values.get(H1_ARCH, []))  # T=4 is the main run
        points = []
        for name, vals in svalues.items():
            if not name.startswith("rhsn_T") or not vals:
                continue
            points.append((int(name.split("T")[1]), float(np.mean(vals)), len(vals)))
        points.sort()
        mono = spearman_monotonicity([p[0] for p in points], [p[1] for p in points])
        out["strength_sweep"] = {
            "exclusions": sexcl,
            "points": [{"n_steps": t, "mean_primary": m, "n_seeds": n}
                       for t, m, n in points],
            "spearman": mono,
            "monotone_supported": (not math.isnan(mono["rho"]) and mono["rho"] > 0
                                   and mono["p_value"] < 0.05),
        }
    else:
        out["strength_sweep"] = {"status": "not_run"}

    # ── intervention: force the halting policy on trained models ───────
    interventions: dict[str, Any] = {}
    for name in sorted(values):
        by_depth: dict[str, list[float]] = {}
        for r in main:
            if r["spec_name"] != name or r["diverged"]:
                continue
            for k, v in r["metrics"].items():
                if k.startswith("intervention_T"):
                    by_depth.setdefault(k, []).append(100.0 * v)
        if not by_depth:
            continue
        base = float(np.mean(values[name]))
        entry = {k: float(np.mean(v)) for k, v in sorted(by_depth.items())}
        t1 = entry.get("intervention_T1_accuracy")
        interventions[name] = {
            "by_forced_depth": entry,
            "baseline_primary": base,
            "drop_at_T1_pp": (base - t1) if t1 is not None else None,
            # An architecture with no adaptive depth should be *unaffected*;
            # that it is unaffected is the control, not a failure.
            "depth_sensitive": (t1 is not None and (base - t1) > 1.0),
        }
    out["interventions"] = interventions

    # ── verdicts ───────────────────────────────────────────────────────
    verdicts: dict[str, Any] = {}
    for arch in (H1_ARCH, H2_ARCH):
        primary: Comparison | None = _find(
            confirmatory, arch, PRIMARY_COMPARATOR)
        gate = _find(confirmatory, arch, COMPUTE_GATE_COMPARATOR)
        if primary is None:
            verdicts[arch] = {"verdict": "not_run"}
            continue
        budget_advantage = not (
            gate is not None and gate.absolute_difference > 0
            and not math.isnan(gate.p_corrected) and gate.p_corrected <= CRITERIA.alpha)
        rows = attribution.get(arch, {}).get("comparisons", [])
        ablation_supports = bool(rows) and any(r.get("removal_hurts") for r in rows)
        verdicts[arch] = evaluate_success(
            primary, CRITERIA,
            replicated_in_families=(2 if replication_support.get(arch) else 1),
            ablation_supports=ablation_supports,
            budget_advantage=budget_advantage)
        verdicts[arch]["primary_comparison"] = primary.name
        verdicts[arch]["compute_gate_delta_pp"] = (
            gate.absolute_difference if gate else None)
    out["verdicts"] = verdicts
    out["overall_verdict"] = (
        "supported" if any(v.get("verdict") == "supported" for v in verdicts.values())
        else "not_supported")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(out, indent=2))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Analyse study results")
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("results/analysis.json"))
    args = ap.parse_args(argv)
    res = analyse(args.results, args.out)
    print(f"stages: {res['stages_present']}")
    print(f"overall verdict: {res.get('overall_verdict', res.get('verdict'))}")
    for arch, v in res.get("verdicts", {}).items():
        print(f"  {arch}: {v.get('verdict')} "
              f"(failed: {', '.join(v.get('failed', [])) or 'none'})")
    print(f"written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
