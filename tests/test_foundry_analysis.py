"""Tests for the analysis driver and report renderer.

Exercised on synthetic run records so that the analysis code path is verified
independently of any real study. The records here are fabricated *inputs* used
to check that the analysis behaves correctly; they are written to a temporary
directory and are never mistaken for results.
"""
from __future__ import annotations

import json

import numpy as np
import pytest

from foundry.experiments.analyse import (
    H1_ARCH,
    H1_COMPARATORS,
    H2_ARCH,
    PRIMARY_COMPARATOR,
    analyse,
)
from foundry.experiments.report import render

ALL_SPECS = sorted({H1_ARCH, H2_ARCH, *H1_COMPARATORS,
                    "universal_transformer", "rhsn_no_recursion",
                    "rhsn_no_halting", "rhsn_no_episode", "rhsn_no_reset",
                    "rhsn_no_consistency", "rhsn_random_segments",
                    "rhsn_strided_segments"})


def _record(spec, seed, acc, stage="main", task="nested_reduction", lr=0.0015,
            diverged=False, metric="test_ood_deep_accuracy"):
    return {
        "spec_name": spec, "spec_hash": "deadbeef", "task_name": task,
        "seed": seed, "data_seed": 17, "stage": stage, "lr": lr,
        "job_key": f"{stage}|{task}|{spec}|{seed}|{lr:g}",
        "metrics": {} if diverged else {
            metric: acc,
            "test_id_accuracy": acc + 0.1,
            "test_ood_wide_accuracy": acc + 0.05,
            f"{metric.replace('_accuracy','')}_mean_expected_depth": 3.5,
            "best_val_id_accuracy": acc + 0.1,
            "steps_to_val_threshold": -1.0,
            "intervention_T1_accuracy": acc - 0.08,
            "intervention_T4_accuracy": acc,
        },
        "per_difficulty": {}, "history": [],
        "params": 134603, "train_flops_per_step": 4_950_000_000,
        "train_flops_total": 7_425_000_000_000,
        "inference_flops_per_example": 50_000_000,
        "wall_time_s": 120.0, "diverged": diverged,
        "divergence_reason": "non-finite loss at step 3" if diverged else "",
        "config": {}, "environment": {},
    }


def _write(tmp_path, records, tag="main_0"):
    path = tmp_path / f"{tag}.jsonl"
    with open(path, "a") as fh:
        for r in records:
            fh.write(json.dumps(r) + "\n")
    return path


def _study(tmp_path, winner=None, margin=0.12, n_seeds=8, rng_seed=0):
    """Synthesise a full main stage; ``winner`` gets ``margin`` extra accuracy."""
    rng = np.random.default_rng(rng_seed)
    recs = []
    for spec in ALL_SPECS:
        base = 0.40 + (margin if spec == winner else 0.0)
        for seed in range(n_seeds):
            recs.append(_record(spec, seed, float(base + rng.normal(0, 0.01))))
    _write(tmp_path, recs)
    # tuning records so a learning rate is selectable
    _write(tmp_path, [_record(s, 900, 0.4, stage="tune") for s in ALL_SPECS],
           tag="tune_0")
    return recs


class TestAnalysisDriver:
    def test_missing_primary_stage_is_incomplete_not_null(self, tmp_path):
        _write(tmp_path, [_record("rhsn", 900, 0.4, stage="tune")], tag="tune_0")
        out = analyse(tmp_path, tmp_path / "analysis.json")
        assert out["verdict"] == "not_run"
        assert "incomplete" in out["note"]
        # and the renderer must say so rather than print an empty table
        assert "Status: incomplete" in render(out)

    def test_clear_winner_is_detected(self, tmp_path):
        _study(tmp_path, winner=H1_ARCH, margin=0.12)
        out = analyse(tmp_path, tmp_path / "analysis.json")
        primary = next(c for c in out["confirmatory_family"]
                       if c["a_name"] == H1_ARCH and c["b_name"] == PRIMARY_COMPARATOR)
        assert primary["absolute_difference"] > 5.0
        assert primary["p_corrected"] < 0.05
        assert primary["cliffs_delta"] > 0.9

    def test_no_winner_yields_not_supported(self, tmp_path):
        _study(tmp_path, winner=None)
        out = analyse(tmp_path, tmp_path / "analysis.json")
        assert out["overall_verdict"] == "not_supported"
        for v in out["verdicts"].values():
            assert v["verdict"] == "not_supported"

    def test_missing_replication_blocks_support(self, tmp_path):
        """Even a large, significant, well-attributed gain is not enough alone."""
        _study(tmp_path, winner=H1_ARCH, margin=0.12)
        out = analyse(tmp_path, tmp_path / "analysis.json")
        v = out["verdicts"][H1_ARCH]
        assert v["verdict"] == "not_supported"
        assert "replicated_across_families" in v["failed"]

    def test_divergent_runs_are_reported_and_excluded(self, tmp_path):
        recs = _study(tmp_path, winner=None)
        _write(tmp_path, [_record("rhsn", 90 + i, 0.0, diverged=True)
                          for i in range(3)], tag="main_1")
        out = analyse(tmp_path, tmp_path / "analysis.json")
        excl = out["exclusions"]
        assert len(excl["excluded"]["rhsn"]) == 3
        assert "rhsn" in excl["unreliable"]          # more than 2 excluded
        assert excl["n_kept"]["rhsn"] == 8           # divergent runs not counted

    def test_confirmatory_family_is_the_declared_eleven(self, tmp_path):
        _study(tmp_path, winner=None)
        out = analyse(tmp_path, tmp_path / "analysis.json")
        assert len(out["confirmatory_family"]) == 11
        assert all(c["correction"] == "holm(m=11)"
                   for c in out["confirmatory_family"])

    def test_attribution_reports_removal_effects(self, tmp_path):
        """Intact model strong, ablations weak -> removal_hurts is true."""
        rng = np.random.default_rng(1)
        recs = []
        for spec in ALL_SPECS:
            base = 0.55 if spec == H1_ARCH else 0.40
            for seed in range(8):
                recs.append(_record(spec, seed, float(base + rng.normal(0, 0.01))))
        _write(tmp_path, recs)
        _write(tmp_path, [_record(s, 900, 0.4, stage="tune") for s in ALL_SPECS],
               tag="tune_0")
        out = analyse(tmp_path, tmp_path / "analysis.json")
        rows = out["attribution"][H1_ARCH]["comparisons"]
        assert rows and all(r["removal_hurts"] for r in rows)

    def test_interventions_flag_depth_sensitivity(self, tmp_path):
        _study(tmp_path, winner=None)
        out = analyse(tmp_path, tmp_path / "analysis.json")
        iv = out["interventions"][H1_ARCH]
        # the synthetic records drop 8 pp at T=1
        assert iv["drop_at_T1_pp"] == pytest.approx(8.0, abs=0.5)
        assert iv["depth_sensitive"]

    def test_report_renders_every_section(self, tmp_path):
        _study(tmp_path, winner=H1_ARCH, margin=0.12)
        out = analyse(tmp_path, tmp_path / "analysis.json")
        text = render(out)
        for heading in ("## Verdict", "## Primary benchmark",
                        "## Confirmatory comparisons", "## Replication",
                        "## Attribution", "## Principle-strength sweep",
                        "## Intervention", "## Method notes"):
            assert heading in text, heading
        assert "not supported" in text.lower()   # replication is missing

    def test_analysis_is_deterministic(self, tmp_path):
        _study(tmp_path, winner=H1_ARCH, margin=0.12)
        a = analyse(tmp_path, tmp_path / "a.json")
        b = analyse(tmp_path, tmp_path / "b.json")
        assert (json.dumps(a["confirmatory_family"], sort_keys=True)
                == json.dumps(b["confirmatory_family"], sort_keys=True))
