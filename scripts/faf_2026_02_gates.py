"""Close the FAF-2026-02 preregistration gates.

Runs the binding power analysis on the pilot's measured variance and timing,
freezes the study configuration, and emits a machine-readable gate table. The
gate table decides whether the confirmatory study may start; this script does
not start it.

Ordering matters and is enforced by construction:

1. the compute and step budgets were committed to ``StudyPlan`` **before** the
   pilot finished, so the feasibility verdict cannot be obtained by widening
   the budget after seeing it;
2. the power analysis reads the pilot's standard deviations and per-run wall
   times as measured, and its ``feasible`` flag is copied into gate G5
   unchanged — there is no path in this file that lowers the seed count;
3. G7 (external timestamp) is hard-coded unpassable, because this environment
   has no external write access. It is blocking and cannot be waived.

Run: ``PYTHONPATH=. python3 scripts/faf_2026_02_gates.py``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from foundry.experiments.faf_2026_02 import GateTable, StudyPlan, power_analysis
from foundry.provenance.freeze import create_freeze
from foundry.provenance.hashing import hash_json

PREREG = Path("docs/FAF-2026-02/PREREGISTRATION.md")


def _pilot_inputs(pilot: dict[str, Any]) -> tuple[dict[str, float], dict[str, float],
                                                  dict[str, float], int]:
    """Standard deviations, per-run seconds and checkpoint size, as measured.

    An architecture whose pilot standard deviation could not be estimated (too
    few completed seeds) is *not* dropped — dropping it would quietly shrink
    the pooled variance and make the study look more feasible than it is. It is
    returned as NaN so the power analysis propagates the gap.
    """
    sd: dict[str, float] = {}
    means: dict[str, float] = {}
    for name, v in pilot.get("variance", {}).items():
        s, m = v.get("sd_pp"), v.get("mean_pp")
        sd[name] = float("nan") if s is None else float(s)
        means[name] = float("nan") if m is None else float(m)
    secs = {k: float(v.get("mean_seconds_per_run") or 0.0)
            for k, v in pilot.get("timing", {}).items()}
    return sd, means, secs, _measured_checkpoint_bytes()


def _measured_checkpoint_bytes(
        ckpt_dir: Path = Path("exploratory/FAF-2026-02/checkpoints")) -> int:
    """Largest checkpoint the pilot actually wrote.

    Measured rather than assumed, and the largest rather than the mean, so the
    storage projection is not optimistic about the widest matched baseline.
    Falls back to 8 MiB only if the pilot wrote nothing.
    """
    sizes = [p.stat().st_size for p in ckpt_dir.glob("*.pt")] if ckpt_dir.exists() else []
    return max(sizes) if sizes else 8 * 1024 ** 2


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pilot", default="exploratory/FAF-2026-02/pilot_report.json")
    args = ap.parse_args(argv)

    plan = StudyPlan()
    out = Path(plan.results_dir)
    out.mkdir(parents=True, exist_ok=True)

    pilot_path = Path(args.pilot)
    if not pilot_path.exists():
        print(f"pilot report not found at {pilot_path}; gates cannot be closed")
        return 1
    pilot = json.loads(pilot_path.read_text())

    sd, means, secs, ckpt_bytes = _pilot_inputs(pilot)
    power = power_analysis(plan, sd, secs, ckpt_bytes,
                           plan.compute_budget_seconds,
                           plan.storage_budget_bytes, mean_by_arch=means)
    power["source_pilot_report"] = str(pilot_path)
    power["source_pilot_sha256"] = pilot.get("report_sha256", "")
    power["budget_declared_in_commit_before_pilot_completed"] = (
        plan.budget_declared_before_power_analysis)
    power["train_steps"] = plan.train_steps
    power["variance_measured_on"] = (
        "val_id exact match. The pilot never scores a test split, so this is a "
        "proxy for the primary metric's seed variance on test_ood_length. If "
        "test variance is larger, the study is less powered than this states.")
    power["report_sha256"] = hash_json(power)
    power_path = out / "power_analysis.json"
    power_path.write_text(json.dumps(power, indent=2) + "\n")

    # Freeze the configuration. This is a *local* attestation only; G7 records
    # that it has not been independently timestamped.
    freeze_path = out / "freeze.json"
    if PREREG.exists():
        create_freeze(plan.study_id, PREREG,
                      note=("Local attestation only. Not externally "
                            "timestamped; see gate G7.")).save(freeze_path)
    else:
        print(f"warning: {PREREG} missing; G6 will not pass")

    table = GateTable.build(
        quality_gate_path=Path("results/quality_gate.json"),
        baseline_report=out / "baseline_reproduction.json",
        pilot_report=pilot_path,
        power_report=power_path,
        freeze_path=freeze_path if freeze_path.exists() else None)
    table_path = table.save(out / "gate_table.json")

    print(f"power: {power['verdict']}")
    print(f"  pooled sd {power['pooled_sd_pp_used']:.3f} pp -> "
          f"{power['required_seeds_per_group']} seeds/group needed, "
          f"{power['affordable_seeds_within_budget']} affordable")
    if not power["power_established"]:
        print(f"  power NOT established: {power['why_power_not_established']}")
    print(f"  projected {power['projected_total_hours']:.1f} h vs budget "
          f"{plan.compute_budget_seconds / 3600:.1f} h")
    print()
    for g in table.gates:
        print(f"  {g.gate_id}  {'PASS' if g.passed else 'FAIL'}  "
              f"{'blocking' if g.blocking else 'advisory'}  {g.requirement}")
        if not g.passed and g.reason:
            print(f"        {g.reason}")
    print(f"\nmay_start_confirmatory: {table.may_start_confirmatory()}")
    print(f"unmet blocking gates: {table.unmet()}")
    print(f"written to {power_path} and {table_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
