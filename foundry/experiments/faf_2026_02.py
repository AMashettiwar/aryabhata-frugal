"""FAF-2026-02: study plan, pilot isolation, power analysis and gate table.

Track B only. Nothing in this module references a textual source, and the
hypothesis it encodes is stated in source-neutral terms.

The three mechanisms that matter here:

* **Seed and namespace isolation.** Pilot seeds start at 9000, confirmatory
  seeds below it; the data seeds differ; pilot output goes under
  ``exploratory/`` and can never be loaded by the confirmatory analysis.
* **Test-split lockout during the pilot.** :func:`pilot_eval_splits` returns
  validation only. A pilot that never evaluates a test split cannot select a
  benchmark, metric or comparator on test performance, because it has not seen
  any.
* **A binding gate table.** :class:`GateTable` reports every gate with its
  evidence file and hash. ``may_start_confirmatory`` is a conjunction over
  blocking gates and has no override.
"""
from __future__ import annotations

__all__ = [
    "Gate",
    "GateTable",
    "StudyPlan",
    "pilot_eval_splits",
    "power_analysis",
    "required_seeds",
]

import json
import math
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from foundry.provenance.hashing import hash_file, hash_json

STUDY_ID = "FAF-2026-02"


@dataclass
class StudyPlan:
    """Everything fixed before the pilot runs."""

    study_id: str = STUDY_ID
    track: str = "B (source-neutral)"
    hypothesis: str = (
        "Under matched parameter and inference-compute budgets, does an "
        "explicitly level-constrained hierarchical state architecture improve "
        "held-out compositional generalisation beyond weight-tied flat "
        "recursion?")

    primary_architecture: str = "rhsn"
    primary_comparator: str = "universal_transformer_param_matched"
    parameter_matched_comparator: str = "transformer_param_matched"
    flop_matched_comparator: str = "transformer_flop_matched"
    additional_baselines: tuple[str, ...] = ("ssm", "token_mixer")

    primary_benchmark: str = "scan_length"
    primary_split: str = "test_ood_length"
    primary_metric: str = "exact_match_accuracy"
    replication_benchmark: str = "nested_reduction_10"

    #: Fixed by the *baseline reproduction*, before any proposal run: 3000 steps
    #: is where the validated pipeline reaches the published ceiling on the
    #: simple split (0.999 exact match). Every architecture gets exactly this
    #: budget. It is recorded here so it cannot be adjusted afterwards to suit a
    #: result, and the pilot runs at the same budget so its variance estimate
    #: describes the confirmatory setting rather than a cheaper one.
    train_steps: int = 3000
    train_steps_justification: str = (
        "results/FAF-2026-02/baseline_reproduction.json: simple-split exact "
        "match 0.9990/0.9933 at 3000 steps, at or above the published 0.99 "
        "ceiling.")

    minimum_effect_pp: float = 5.0
    minimum_cliffs_delta: float = 0.474
    alpha: float = 0.05
    power_target: float = 0.80
    statistical_test: str = "Welch two-sample t on per-seed values"
    ci_method: str = "bootstrap over seeds, 10000 resamples, percentile interval"
    correction: str = "Holm-Bonferroni across the declared confirmatory family"

    #: Disjoint by construction; asserted by tests.
    pilot_seeds: tuple[int, ...] = (9000, 9001, 9002)
    confirmatory_seeds: tuple[int, ...] = tuple(range(8))
    pilot_data_seed: int = 900017
    confirmatory_data_seed: int = 20260202

    #: Declared before the power calculation is run, so the calculation cannot
    #: be made to succeed by widening the budget after seeing it. 12 hours of
    #: wall time on the 4-core machine this study runs on, and 8 GiB of
    #: checkpoint storage. If the required seed count does not fit inside this,
    #: the study does not run — the budget is not raised and the seed count is
    #: not lowered.
    compute_budget_seconds: float = 12 * 3600.0
    storage_budget_bytes: float = 8 * 1024 ** 3
    budget_declared_before_power_analysis: bool = True

    pilot_dir: Path = field(default_factory=lambda: Path("exploratory/FAF-2026-02"))
    results_dir: Path = field(default_factory=lambda: Path("results/FAF-2026-02"))

    ablation_requirement: str = (
        "For any surviving hypothesis: exact component removal, equal-parameter "
        "neutral replacement, equal-FLOP neutral replacement, structural "
        "randomisation, incorrect-structure control, strength sweep, "
        "predicted-failure test, interaction analysis.")
    replication_requirement: str = (
        "The primary effect must hold in a second task family (NR-10) with the "
        "same corrected significance and effect thresholds.")
    failure_conditions: str = (
        "Matrix incomplete, underpowered, any fatal protocol deviation, "
        "baseline pipeline not validated, or the effect failing either budget "
        "gate.")
    novelty_claim: str = (
        "None. Weight-tied recursion and adaptive halting are reimplementations "
        "of the Universal Transformer and ACT; see docs/PRIOR_ART_MATRIX.md. "
        "What is tested is a conjunction at matched budget, not an invention.")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("pilot_seeds", "confirmatory_seeds", "additional_baselines"):
            d[k] = list(d[k])
        d["pilot_dir"] = str(self.pilot_dir)
        d["results_dir"] = str(self.results_dir)
        return d

    def confirmatory_family(self) -> list[tuple[str, str]]:
        """The declared Holm family."""
        comparators = [self.primary_comparator, self.parameter_matched_comparator,
                       self.flop_matched_comparator, *self.additional_baselines]
        return [(self.primary_architecture, c) for c in comparators]


def pilot_eval_splits(plan: StudyPlan) -> list[str]:
    """Splits a pilot run may evaluate.

    Validation only. This is the mechanism, not a guideline: the pilot driver
    passes this list to the runner as ``eval_splits``, so no test split is ever
    scored during the pilot and no pilot number about a test split exists to be
    selected on.
    """
    _ = plan
    return ["val_id"]


# ── power analysis ─────────────────────────────────────────────────────
def required_seeds(sd_pp: float, effect_pp: float, alpha: float, n_tests: int,
                   power: float = 0.80) -> int:
    """Seeds per group for a two-sample comparison, Bonferroni-adjusted alpha.

    Normal approximation, which is adequate for planning and conservative
    relative to a t-based calculation at these sample sizes. Uses the
    Holm family size as a Bonferroni bound on the first rejection.
    """
    if math.isnan(sd_pp) or math.isnan(effect_pp):
        # An unmeasured standard deviation is not a small one. Returning a
        # finite seed count here would let a missing measurement read as
        # feasibility, so the requirement is infinite instead.
        return sys.maxsize
    if sd_pp == 0:
        # Zero measured variance does not mean zero seeds are needed. It means
        # the metric it was measured on had no room to vary. Treated as
        # uninformative, like NaN, rather than as a spectacular result.
        return sys.maxsize
    if effect_pp <= 0 or sd_pp < 0:
        return 0
    from scipy import stats as sps
    z_alpha = float(sps.norm.ppf(1 - alpha / (2 * max(n_tests, 1))))
    z_power = float(sps.norm.ppf(power))
    return max(2, math.ceil(2 * ((z_alpha + z_power) * sd_pp / effect_pp) ** 2))


#: A proxy metric this close to its maximum has no room left to vary, so a
#: standard deviation measured on it is compressed by the ceiling rather than
#: by the architectures being stable. Expressed in percentage points.
PROXY_SATURATION_PP = 99.0


def power_analysis(plan: StudyPlan, sd_by_arch: dict[str, float],
                   seconds_per_run: dict[str, float],
                   bytes_per_checkpoint: int,
                   budget_seconds: float,
                   budget_bytes: float,
                   mean_by_arch: dict[str, float] | None = None) -> dict[str, Any]:
    """Binding feasibility calculation.

    ``sd_by_arch`` is the per-seed standard deviation of the primary metric in
    percentage points, measured on the pilot. The returned ``feasible`` flag is
    what decides whether the confirmatory study may start; it is not advisory.
    """
    family = plan.confirmatory_family()
    n_tests = len(family)
    # NaN propagates deliberately: if any architecture's variance could not be
    # estimated, the pooled figure is unknown, not the max of the ones that
    # happened to work. ``max`` would silently ignore the gap.
    values = list(sd_by_arch.values())
    if not values or any(math.isnan(v) for v in values):
        pooled_sd = float("nan")
    else:
        pooled_sd = max(values)
    unestimated = sorted(k for k, v in sd_by_arch.items() if math.isnan(v))
    n_needed = required_seeds(pooled_sd, plan.minimum_effect_pp, plan.alpha,
                              n_tests, plan.power_target)

    # ── is the variance estimate usable at all? ────────────────────────
    # The pilot may only score ``val_id``, so its standard deviation is a proxy
    # for the primary metric's. A proxy pinned against its own ceiling carries
    # no information about a metric whose validated baseline scores zero: the
    # variance is small because the task is saturated, not because the
    # architectures are stable. Certifying power from it would be the most
    # favourable-looking error available here, so it is refused.
    means = dict(mean_by_arch or {})
    saturated = sorted(k for k, v in means.items()
                       if not math.isnan(v) and v >= PROXY_SATURATION_PP)
    proxy_saturated = bool(saturated)
    degenerate_sd = (not math.isnan(pooled_sd)) and pooled_sd == 0.0
    power_established = not (proxy_saturated or degenerate_sd or unestimated
                             or math.isnan(pooled_sd))

    architectures = [plan.primary_architecture, plan.primary_comparator,
                     plan.parameter_matched_comparator,
                     plan.flop_matched_comparator, *plan.additional_baselines]
    per_seed_seconds = sum(seconds_per_run.get(a, 0.0) for a in architectures)
    total_seconds = per_seed_seconds * n_needed
    total_bytes = bytes_per_checkpoint * len(architectures) * n_needed

    # Detectable effect at the seed count the budget actually allows.
    affordable_seeds = (int(budget_seconds // per_seed_seconds)
                        if per_seed_seconds > 0 else 0)
    from scipy import stats as sps
    z_alpha = float(sps.norm.ppf(1 - plan.alpha / (2 * n_tests)))
    z_power = float(sps.norm.ppf(plan.power_target))
    detectable_pp = ((z_alpha + z_power) * pooled_sd * math.sqrt(2 / affordable_seeds)
                     if affordable_seeds >= 2 else float("inf"))

    within_budget = (n_needed <= affordable_seeds
                     and total_seconds <= budget_seconds
                     and total_bytes <= budget_bytes)
    feasible = power_established and within_budget

    # Two different failures, kept distinct. A budget shortfall and an
    # unusable variance estimate call for different responses, and collapsing
    # them into one message would hide which one occurred.
    if feasible:
        verdict = "FEASIBLE"
    elif not power_established:
        verdict = "POWER NOT ESTABLISHED — PILOT VARIANCE ESTIMATE UNUSABLE"
    else:
        verdict = "FAF-2026-02 NOT FEASIBLE UNDER CURRENT COMPUTE BUDGET"

    return {
        "study_id": plan.study_id,
        "family_size": n_tests,
        "per_seed_sd_pp": sd_by_arch,
        "mean_by_arch_pp": means,
        "pooled_sd_pp_used": pooled_sd,
        "architectures_with_unestimated_sd": unestimated,
        "power_established": power_established,
        "within_budget": within_budget,
        "proxy_saturated": proxy_saturated,
        "proxy_saturation_threshold_pp": PROXY_SATURATION_PP,
        "architectures_at_proxy_ceiling": saturated,
        "degenerate_zero_variance": degenerate_sd,
        "why_power_not_established": (
            "" if power_established else
            ("The pilot may only score val_id, so its standard deviation is a "
             "proxy for the primary metric's. Here that proxy sits at or above "
             f"{PROXY_SATURATION_PP} pp for: {saturated}. A metric pinned "
             "against its own ceiling has no room to vary, so the small "
             "standard deviation reflects a saturated task rather than stable "
             "architectures, and it cannot bound the variance of exact match "
             "on test_ood_length — where the validated baseline scores 0.000. "
             "Certifying power from it would be the most favourable-looking "
             "error available, so it is refused."
             if proxy_saturated else
             ("Pooled standard deviation is exactly zero, which means the "
              "metric had no room to vary, not that no seeds are needed."
              if degenerate_sd else
              f"Variance could not be estimated for: {unestimated}."))),
        "minimum_effect_pp": plan.minimum_effect_pp,
        "alpha": plan.alpha,
        "power_target": plan.power_target,
        "required_seeds_per_group": n_needed,
        "architectures": architectures,
        "seconds_per_seed_all_architectures": per_seed_seconds,
        "projected_total_seconds": total_seconds,
        "projected_total_hours": total_seconds / 3600.0,
        "projected_storage_bytes": total_bytes,
        "budget_seconds": budget_seconds,
        "budget_bytes": budget_bytes,
        "affordable_seeds_within_budget": affordable_seeds,
        "detectable_effect_pp_at_affordable_seeds": detectable_pp,
        "feasible": feasible,
        "verdict": verdict,
        "note": ("The seed count is fixed by this calculation before the "
                 "confirmatory study starts. It is not reduced afterwards to "
                 "fit the budget; if the requirement exceeds the budget the "
                 "study does not run."),
        "remedy_if_power_not_established": (
            "" if power_established else
            "Re-pilot on a validation split with headroom — one drawn to be "
            "hard enough that architectures separate on it — or accept that "
            "the seed count cannot be justified from a pilot that is "
            "forbidden to touch the test split. Do not substitute the test "
            "split to obtain a variance estimate; that would destroy the "
            "confirmatory status the gate exists to protect."),
    }


# ── gate table ─────────────────────────────────────────────────────────
@dataclass
class Gate:
    gate_id: str
    requirement: str
    passed: bool
    blocking: bool
    evidence_file: str = ""
    evidence_sha256: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class GateTable:
    gates: list[Gate]

    def all_blocking_passed(self) -> bool:
        return all(g.passed for g in self.gates if g.blocking)

    def may_start_confirmatory(self) -> bool:
        """No override. Every blocking gate must pass."""
        return self.all_blocking_passed()

    def unmet(self) -> list[str]:
        return [g.gate_id for g in self.gates if g.blocking and not g.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "study_id": STUDY_ID,
            "gates": [g.to_dict() for g in self.gates],
            "all_blocking_passed": self.all_blocking_passed(),
            "may_start_confirmatory": self.may_start_confirmatory(),
            "unmet_blocking_gates": self.unmet(),
        }

    # ------------------------------------------------------------------
    @staticmethod
    def _evidence(path: Path | None) -> tuple[str, str]:
        if path and Path(path).exists():
            return str(path), hash_file(path)
        return (str(path) if path else ""), ""

    @classmethod
    def build(cls, *, quality_gate_path: Path | None,
              baseline_report: Path | None,
              pilot_report: Path | None,
              power_report: Path | None,
              freeze_path: Path | None) -> GateTable:
        def loaded(path: Path | None) -> dict[str, Any] | None:
            if path and Path(path).exists():
                try:
                    return json.loads(Path(path).read_text())
                except json.JSONDecodeError:
                    return None
            return None

        qg, base = loaded(quality_gate_path), loaded(baseline_report)
        pilot, power = loaded(pilot_report), loaded(power_report)

        gates: list[Gate] = []

        f, h = cls._evidence(quality_gate_path)
        ok = bool(qg and qg.get("passed"))
        gates.append(Gate("G1", "Code quality gate passes", ok, True, f, h,
                          "" if ok else "quality gate has not passed"))

        f, h = cls._evidence(baseline_report)
        adapter_ok = bool(base and base.get("dataset_integrity", {})
                          .get("length_split_disjoint"))
        gates.append(Gate("G2", "Benchmark adapter validated", adapter_ok, True, f, h,
                          "" if adapter_ok else "adapter integrity not demonstrated"))

        repro_ok = bool(base and base.get("summary", {}).get("pipeline_validated"))
        gates.append(Gate("G3", "Baseline reproduction succeeds", repro_ok, True, f, h,
                          "" if repro_ok else
                          "baseline has not reproduced the published pattern"))

        f, h = cls._evidence(pilot_report)
        pilot_ok = bool(pilot and pilot.get("completed"))
        gates.append(Gate("G4", "Pilot completed", pilot_ok, True, f, h,
                          "" if pilot_ok else "pilot has not completed"))

        f, h = cls._evidence(power_report)
        power_ok = bool(power and power.get("feasible"))
        if power_ok:
            reason = ""
        elif not power:
            reason = "power analysis has not run"
        else:
            reason = power.get("verdict", "")
            detail = power.get("why_power_not_established", "")
            if detail:
                reason = f"{reason} — {detail}"
        gates.append(Gate("G5", "Power analysis passes", power_ok, True, f, h,
                          reason))

        f, h = cls._evidence(freeze_path)
        freeze_ok = bool(freeze_path and Path(freeze_path).exists())
        gates.append(Gate("G6", "Final configuration frozen", freeze_ok, True, f, h,
                          "" if freeze_ok else "no freeze recorded"))

        # G7 cannot pass in this environment and must not be waived.
        gates.append(Gate(
            "G7", "External timestamp obtained", False, True, "", "",
            "git push and the GitHub API both return HTTP 403 in this "
            "environment; write access is unavailable. The freeze is locally "
            "attested only and must not be described as independently "
            "verified. See docs/FAF-2026-02/EXTERNAL_TIMESTAMP_PACKAGE.md."))

        return cls(gates=gates)

    def save(self, path: Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        payload["table_sha256"] = hash_json(payload)
        p.write_text(json.dumps(payload, indent=2) + "\n")
        return p
