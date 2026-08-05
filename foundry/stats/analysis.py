"""Significance testing, effect sizes and multiple-comparison correction.

The protocol is explicit that a p-value alone decides nothing, so the unit this
module produces is a :class:`Comparison` carrying, together: the per-seed values,
the absolute difference, a bootstrap confidence interval, two standardised
effect sizes, an uncorrected p-value from a test that does not assume equal
variances, a distribution-free confirmation, and — after correction — a verdict
against preregistered thresholds.

Two levels of analysis are supported:

* **Seed level** (primary). Each run contributes one number; the comparison is
  between two small samples of independent runs. Welch's t-test is used because
  architectures routinely differ in run-to-run variance, and the equal-variance
  assumption fails in exactly the cases where it matters most.
* **Item level** (secondary). Two architectures evaluated on byte-identical test
  items admit a paired analysis with far more power. A paired permutation test
  over items, averaged across seeds, is reported alongside — never instead of —
  the seed-level test, because item-level pairing understates the seed variance
  that dominates small-model comparisons.
"""
from __future__ import annotations

__all__ = [
    "Comparison",
    "Descriptive",
    "SuccessCriteria",
    "cliffs_delta",
    "cohens_d",
    "compare_seeds",
    "describe",
    "evaluate_success",
    "holm_correction",
    "paired_item_permutation",
    "spearman_monotonicity",
]

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike
from scipy import stats as sps


@dataclass(frozen=True)
class Descriptive:
    n: int
    mean: float
    median: float
    std: float
    ci_low: float
    ci_high: float
    values: list[float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _bootstrap_ci(values: np.ndarray, n_boot: int, alpha: float,
                  rng: np.random.Generator) -> tuple[float, float]:
    if len(values) < 2:
        return float("nan"), float("nan")
    idx = rng.integers(0, len(values), size=(n_boot, len(values)))
    means = values[idx].mean(axis=1)
    return (float(np.quantile(means, alpha / 2)),
            float(np.quantile(means, 1 - alpha / 2)))


def describe(values: ArrayLike, alpha: float = 0.05,
             n_boot: int = 10000, seed: int = 0) -> Descriptive:
    v = np.asarray(values, dtype=float).ravel()
    rng = np.random.default_rng(seed)
    lo, hi = _bootstrap_ci(v, n_boot, alpha, rng)
    return Descriptive(
        n=len(v), mean=float(v.mean()), median=float(np.median(v)),
        std=float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        ci_low=lo, ci_high=hi, values=[float(x) for x in v])


def cohens_d(a: ArrayLike, b: ArrayLike) -> float:
    """Hedges-corrected standardised mean difference (a - b)."""
    x = np.asarray(a, float).ravel()
    y = np.asarray(b, float).ravel()
    na, nb = len(x), len(y)
    if na < 2 or nb < 2:
        return float("nan")
    pooled = math.sqrt(((na - 1) * x.var(ddof=1) + (nb - 1) * y.var(ddof=1))
                       / (na + nb - 2))
    if pooled == 0:
        return float("inf") if x.mean() != y.mean() else 0.0
    d = (x.mean() - y.mean()) / pooled
    j = 1 - 3 / (4 * (na + nb) - 9)   # small-sample bias correction
    return float(d * j)


def cliffs_delta(a: ArrayLike, b: ArrayLike) -> float:
    """Non-parametric dominance in [-1, 1]. Robust to the tiny n of seed sweeps."""
    x = np.asarray(a, float).ravel()
    y = np.asarray(b, float).ravel()
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    diff = np.sign(x[:, None] - y[None, :])
    return float(diff.mean())


@dataclass
class Comparison:
    """One architecture-versus-architecture comparison on one metric."""

    name: str
    metric: str
    a_name: str
    b_name: str
    a: Descriptive
    b: Descriptive
    absolute_difference: float
    diff_ci_low: float
    diff_ci_high: float
    cohens_d: float
    cliffs_delta: float
    p_value: float
    test: str
    mannwhitney_p: float
    p_corrected: float = float("nan")
    correction: str = ""
    item_level: dict[str, float] | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["a"], d["b"] = self.a.to_dict(), self.b.to_dict()
        return d


def compare_seeds(a_values: Sequence[float], b_values: Sequence[float], *,
                  metric: str, a_name: str, b_name: str,
                  alpha: float = 0.05, n_boot: int = 10000,
                  seed: int = 0) -> Comparison:
    """Primary seed-level comparison of ``a`` against ``b``."""
    x, y = np.asarray(list(a_values), float), np.asarray(list(b_values), float)
    rng = np.random.default_rng(seed)

    if len(x) >= 2 and len(y) >= 2:
        t = sps.ttest_ind(x, y, equal_var=False)
        p, test = float(t.pvalue), "welch_t"
        mw = float(sps.mannwhitneyu(x, y, alternative="two-sided").pvalue)
    else:
        p, test, mw = float("nan"), "insufficient_seeds", float("nan")

    boot = (rng.integers(0, len(x), size=(n_boot, len(x)))
            if len(x) else None)
    if boot is not None and len(y):
        diffs = (x[boot].mean(axis=1)
                 - y[rng.integers(0, len(y), size=(n_boot, len(y)))].mean(axis=1))
        lo, hi = (float(np.quantile(diffs, alpha / 2)),
                  float(np.quantile(diffs, 1 - alpha / 2)))
    else:
        lo = hi = float("nan")

    notes: list[str] = []
    if len(x) < 5 or len(y) < 5:
        notes.append(
            f"fewer than five seeds in a group (n={len(x)} vs n={len(y)}); the "
            f"protocol's minimum is not met and this comparison is descriptive only")

    return Comparison(
        name=f"{a_name}_vs_{b_name}", metric=metric, a_name=a_name, b_name=b_name,
        a=describe(x, alpha, n_boot, seed), b=describe(y, alpha, n_boot, seed + 1),
        absolute_difference=float(x.mean() - y.mean()) if len(x) and len(y) else float("nan"),
        diff_ci_low=lo, diff_ci_high=hi,
        cohens_d=cohens_d(x, y), cliffs_delta=cliffs_delta(x, y),
        p_value=p, test=test, mannwhitney_p=mw, notes=notes)


def paired_item_permutation(a_correct: Sequence[np.ndarray],
                            b_correct: Sequence[np.ndarray],
                            n_perm: int = 10000, seed: int = 0
                            ) -> dict[str, float]:
    """Paired permutation test over test items, averaged across seeds.

    ``a_correct[i]`` and ``b_correct[i]`` are per-item 0/1 vectors from the i-th
    seed of each architecture, over the *same* items in the same order. The
    statistic is the mean per-item difference after averaging each architecture's
    correctness across its seeds; the null flips the sign of each item's
    difference independently.
    """
    if not a_correct or not b_correct:
        return {"p_value": float("nan"), "mean_difference": float("nan"), "n_items": 0}
    a = np.stack([np.asarray(v, float) for v in a_correct]).mean(axis=0)
    b = np.stack([np.asarray(v, float) for v in b_correct]).mean(axis=0)
    if a.shape != b.shape:
        raise ValueError(
            f"item-level pairing requires identical evaluation sets, got shapes "
            f"{a.shape} and {b.shape}")
    d = a - b
    obs = float(d.mean())
    rng = np.random.default_rng(seed)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(d)))
    null = (signs * d).mean(axis=1)
    p = float((np.abs(null) >= abs(obs) - 1e-12).mean())
    return {"p_value": p, "mean_difference": obs, "n_items": len(d)}


def holm_correction(p_values: Sequence[float], alpha: float = 0.05
                    ) -> tuple[list[float], list[bool]]:
    """Holm-Bonferroni step-down correction over a declared family.

    Returns ``(adjusted_p, rejected)`` in the input order. NaN p-values (from
    comparisons that could not be computed) are carried through as NaN and never
    counted as rejections, but they *do* count toward the family size — dropping
    a failed comparison from the family would inflate the rest.
    """
    m = len(p_values)
    order = sorted(range(m), key=lambda i: (math.isnan(p_values[i]), p_values[i]))
    adjusted = [float("nan")] * m
    rejected = [False] * m
    running = 0.0
    for rank, i in enumerate(order):
        p = p_values[i]
        if math.isnan(p):
            continue
        adj = min(1.0, max(running, (m - rank) * p))
        running = adj
        adjusted[i] = adj
        rejected[i] = adj <= alpha
    # Holm is step-down: once a hypothesis fails, every later one fails too.
    seen_failure = False
    for i in order:
        if math.isnan(p_values[i]):
            continue
        if seen_failure:
            rejected[i] = False
        elif not rejected[i]:
            seen_failure = True
    return adjusted, rejected


def spearman_monotonicity(x: Sequence[float], y: Sequence[float]
                          ) -> dict[str, float]:
    """Spearman correlation, for principle-strength sweeps.

    The recursion principle predicts accuracy rises with applied steps up to the
    depth the task needs. A flat or non-monotone curve is evidence against the
    mechanism, so the sweep gets its own statistic rather than an eyeball.
    """
    if len(x) < 3:
        return {"rho": float("nan"), "p_value": float("nan"), "n": len(x)}
    r = sps.spearmanr(list(x), list(y))
    return {"rho": float(r.statistic), "p_value": float(r.pvalue), "n": len(x)}


@dataclass(frozen=True)
class SuccessCriteria:
    """The preregistered bar. Every field is fixed before results are seen."""

    alpha: float = 0.05
    minimum_effect_absolute: float = 5.0      # percentage points
    minimum_cliffs_delta: float = 0.474       # conventional "large"
    minimum_seeds: int = 8
    require_ci_excludes_zero: bool = True
    require_replication_task_families: int = 2
    require_ablation_support: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def evaluate_success(primary: Comparison, criteria: SuccessCriteria, *,
                     replicated_in_families: int,
                     ablation_supports: bool | None,
                     budget_advantage: bool | None) -> dict[str, Any]:
    """Mechanically apply the preregistered success criteria.

    Deliberately not a judgement call. Each clause is evaluated separately and
    the verdict is the conjunction, so a partial result is reported as a partial
    result rather than rounded up to a finding.
    """
    checks = {
        "corrected_p_below_alpha": (
            not math.isnan(primary.p_corrected) and primary.p_corrected <= criteria.alpha),
        "ci_excludes_zero": (
            (primary.diff_ci_low > 0 or primary.diff_ci_high < 0)
            if criteria.require_ci_excludes_zero else True),
        "meets_minimum_effect": (
            abs(primary.absolute_difference) >= criteria.minimum_effect_absolute
            and primary.absolute_difference > 0),
        "meets_effect_size": (
            not math.isnan(primary.cliffs_delta)
            and primary.cliffs_delta >= criteria.minimum_cliffs_delta),
        "enough_seeds": (
            primary.a.n >= criteria.minimum_seeds
            and primary.b.n >= criteria.minimum_seeds),
        "replicated_across_families": (
            replicated_in_families >= criteria.require_replication_task_families),
        "ablation_supports_mechanism": (
            bool(ablation_supports) if criteria.require_ablation_support else True),
        "no_budget_advantage": not bool(budget_advantage),
    }
    return {
        "checks": checks,
        "failed": sorted(k for k, v in checks.items() if not v),
        "verdict": "supported" if all(checks.values()) else "not_supported",
        "criteria": criteria.to_dict(),
    }
