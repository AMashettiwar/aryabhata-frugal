"""Tests for the statistics package."""
from __future__ import annotations

import math

import numpy as np
import pytest

from foundry.stats.analysis import (
    SuccessCriteria,
    cliffs_delta,
    cohens_d,
    compare_seeds,
    describe,
    evaluate_success,
    holm_correction,
    paired_item_permutation,
    spearman_monotonicity,
)


class TestDescriptive:
    def test_bootstrap_interval_brackets_the_mean(self):
        rng = np.random.default_rng(0)
        d = describe(rng.normal(50, 5, 40).tolist(), seed=1)
        assert d.ci_low < d.mean < d.ci_high
        assert d.n == 40

    def test_single_value_yields_no_interval_rather_than_a_fake_one(self):
        d = describe([1.0])
        assert math.isnan(d.ci_low) and d.std == 0.0


class TestEffectSizes:
    def test_cohens_d_sign_and_magnitude(self):
        a = [10, 11, 12, 11, 10]
        b = [1, 2, 3, 2, 1]
        assert cohens_d(a, b) > 2
        assert cohens_d(b, a) < -2

    def test_hedges_correction_shrinks_the_estimate(self):
        a, b = [3, 4, 5], [1, 2, 3]
        x, y = np.array(a, float), np.array(b, float)
        pooled = math.sqrt((2 * x.var(ddof=1) + 2 * y.var(ddof=1)) / 4)
        raw = (x.mean() - y.mean()) / pooled
        assert abs(cohens_d(a, b)) < abs(raw)

    def test_cliffs_delta_is_one_for_complete_dominance(self):
        assert cliffs_delta([5, 6, 7], [1, 2, 3]) == 1.0
        assert cliffs_delta([1, 2, 3], [5, 6, 7]) == -1.0
        assert cliffs_delta([1, 2, 3], [1, 2, 3]) == 0.0


class TestComparison:
    def test_detects_a_real_difference(self):
        rng = np.random.default_rng(0)
        a = rng.normal(60, 2, 8).tolist()
        b = rng.normal(50, 2, 8).tolist()
        c = compare_seeds(a, b, metric="acc", a_name="A", b_name="B")
        assert c.absolute_difference > 5
        assert c.p_value < 0.01
        assert c.diff_ci_low > 0
        assert c.cliffs_delta > 0.9

    def test_finds_nothing_when_there_is_nothing(self):
        rng = np.random.default_rng(1)
        a = rng.normal(50, 3, 8).tolist()
        b = rng.normal(50, 3, 8).tolist()
        c = compare_seeds(a, b, metric="acc", a_name="A", b_name="B")
        assert c.p_value > 0.05
        assert c.diff_ci_low < 0 < c.diff_ci_high

    def test_flags_groups_below_the_protocol_seed_minimum(self):
        c = compare_seeds([1, 2, 3], [4, 5, 6], metric="m", a_name="A", b_name="B")
        assert any("fewer than five seeds" in n for n in c.notes)

    def test_uses_welch_not_pooled_variance(self):
        """Unequal variances must not be assumed away."""
        a = [50, 50, 50, 50, 50, 50, 50, 50]
        b = [10, 90, 20, 80, 30, 70, 40, 60]
        c = compare_seeds(a, b, metric="m", a_name="A", b_name="B")
        assert c.test == "welch_t"
        assert c.p_value > 0.5   # identical means, wildly different spread


class TestHolm:
    def test_single_hypothesis_is_uncorrected(self):
        adj, rej = holm_correction([0.04])
        assert adj[0] == pytest.approx(0.04)
        assert rej[0]

    def test_step_down_ordering(self):
        adj, rej = holm_correction([0.01, 0.04, 0.03])
        # smallest p is multiplied by m=3, next by 2, last by 1
        assert adj[0] == pytest.approx(0.03)
        assert rej[0]
        assert not rej[1] and not rej[2]

    def test_adjusted_values_are_non_decreasing(self):
        ps = [0.001, 0.002, 0.003, 0.04, 0.5]
        adj, _ = holm_correction(ps)
        ordered = [adj[i] for i in sorted(range(len(ps)), key=lambda i: ps[i])]
        assert all(a <= b + 1e-12 for a, b in zip(ordered, ordered[1:]))

    def test_failed_comparisons_still_count_toward_family_size(self):
        """Dropping a NaN comparison would inflate the rest."""
        with_nan = holm_correction([0.01, float("nan"), float("nan")])[0][0]
        without = holm_correction([0.01])[0][0]
        assert with_nan == pytest.approx(0.03)
        assert without == pytest.approx(0.01)
        assert not holm_correction([0.01, float("nan")])[1][1]

    def test_once_a_hypothesis_fails_later_ones_fail_too(self):
        _, rej = holm_correction([0.001, 0.03, 0.031])
        assert rej[0] and not rej[1] and not rej[2]


class TestPairedItems:
    def test_detects_a_consistent_per_item_advantage(self):
        rng = np.random.default_rng(0)
        base = rng.random(500) < 0.5
        a = [(base | (rng.random(500) < 0.15)).astype(float) for _ in range(5)]
        b = [base.astype(float) for _ in range(5)]
        res = paired_item_permutation(a, b, n_perm=2000, seed=0)
        assert res["mean_difference"] > 0
        assert res["p_value"] < 0.01
        assert res["n_items"] == 500

    def test_no_difference_gives_a_large_p(self):
        rng = np.random.default_rng(2)
        v = [(rng.random(400) < 0.5).astype(float) for _ in range(4)]
        res = paired_item_permutation(v, list(v), n_perm=2000, seed=0)
        assert res["p_value"] > 0.5

    def test_mismatched_evaluation_sets_are_refused(self):
        with pytest.raises(ValueError, match="identical evaluation sets"):
            paired_item_permutation([np.ones(10)], [np.ones(11)])


class TestMonotonicity:
    def test_increasing_curve(self):
        r = spearman_monotonicity([1, 2, 3, 4, 6, 8], [10, 20, 30, 35, 40, 42])
        assert r["rho"] == pytest.approx(1.0)
        assert r["p_value"] < 0.05

    def test_flat_curve_is_not_monotone(self):
        r = spearman_monotonicity([1, 2, 3, 4, 6, 8], [30, 29, 31, 30, 29, 30])
        assert r["p_value"] > 0.05


class TestSuccessCriteria:
    def _passing(self):
        rng = np.random.default_rng(0)
        c = compare_seeds(rng.normal(62, 1.5, 8).tolist(),
                          rng.normal(50, 1.5, 8).tolist(),
                          metric="m", a_name="A", b_name="B")
        c.p_corrected = 0.001
        return c

    def test_all_clauses_passing_yields_support(self):
        v = evaluate_success(self._passing(), SuccessCriteria(),
                             replicated_in_families=2, ablation_supports=True,
                             budget_advantage=False)
        assert v["verdict"] == "supported"
        assert v["failed"] == []

    def test_significance_alone_is_not_enough(self):
        """A tiny but significant difference must not be reported as a finding."""
        rng = np.random.default_rng(3)
        c = compare_seeds(rng.normal(50.6, 0.05, 8).tolist(),
                          rng.normal(50.0, 0.05, 8).tolist(),
                          metric="m", a_name="A", b_name="B")
        c.p_corrected = 0.0001
        v = evaluate_success(c, SuccessCriteria(), replicated_in_families=2,
                             ablation_supports=True, budget_advantage=False)
        assert v["verdict"] == "not_supported"
        assert "meets_minimum_effect" in v["failed"]

    def test_a_budget_advantage_disqualifies(self):
        v = evaluate_success(self._passing(), SuccessCriteria(),
                             replicated_in_families=2, ablation_supports=True,
                             budget_advantage=True)
        assert "no_budget_advantage" in v["failed"]

    def test_failure_to_replicate_disqualifies(self):
        v = evaluate_success(self._passing(), SuccessCriteria(),
                             replicated_in_families=1, ablation_supports=True,
                             budget_advantage=False)
        assert "replicated_across_families" in v["failed"]

    def test_unsupported_ablations_disqualify(self):
        v = evaluate_success(self._passing(), SuccessCriteria(),
                             replicated_in_families=2, ablation_supports=False,
                             budget_advantage=False)
        assert "ablation_supports_mechanism" in v["failed"]

    def test_a_win_in_the_wrong_direction_is_not_a_win(self):
        rng = np.random.default_rng(4)
        c = compare_seeds(rng.normal(40, 1.5, 8).tolist(),
                          rng.normal(55, 1.5, 8).tolist(),
                          metric="m", a_name="A", b_name="B")
        c.p_corrected = 0.001
        v = evaluate_success(c, SuccessCriteria(), replicated_in_families=2,
                             ablation_supports=True, budget_advantage=False)
        assert "meets_minimum_effect" in v["failed"]
