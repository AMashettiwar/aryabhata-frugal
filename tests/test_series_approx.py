"""Tests for series_approx — 55 tests."""
import math

import numpy as np
import pytest

from aryabhata_frugal.series_approx import (
    cbrt,
    isqrt,
    pi_aryabhata,
    pi_madhava,
    reciprocal,
    sqrt,
)

TOL = 1e-8


class TestSqrt:
    @pytest.mark.parametrize("x,exp", [
        (0, 0), (1, 1), (4, 2), (9, 3), (16, 4),
        (2, math.sqrt(2)), (0.25, 0.5)])
    def test_known(self, x, exp):
        assert abs(float(sqrt(x)) - exp) < TOL

    def test_array(self):
        np.testing.assert_allclose(sqrt(np.array([0., 1., 4., 9., 16.])),
                                   [0, 1, 2, 3, 4], atol=TOL)
    def test_list(self):
        np.testing.assert_allclose(sqrt([1., 4., 9.]), [1, 2, 3], atol=TOL)
    def test_large(self):
        assert abs(float(sqrt(1e12)) - 1e6) < 1e-3
    def test_small(self):
        assert abs(float(sqrt(1e-8)) - 1e-4) < TOL
    def test_vs_numpy(self):
        x = np.random.default_rng(0).uniform(0, 1e6, 500)
        np.testing.assert_allclose(sqrt(x), np.sqrt(x), rtol=1e-8)
    def test_negative_raises(self):
        with pytest.raises(ValueError): sqrt(-1.0)
    def test_nan_raises(self):
        with pytest.raises(ValueError): sqrt(float("nan"))
    def test_inf_raises(self):
        with pytest.raises(ValueError): sqrt(float("inf"))
    def test_str_raises(self):
        with pytest.raises(TypeError): sqrt("x")
    def test_nonneg(self):
        assert np.all(sqrt(np.linspace(0, 100, 200)) >= 0)
    def test_scalar_float(self):
        assert isinstance(float(sqrt(4.0)), float)
    def test_empty(self):
        assert sqrt(np.array([])).shape == (0,)


class TestCbrt:
    @pytest.mark.parametrize("x,exp", [
        (0, 0), (1, 1), (8, 2), (27, 3), (64, 4),
        (-1, -1), (-8, -2), (-27, -3), (0.125, 0.5)])
    def test_known(self, x, exp):
        assert abs(float(cbrt(x)) - exp) < TOL

    def test_array(self):
        np.testing.assert_allclose(cbrt(np.array([0., 1., 8., 27., 64.])),
                                   [0, 1, 2, 3, 4], atol=TOL)
    def test_neg_array(self):
        np.testing.assert_allclose(cbrt(np.array([-1., -8., -27.])),
                                   [-1, -2, -3], atol=TOL)
    def test_sign(self):
        assert float(cbrt(-64.0)) < 0
    def test_large_pos(self):
        assert abs(float(cbrt(1e9)) - 1000.0) < TOL
    def test_large_neg(self):
        assert abs(float(cbrt(-1e9)) + 1000.0) < TOL
    def test_vs_numpy(self):
        x = np.random.default_rng(1).uniform(-1000, 1000, 300)
        np.testing.assert_allclose(cbrt(x), np.cbrt(x), rtol=1e-8)
    def test_nan_raises(self):
        with pytest.raises(ValueError): cbrt(float("nan"))
    def test_str_raises(self):
        with pytest.raises(TypeError): cbrt("x")


class TestReciprocal:
    @pytest.mark.parametrize("x,exp", [
        (1, 1), (2, 0.5), (4, 0.25), (8, 0.125),
        (-2, -0.5), (0.5, 2), (0.25, 4)])
    def test_known(self, x, exp):
        assert abs(float(reciprocal(x)) - exp) < TOL

    def test_array(self):
        np.testing.assert_allclose(reciprocal(np.array([1., 2., 4., 8.])),
                                   [1, .5, .25, .125], atol=TOL)
    def test_neg(self):
        np.testing.assert_allclose(reciprocal(np.array([-1., -2., -4.])),
                                   [-1, -.5, -.25], atol=TOL)
    def test_identity(self):
        x = np.random.default_rng(2).uniform(.01, 1000, 200)
        np.testing.assert_allclose(reciprocal(x) * x, 1.0, atol=1e-7)
    def test_zero_raises(self):
        with pytest.raises(ValueError): reciprocal(0.0)
    def test_nan_raises(self):
        with pytest.raises(ValueError): reciprocal(float("nan"))
    def test_str_raises(self):
        with pytest.raises(TypeError): reciprocal("x")


class TestPiMadhava:
    def test_converges(self): assert abs(pi_madhava(10_000) - math.pi) < 1e-4
    def test_one_term(self): assert pi_madhava(1) == 4.0
    def test_two_terms(self): assert abs(pi_madhava(2) - 8/3) < 1e-12
    def test_more_better(self):
        assert abs(pi_madhava(10000) - math.pi) < abs(pi_madhava(1000) - math.pi)
    def test_float(self): assert isinstance(pi_madhava(10), float)
    def test_zero_raises(self):
        with pytest.raises(ValueError): pi_madhava(0)
    def test_neg_raises(self):
        with pytest.raises(ValueError): pi_madhava(-1)


class TestPiAryabhata:
    def test_high_precision(self): assert abs(pi_aryabhata(10) - math.pi) < 1e-14
    def test_5_terms(self): assert abs(pi_aryabhata(5) - math.pi) < 1e-7
    def test_faster(self):
        assert abs(pi_aryabhata(10) - math.pi) < abs(pi_madhava(10) - math.pi)
    def test_float(self): assert isinstance(pi_aryabhata(5), float)
    def test_zero_raises(self):
        with pytest.raises(ValueError): pi_aryabhata(0)
    def test_one_term_close(self): assert abs(pi_aryabhata(1) - math.pi) < 0.1


class TestIsqrt:
    @pytest.mark.parametrize("n,exp", [
        (0, 0), (1, 1), (3, 1), (4, 2), (8, 2),
        (9, 3), (15, 3), (16, 4), (25, 5)])
    def test_known(self, n, exp): assert isqrt(n) == exp
    def test_perfect_squares(self):
        for k in range(100): assert isqrt(k*k) == k
    def test_floor_property(self):
        for n in range(200):
            k = isqrt(n); assert k*k <= n < (k+1)**2
    def test_large(self): assert isqrt(10**40) == 10**20
    def test_huge_perfect(self): assert isqrt((10**18)**2) == 10**18
    def test_returns_int(self): assert isinstance(isqrt(16), int)
    def test_numpy_int(self): assert isqrt(np.int64(9)) == 3
    def test_neg_raises(self):
        with pytest.raises(ValueError): isqrt(-1)
    def test_float_raises(self):
        with pytest.raises(TypeError): isqrt(4.0)
    def test_str_raises(self):
        with pytest.raises(TypeError): isqrt("x")
