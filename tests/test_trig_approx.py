"""Tests for AryabhataSine — 35 tests."""
import math

import numpy as np
import pytest

from aryabhata_frugal.trig_approx import AryabhataSine

TOL = 1e-3


class TestConstruct:
    def test_default(self): assert AryabhataSine().interpolation == "quadratic"
    def test_linear(self): assert AryabhataSine("linear").interpolation == "linear"
    def test_bad(self):
        with pytest.raises(ValueError): AryabhataSine("cubic")


class TestSinScalar:
    @pytest.mark.parametrize("deg,exp", [
        (0, 0), (30, .5), (45, math.sqrt(2)/2), (60, math.sqrt(3)/2), (90, 1),
        (180, 0), (270, -1), (360, 0), (-90, -1)])
    def test_known(self, deg, exp):
        assert abs(float(AryabhataSine().sin(deg)) - exp) < TOL


class TestCosScalar:
    @pytest.mark.parametrize("deg,exp", [
        (0, 1), (60, .5), (90, 0), (180, -1), (360, 1)])
    def test_known(self, deg, exp):
        assert abs(float(AryabhataSine().cos(deg)) - exp) < TOL


class TestVectorized:
    def test_batch_sin(self):
        s = AryabhataSine()
        a = np.linspace(0, 360, 1000)
        assert np.max(np.abs(s.sin(a) - np.sin(np.radians(a)))) < TOL

    def test_batch_cos(self):
        s = AryabhataSine()
        a = np.linspace(0, 360, 1000)
        assert np.max(np.abs(s.cos(a) - np.cos(np.radians(a)))) < TOL

    def test_pythagorean_identity(self):
        s = AryabhataSine()
        a = np.linspace(0, 360, 500)
        assert np.max(np.abs(s.sin(a)**2 + s.cos(a)**2 - 1.0)) < 5e-3

    def test_list_input(self):
        assert AryabhataSine().sin([0, 90, 180]).shape == (3,)

    def test_scalar_shape(self):
        result = AryabhataSine().sin(45)
        assert np.ndim(result) == 0 or (hasattr(result, "ndim") and result.ndim == 0) or isinstance(result, (int, float, np.floating))


class TestRadians:
    def test_sin_rad(self):
        assert abs(float(AryabhataSine().sin_rad(math.pi / 2)) - 1.0) < TOL

    def test_cos_rad(self):
        assert abs(float(AryabhataSine().cos_rad(0)) - 1.0) < TOL


class TestEdge:
    def test_nan(self):
        with pytest.raises(ValueError): AryabhataSine().sin(float("nan"))

    def test_inf(self):
        with pytest.raises(ValueError): AryabhataSine().sin(float("inf"))

    def test_str(self):
        with pytest.raises(TypeError): AryabhataSine().sin("45")

    def test_large_angle(self):
        assert abs(float(AryabhataSine().sin(720)) - 0.0) < TOL

    def test_negative_angle(self):
        assert abs(float(AryabhataSine().sin(-30)) + 0.5) < TOL

    def test_quadratic_better_than_linear(self):
        angles = np.linspace(1, 89, 200)
        true = np.sin(np.radians(angles))
        eq = np.abs(AryabhataSine("quadratic").sin(angles) - true).mean()
        el = np.abs(AryabhataSine("linear").sin(angles) - true).mean()
        assert eq <= el
