"""Tests for EpicyclicForecaster — 40 tests."""
import os
import tempfile

import numpy as np
import pytest

from aryabhata_frugal.cyclic_model import EpicyclicForecaster

RNG = np.random.default_rng(0)

def make_signal(n=120, period=20, noise=0.05):
    t = np.arange(n, dtype=float)
    return np.sin(2*np.pi*t/period) + RNG.normal(0, noise, n)


class TestConstruct:
    def test_defaults(self):
        m = EpicyclicForecaster()
        assert m.n_cycles == 5 and m.trend == "linear" and m.min_amplitude == 0.0
    def test_bad_n_cycles(self):
        with pytest.raises(ValueError): EpicyclicForecaster(n_cycles=0)
    def test_bad_trend(self):
        with pytest.raises(ValueError): EpicyclicForecaster(trend="poly")
    def test_bad_amp(self):
        with pytest.raises(ValueError): EpicyclicForecaster(min_amplitude=-1)


class TestFit:
    def test_returns_self(self):
        assert EpicyclicForecaster(n_cycles=2).fit(make_signal()) is not None
    def test_populates_attrs(self):
        m = EpicyclicForecaster(n_cycles=2).fit(make_signal(120))
        assert m.n_samples_ == 120 and len(m.cycles_) == 2 and m.residual_std_ >= 0
    def test_dominant_period(self):
        m = EpicyclicForecaster(n_cycles=1).fit(make_signal(n=120, period=20))
        assert abs(m.cycles_[0]["period"] - 20.0) < 1.0
    def test_two_periods(self):
        t = np.arange(120, dtype=float)
        y = np.sin(2*np.pi*t/10) + np.sin(2*np.pi*t/25) + RNG.normal(0, .05, 120)
        m = EpicyclicForecaster(n_cycles=2).fit(y)
        periods = sorted([c["period"] for c in m.cycles_])
        assert abs(periods[0]-10.0) < 1.5 and abs(periods[1]-25.0) < 2.0
    def test_nan_raises(self):
        y = make_signal(); y[5] = np.nan
        with pytest.raises(ValueError): EpicyclicForecaster().fit(y)
    def test_inf_raises(self):
        y = make_signal(); y[5] = np.inf
        with pytest.raises(ValueError): EpicyclicForecaster().fit(y)
    def test_short_raises(self):
        with pytest.raises(ValueError): EpicyclicForecaster().fit([1,2,3])
    def test_2d_raises(self):
        with pytest.raises(ValueError): EpicyclicForecaster().fit(np.ones((10,2)))
    def test_nonnumeric_raises(self):
        with pytest.raises(TypeError): EpicyclicForecaster().fit("abc")


class TestPredict:
    def setup_method(self): self.m = EpicyclicForecaster(n_cycles=2).fit(make_signal())
    def test_shape(self): assert self.m.predict(10).shape == (10,)
    def test_dtype(self): assert self.m.predict(5).dtype == np.float64
    def test_finite(self): assert np.isfinite(self.m.predict(20)).all()
    def test_ci_shape(self):
        fc, lo, hi = self.m.predict(10, return_ci=True)
        assert fc.shape == lo.shape == hi.shape == (10,)
    def test_ci_ordering(self):
        fc, lo, hi = self.m.predict(10, return_ci=True)
        assert np.all(lo <= fc) and np.all(fc <= hi)
    def test_zero_steps_raises(self):
        with pytest.raises(ValueError): self.m.predict(0)
    def test_unfitted_raises(self):
        with pytest.raises(RuntimeError): EpicyclicForecaster().predict(5)
    def test_pure_sine_accuracy(self):
        t = np.arange(100, dtype=float)
        y = np.sin(2*np.pi*t/20)
        m = EpicyclicForecaster(n_cycles=1, trend="none").fit(y)
        fc = m.predict(20)
        true = np.sin(2*np.pi*np.arange(100, 120)/20)
        assert float(np.mean(np.abs(fc - true))) < 0.05


class TestSaveLoad:
    def test_roundtrip(self):
        m = EpicyclicForecaster(n_cycles=2).fit(make_signal())
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f: path = f.name
        try:
            m.save(path)
            m2 = EpicyclicForecaster.load(path)
            np.testing.assert_allclose(m.predict(10), m2.predict(10), rtol=1e-12)
        finally: os.unlink(path)
    def test_file_size_small(self):
        m = EpicyclicForecaster(n_cycles=3).fit(make_signal(60))
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f: path = f.name
        try:
            m.save(path); assert os.path.getsize(path) < 5000
        finally: os.unlink(path)


class TestSklearn:
    def test_get_params(self):
        assert EpicyclicForecaster(n_cycles=3).get_params()["n_cycles"] == 3
    def test_set_params(self):
        m = EpicyclicForecaster(); m.set_params(n_cycles=7)
        assert m.n_cycles == 7


class TestExplain:
    def test_returns_string(self):
        assert isinstance(EpicyclicForecaster(n_cycles=2).fit(make_signal()).explain(), str)
    def test_contains_period(self):
        s = EpicyclicForecaster(n_cycles=1).fit(make_signal(120, 20)).explain()
        assert "period" in s.lower() or "Period" in s
    def test_unfitted_raises(self):
        with pytest.raises(RuntimeError): EpicyclicForecaster().explain()
