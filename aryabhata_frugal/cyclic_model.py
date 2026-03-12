"""Interpretable periodic forecaster using FFT epicyclic decomposition."""
from __future__ import annotations
__all__ = ["EpicyclicForecaster"]
import json
from typing import Optional
import numpy as np
from numpy.typing import ArrayLike, NDArray


class EpicyclicForecaster:
    """
    FFT-based interpretable time-series forecaster.

    Parameters
    ----------
    n_cycles : int, default=5
    trend : {'linear', 'none'}, default='linear'
    min_amplitude : float, default=0.0
    """
    def __init__(self, n_cycles=5, trend="linear", min_amplitude=0.0):
        if not isinstance(n_cycles, int) or n_cycles < 1:
            raise ValueError(f"n_cycles must be a positive int, got {n_cycles!r}")
        if trend not in {"linear", "none"}:
            raise ValueError(f"trend must be 'linear' or 'none', got {trend!r}")
        if min_amplitude < 0:
            raise ValueError(f"min_amplitude must be >= 0, got {min_amplitude!r}")
        self.n_cycles = n_cycles
        self.trend = trend
        self.min_amplitude = min_amplitude
        self.cycles_ = []
        self.trend_slope_ = 0.0
        self.trend_intercept_ = 0.0
        self.n_samples_ = 0
        self.residual_std_ = 0.0
        self._is_fitted = False

    def __repr__(self):
        return (f"EpicyclicForecaster(n_cycles={self.n_cycles}, "
                f"trend='{self.trend}', min_amplitude={self.min_amplitude})")

    def get_params(self, deep=True):
        return {"n_cycles": self.n_cycles, "trend": self.trend,
                "min_amplitude": self.min_amplitude}

    def set_params(self, **p):
        for k, v in p.items(): setattr(self, k, v)
        return self

    def fit(self, y):
        y_arr = self._vs(y, 4)
        n = len(y_arr); self.n_samples_ = n
        t = np.arange(n, dtype=np.float64)
        if self.trend == "linear":
            sl, ic = np.polyfit(t, y_arr, 1)
        else:
            sl, ic = 0.0, float(np.mean(y_arr))
        self.trend_slope_ = float(sl); self.trend_intercept_ = float(ic)
        det = y_arr - (sl * t + ic)
        fv = np.fft.rfft(det); fr = np.fft.rfftfreq(n)
        amp = np.abs(fv) * 2.0 / n; ph = np.angle(fv)
        mask = (fr > 0) & (fr < 0.5)
        vi = np.where(mask)[0]
        ri = vi[np.argsort(amp[vi])[::-1]]
        std = float(np.std(det)) if np.std(det) > 0 else 1.0
        self.cycles_ = []
        for rk, idx in enumerate(ri):
            a = float(amp[idx]); ra = a / std
            if ra < self.min_amplitude: continue
            self.cycles_.append({"rank": rk+1, "freq": float(fr[idx]),
                                  "period": float(1.0/fr[idx]), "amplitude": a,
                                  "phase_rad": float(ph[idx]), "rel_amplitude": ra})
            if len(self.cycles_) >= self.n_cycles: break
        self.residual_std_ = float(np.std(y_arr - self._rec(t)))
        self._is_fitted = True
        return self

    def predict(self, steps, return_ci=False, ci_level=1.96):
        self._cf()
        if steps < 1: raise ValueError(f"steps >= 1 required, got {steps!r}")
        tf = np.arange(self.n_samples_, self.n_samples_ + steps, dtype=np.float64)
        fc = self._rec(tf)
        if return_ci:
            m = ci_level * self.residual_std_
            return fc, fc - m, fc + m
        return fc

    def explain(self, top_n=None):
        self._cf()
        cs = self.cycles_[:top_n or len(self.cycles_)]
        lines = [
            "=== EpicyclicForecaster — Cycle Decomposition ===",
            f"  Signal length  : {self.n_samples_} samples",
            f"  Trend          : slope={self.trend_slope_:+.4f}, intercept={self.trend_intercept_:+.4f}",
            f"  Residual std   : {self.residual_std_:.4f}",
            f"  Cycles fitted  : {len(self.cycles_)}", "",
            f"  {'Rank':<5} {'Period':<20} {'Amplitude':<14} {'Rel Amp':<14} {'Phase (rad)'}",
            "  " + "-"*68,
        ]
        for c in cs:
            lines.append(f"  {c['rank']:<5} {c['period']:<20.2f} {c['amplitude']:<14.4f}"
                         f" {c['rel_amplitude']:<14.3f} {c['phase_rad']:.4f}")
        lines += ["", "  forecast(t) = trend(t) + Σ amplitude_k × cos(2π×freq_k×t + phase_k)"]
        return "\n".join(lines)

    def score(self, y):
        self._cf(); arr = self._vs(y, 1); fc = self.predict(len(arr))
        ss_r = float(np.sum((arr - fc)**2)); ss_t = float(np.sum((arr - np.mean(arr))**2))
        return 1.0 - ss_r / ss_t if ss_t > 0 else 0.0

    def save(self, path):
        self._cf()
        with open(path, "w") as f:
            json.dump({"n_cycles": self.n_cycles, "trend": self.trend,
                       "min_amplitude": self.min_amplitude,
                       "trend_slope_": self.trend_slope_,
                       "trend_intercept_": self.trend_intercept_,
                       "n_samples_": self.n_samples_,
                       "residual_std_": self.residual_std_,
                       "cycles_": self.cycles_}, f, indent=2)

    @classmethod
    def load(cls, path):
        with open(path) as f: s = json.load(f)
        m = cls(s["n_cycles"], s["trend"], s["min_amplitude"])
        for k in ["trend_slope_","trend_intercept_","n_samples_","residual_std_","cycles_"]:
            setattr(m, k, s[k])
        m._is_fitted = True
        return m

    def _rec(self, t):
        out = self.trend_slope_ * t + self.trend_intercept_
        for c in self.cycles_:
            out = out + c["amplitude"] * np.cos(2.0*np.pi*c["freq"]*t + c["phase_rad"])
        return out

    def _cf(self):
        if not self._is_fitted: raise RuntimeError("Call fit() first.")

    @staticmethod
    def _vs(y, min_len):
        if isinstance(y, (str, bytes)):
            raise TypeError(f"Non-numeric: {type(y).__name__}")
        try: arr = np.asarray(y, dtype=np.float64)
        except: raise TypeError(f"Non-numeric: {type(y).__name__}")
        if arr.ndim != 1: raise ValueError(f"y must be 1-D, got shape {arr.shape}")
        if len(arr) < min_len: raise ValueError(f"Need >= {min_len} samples, got {len(arr)}")
        if not np.isfinite(arr).all(): raise ValueError("NaN or inf in y")
        return arr
