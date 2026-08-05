"""Vectorized sine/cosine via Aryabhata's 24-point jya table (499 CE)."""
from __future__ import annotations

__all__ = ["AryabhataSine"]
import numpy as np
from numpy.typing import ArrayLike, NDArray

_DIFFS = np.array([225,224,222,219,215,210,205,199,191,183,
                   174,164,154,143,131,119,106, 93, 79, 65,
                    51, 37, 22,  7], dtype=np.float64)
_JYA_TABLE:  NDArray[np.float64] = np.concatenate([[0.0], np.cumsum(_DIFFS)/3438.0])
_ANGLES_DEG: NDArray[np.float64] = np.array([k*3.75 for k in range(25)], dtype=np.float64)


class AryabhataSine:
    """
    Vectorized sine/cosine via Aryabhata's jya table.

    Parameters
    ----------
    interpolation : {'linear', 'quadratic'}, default='quadratic'
    """
    __slots__ = ("_interp",)

    def __init__(self, interpolation: str = "quadratic") -> None:
        if interpolation not in {"linear", "quadratic"}:
            raise ValueError(
                f"interpolation must be 'linear' or 'quadratic', got {interpolation!r}"
            )
        self._interp = interpolation

    @property
    def interpolation(self) -> str:
        return self._interp

    def sin(self, x: ArrayLike) -> NDArray[np.float64]:
        """Sine of angle(s) in degrees."""
        arr, scalar = self._validate(x)
        out = self._compute(arr)
        return out[0] if scalar else out

    def cos(self, x: ArrayLike) -> NDArray[np.float64]:
        """Cosine of angle(s) in degrees. Uses cos(x)=sin(90-x)."""
        arr, scalar = self._validate(x)
        out = self._compute(90.0 - arr)
        return out[0] if scalar else out

    def sin_rad(self, x: ArrayLike) -> NDArray[np.float64]:
        """Sine of angle(s) in radians."""
        return self.sin(np.asarray(x, dtype=np.float64) * (180.0 / np.pi))

    def cos_rad(self, x: ArrayLike) -> NDArray[np.float64]:
        """Cosine of angle(s) in radians."""
        return self.cos(np.asarray(x, dtype=np.float64) * (180.0 / np.pi))

    def _validate(self, x):
        # Reject strings and non-numeric types explicitly
        if isinstance(x, (str, bytes)):
            raise TypeError(f"Input must be numeric. Got: {type(x).__name__}")
        try:
            arr = np.asarray(x, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"Input must be numeric. Got: {type(x).__name__}") from exc
        if not np.isfinite(arr).all():
            raise ValueError("Input contains NaN or infinite values.")
        scalar = arr.ndim == 0  # check BEFORE atleast_1d
        return np.atleast_1d(arr), scalar

    def _compute(self, x: NDArray[np.float64]) -> NDArray[np.float64]:
        x = x % 360.0
        sign = np.where(x > 180.0, -1.0, 1.0)
        x = np.where(x > 180.0, 360.0 - x, x)
        x = np.where(x > 90.0, 180.0 - x, x)
        idx = np.clip(np.searchsorted(_ANGLES_DEG, x, side="right"), 1, 24)
        x0, x1 = _ANGLES_DEG[idx-1], _ANGLES_DEG[idx]
        y0, y1 = _JYA_TABLE[idx-1], _JYA_TABLE[idx]
        t = (x - x0) / np.where(x1 == x0, 1.0, x1 - x0)
        if self._interp == "quadratic":
            y2 = _JYA_TABLE[np.clip(idx+1, 0, 24)]
            out = y0 + t*(y1-y0) + 0.5*t*(t-1.0)*(y2 - 2.0*y1 + y0)
        else:
            out = y0 + t*(y1-y0)
        return sign * out
