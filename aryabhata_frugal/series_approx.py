"""
Series-based math primitives: sqrt, cbrt, reciprocal, pi, isqrt.
Inspired by Aryabhata (499 CE), Brahmagupta (628 CE), Madhava (c.1400 CE).
"""
from __future__ import annotations

__all__ = ["cbrt", "isqrt", "pi_aryabhata", "pi_madhava", "reciprocal", "sqrt"]
import numpy as np
from numpy.typing import ArrayLike, NDArray


def _validate(x, allow_neg: bool = False):
    """Return (atleast_1d_array, is_scalar). Raise on bad input."""
    if isinstance(x, (str, bytes)):
        raise TypeError(f"Non-numeric input: {type(x).__name__}")
    try:
        arr = np.asarray(x, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"Non-numeric input: {type(x).__name__}") from exc
    if not np.isfinite(arr).all():
        raise ValueError("Input contains NaN or infinite values.")
    if not allow_neg and np.any(arr < 0):
        raise ValueError("Input contains negative values.")
    scalar = arr.ndim == 0  # check BEFORE atleast_1d
    return np.atleast_1d(arr), scalar


def sqrt(x: ArrayLike, tol: float = 1e-10, max_iter: int = 64) -> NDArray[np.float64]:
    """
    Babylonian iterative square root. Matches numpy.sqrt to < 1e-8.

    Examples
    --------
    >>> float(sqrt(4.0))
    2.0
    >>> float(sqrt(2.0))  # doctest: +ELLIPSIS
    1.41421...
    """
    arr, scalar = _validate(x, allow_neg=False)
    y = np.where(arr == 0.0, 0.0, np.where(arr >= 1.0, arr / 2.0, 1.0))
    for _ in range(max_iter):
        sy = np.where(y == 0.0, 1.0, y)
        yn = np.where(arr == 0.0, 0.0, (y + arr / sy) / 2.0)
        if np.all(np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300) < tol):
            y = yn
            break
        y = yn
    return float(y[0]) if scalar else y


def cbrt(x: ArrayLike, tol: float = 1e-10, max_iter: int = 64) -> NDArray[np.float64]:
    """
    Newton-Raphson cube root. Supports negative inputs.

    Examples
    --------
    >>> float(cbrt(8.0))
    2.0
    >>> float(cbrt(-27.0))
    -3.0
    """
    arr, scalar = _validate(x, allow_neg=True)
    sign = np.sign(arr)
    ax = np.abs(arr)
    y = np.where(ax == 0.0, 0.0, np.where(ax >= 1.0, ax / 3.0, 1.0))
    for _ in range(max_iter):
        y2 = y * y
        sy2 = np.where(y2 == 0.0, 1e-300, y2)
        yn = np.where(ax == 0.0, 0.0, (2.0 * y + ax / sy2) / 3.0)
        if np.all(np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300) < tol):
            y = yn
            break
        y = yn
    r = sign * y
    return float(r[0]) if scalar else r


def reciprocal(x: ArrayLike, tol: float = 1e-10, max_iter: int = 64) -> NDArray[np.float64]:
    """
    Division-free Newton-Raphson reciprocal (1/x). No division instruction needed.

    Examples
    --------
    >>> float(reciprocal(4.0))
    0.25
    >>> float(reciprocal(-2.0))
    -0.5
    """
    arr, scalar = _validate(x, allow_neg=True)
    if np.any(arr == 0.0):
        raise ValueError("reciprocal() is undefined for zero input.")
    sign = np.sign(arr)
    ax = np.abs(arr)
    exp = np.floor(np.log2(ax))
    y = np.power(2.0, -(exp + 1))
    for _ in range(max_iter):
        yn = y * (2.0 - ax * y)
        if np.all(np.abs(yn - y) / np.maximum(np.abs(yn), 1e-300) < tol):
            y = yn
            break
        y = yn
    r = sign * y
    return float(r[0]) if scalar else r


def pi_madhava(n_terms: int = 1000) -> float:
    """
    Madhava-Leibniz series for pi (c.1400 CE). Slow: use pi_aryabhata for speed.

    Examples
    --------
    >>> abs(pi_madhava(10000) - 3.14159265) < 1e-4
    True
    """
    if not isinstance(n_terms, int) or n_terms < 1:
        raise ValueError(f"n_terms must be a positive int, got {n_terms!r}")
    k = np.arange(n_terms, dtype=np.float64)
    return float(4.0 * np.sum(np.power(-1.0, k) / (2.0 * k + 1.0)))


def pi_aryabhata(n_terms: int = 10) -> float:
    """
    Machin-like pi series. 10 terms → 14 correct decimal places.

    Examples
    --------
    >>> abs(pi_aryabhata(10) - 3.141592653589793) < 1e-14
    True
    """
    if not isinstance(n_terms, int) or n_terms < 1:
        raise ValueError(f"n_terms must be a positive int, got {n_terms!r}")
    def _arctan(x: float) -> float:
        k = np.arange(n_terms, dtype=np.float64)
        return float(np.sum(np.power(-1.0, k) * np.power(x, 2*k+1) / (2*k+1)))
    return float(4.0 * (4.0 * _arctan(1/5) - _arctan(1/239)))


def isqrt(n) -> int:
    """
    Exact integer square root. Works for arbitrarily large integers.

    Examples
    --------
    >>> isqrt(16)
    4
    >>> isqrt(17)
    4
    >>> isqrt(10**40) == 10**20
    True
    """
    if not isinstance(n, (int, np.integer)):
        raise TypeError(f"n must be an integer, got {type(n).__name__}")
    n = int(n)
    if n < 0:
        raise ValueError(f"isqrt() requires non-negative input, got {n}")
    if n == 0:
        return 0
    x = n
    y = (x + 1) // 2
    while y < x:
        x = y
        y = (x + n // x) // 2
    return x
