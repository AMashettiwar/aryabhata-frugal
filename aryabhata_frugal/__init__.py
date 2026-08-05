"""aryabhata-frugal: Lightweight interpretable math for edge AI."""
from aryabhata_frugal.cyclic_model import EpicyclicForecaster
from aryabhata_frugal.series_approx import (
    cbrt,
    isqrt,
    pi_aryabhata,
    pi_madhava,
    reciprocal,
    sqrt,
)
from aryabhata_frugal.trig_approx import AryabhataSine

__version__ = "0.1.0"
__author__ = "Ankith Mashettiwar"
__all__ = [
    "AryabhataSine",
    "EpicyclicForecaster",
    "cbrt",
    "isqrt",
    "pi_aryabhata",
    "pi_madhava",
    "reciprocal",
    "sqrt",
]
