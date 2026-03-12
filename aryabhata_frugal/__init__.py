"""aryabhata-frugal: Lightweight interpretable math for edge AI."""
from aryabhata_frugal.trig_approx import AryabhataSine
from aryabhata_frugal.cyclic_model import EpicyclicForecaster
from aryabhata_frugal.series_approx import (
    sqrt, cbrt, reciprocal, pi_madhava, pi_aryabhata, isqrt,
)

__version__ = "0.1.0"
__author__ = "Ankith Mashettiwar"
__all__ = [
    "AryabhataSine", "EpicyclicForecaster",
    "sqrt", "cbrt", "reciprocal", "pi_madhava", "pi_aryabhata", "isqrt",
]
