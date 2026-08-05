"""Parameter and FLOP accounting, and the matched-budget baseline generator.

The scientific protocol forbids comparing a proposal against a baseline that
had less compute. Enforcing that requires measuring, not estimating: analytic
FLOP formulas drift from implementations, and the drift always seems to favour
whoever wrote the formula. Everything here measures the compiled module.

Two budgets are tracked because they cannot in general be equalised at once.
Weight tying reduces parameters at fixed FLOPs, so a weight-tied proposal
compared against a parameter-matched baseline is being given a FLOP advantage,
and compared against a FLOP-matched baseline is being given a parameter
disadvantage. The protocol's answer is to report against *both*, and
:func:`match_budget` builds each one.
"""
from __future__ import annotations

__all__ = [
    "BudgetReport",
    "count_parameters",
    "measure_flops",
    "budget_report",
    "match_budget",
    "MatchResult",
]

from dataclasses import asdict, dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

try:  # torch >= 2.1
    from torch.utils.flop_counter import FlopCounterMode
    _HAVE_FLOP_COUNTER = True
except ImportError:  # pragma: no cover - older torch
    _HAVE_FLOP_COUNTER = False


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """Count parameters, counting each shared tensor exactly once.

    ``nn.Module.parameters()`` already de-duplicates shared tensors, but tied
    weights reached through different attribute paths on separately constructed
    submodules can slip through, so identity is checked explicitly. This matters
    here: weight tying is the mechanism under test.
    """
    seen: Dict[int, int] = {}
    for p in module.parameters():
        if trainable_only and not p.requires_grad:
            continue
        seen[id(p)] = p.numel()
    return sum(seen.values())


def measure_flops(module: nn.Module,
                  step_fn: Callable[[nn.Module], torch.Tensor],
                  include_backward: bool = True) -> int:
    """Measure FLOPs for one call of ``step_fn``.

    ``step_fn(module)`` must return a scalar loss. With ``include_backward`` the
    backward pass is counted too, giving a per-optimiser-step training cost.
    Returns 0 when the counter is unavailable; callers must treat 0 as "unknown"
    rather than "free".
    """
    if not _HAVE_FLOP_COUNTER:  # pragma: no cover
        return 0
    was_training = module.training
    module.train(include_backward)
    module.zero_grad(set_to_none=True)
    with FlopCounterMode(display=False) as counter:
        loss = step_fn(module)
        if include_backward:
            loss.backward()
    module.zero_grad(set_to_none=True)
    module.train(was_training)
    return int(counter.get_total_flops())


@dataclass(frozen=True)
class BudgetReport:
    """Measured cost of a model, as reported alongside every result."""

    params: int
    train_flops_per_step: int
    inference_flops_per_example: int
    batch_size: int
    seq_len: int

    def train_flops_total(self, steps: int) -> int:
        return self.train_flops_per_step * steps

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def budget_report(module: nn.Module,
                  train_step_fn: Callable[[nn.Module], torch.Tensor],
                  infer_fn: Callable[[nn.Module], torch.Tensor],
                  batch_size: int, seq_len: int) -> BudgetReport:
    train_flops = measure_flops(module, train_step_fn, include_backward=True)
    with torch.no_grad():
        infer_flops = measure_flops(
            module, lambda m: infer_fn(m).sum(), include_backward=False)
    return BudgetReport(
        params=count_parameters(module),
        train_flops_per_step=train_flops,
        inference_flops_per_example=infer_flops // max(batch_size, 1),
        batch_size=batch_size,
        seq_len=seq_len,
    )


@dataclass(frozen=True)
class MatchResult:
    """Outcome of a budget search, including how well it actually matched."""

    knob: str
    value: int
    achieved: int
    target: int
    relative_error: float
    within_tolerance: bool
    trace: List[Tuple[int, int]]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def match_budget(build_fn: Callable[[int], nn.Module],
                 measure_fn: Callable[[nn.Module], int],
                 target: int,
                 knob: str,
                 lo: int,
                 hi: int,
                 tolerance: float = 0.05,
                 step: int = 1,
                 prefer: str = "not_less_than") -> MatchResult:
    """Search a single integer knob so a model's budget matches ``target``.

    Used to build the parameter-matched and FLOP-matched baselines required by
    the protocol. ``build_fn(v)`` must construct a model at knob value ``v``, and
    ``measure_fn`` must return the budget being matched (parameters or FLOPs).
    The budget must be monotone non-decreasing in the knob; every evaluation is
    recorded in ``trace`` so a poor match is visible in the results table rather
    than hidden behind a single number.

    ``step`` quantises the knob (e.g. width must stay divisible by head count).
    Quantisation means an exact match is usually unreachable, so ``prefer``
    decides which way to round:

    ``"not_less_than"``  (default) choose the smallest knob value whose budget is
                         at least the target. Rounding in the baseline's favour
                         means a proposal that still wins cannot be accused of
                         having been handed a budget advantage by rounding.
    ``"nearest"``        choose the closest budget in either direction.
    """
    if lo > hi:
        raise ValueError(f"empty search range [{lo}, {hi}]")
    if prefer not in ("not_less_than", "nearest"):
        raise ValueError(f"prefer must be 'not_less_than' or 'nearest', got {prefer!r}")

    def quantise(v: int) -> int:
        return max(lo, min(hi, (v // step) * step))

    trace: List[Tuple[int, int]] = []

    def evaluate(v: int) -> int:
        got = measure_fn(build_fn(v))
        trace.append((v, got))
        return got

    a, b = quantise(lo), quantise(hi)
    evaluate(a)
    evaluate(b)
    while b - a > step:
        mid = quantise(a + (b - a) // 2)
        if mid in (a, b):
            break
        if evaluate(mid) < target:
            a = mid
        else:
            b = mid

    if prefer == "not_less_than":
        feasible = [(v, got) for v, got in trace if got >= target]
        if feasible:
            best_v, best_got = min(feasible, key=lambda p: p[1])
        else:  # target unreachable inside [lo, hi]; fall back to the closest
            best_v, best_got = min(trace, key=lambda p: abs(p[1] - target))
    else:
        best_v, best_got = min(trace, key=lambda p: abs(p[1] - target))

    rel = abs(best_got - target) / max(target, 1)
    return MatchResult(
        knob=knob, value=best_v, achieved=best_got, target=target,
        relative_error=rel, within_tolerance=rel <= tolerance, trace=trace,
    )
