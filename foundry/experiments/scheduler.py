"""Learning-rate schedule as an explicit stateful object.

The first study computed the learning rate from a free function, so there was no
scheduler state to record and a resumed run could not restore its position on
the schedule. This class holds its own step counter, serialises it, and restores
it — which is what makes interruption recovery produce the same trajectory as an
uninterrupted run.
"""
from __future__ import annotations

__all__ = ["CosineWithWarmup"]

import math
from typing import Any


class CosineWithWarmup:
    """Linear warmup then cosine decay to zero, stepped once per update."""

    def __init__(self, base_lr: float, total_steps: int, warmup_frac: float = 0.1):
        if total_steps < 1:
            raise ValueError(f"total_steps must be >= 1, got {total_steps}")
        self.base_lr = base_lr
        self.total_steps = total_steps
        self.warmup_frac = warmup_frac
        self.warmup_steps = max(1, int(warmup_frac * total_steps))
        self.step_count = 0

    def lr_at(self, step: int) -> float:
        if step < self.warmup_steps:
            return self.base_lr * (step + 1) / self.warmup_steps
        progress = (step - self.warmup_steps) / max(1, self.total_steps - self.warmup_steps)
        return self.base_lr * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    def current_lr(self) -> float:
        return self.lr_at(self.step_count)

    def step(self) -> float:
        lr = self.current_lr()
        self.step_count += 1
        return lr

    # ------------------------------------------------------------------
    def config(self) -> dict[str, Any]:
        """Static description, recorded in every run."""
        return {
            "type": "cosine_with_linear_warmup",
            "base_lr": self.base_lr,
            "total_steps": self.total_steps,
            "warmup_frac": self.warmup_frac,
            "warmup_steps": self.warmup_steps,
            "final_lr": 0.0,
        }

    def state_dict(self) -> dict[str, Any]:
        return {**self.config(), "step_count": self.step_count}

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.base_lr = state["base_lr"]
        self.total_steps = state["total_steps"]
        self.warmup_frac = state["warmup_frac"]
        self.warmup_steps = state["warmup_steps"]
        self.step_count = state["step_count"]
