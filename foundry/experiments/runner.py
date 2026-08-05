"""Seeded experiment runner with budget accounting.

One function, :func:`run_experiment`, trains one spec on one task with one seed
and returns a fully self-describing :class:`RunResult`. Everything the protocol
requires to be reported is produced here rather than reconstructed later:
per-seed metrics, per-difficulty breakdowns, calibration, sample efficiency,
measured training and inference FLOPs, wall time, and the per-item correctness
vector that the paired statistical tests consume.

Fairness invariants enforced by construction
--------------------------------------------
* **Identical data.** Splits are built from ``data_seed``, which is a property of
  the *study*, not of the run. Two architectures at the same seed see identical
  training items in identical order.
* **Identical budget.** ``steps`` and ``batch_size`` are shared, so training
  tokens are equal by construction; the number of optimiser updates is equal;
  and the optimiser, schedule, clipping and label smoothing are shared.
* **Identical loss.** Auxiliary terms exist for all models. Baselines return
  zero for them, so no model gets an objective the others were denied.
* **Blind model selection.** Checkpoint selection and hyper-parameter selection
  use ``val_id`` only. No out-of-distribution split is ever read before the
  final evaluation.
"""
from __future__ import annotations

__all__ = ["TrainConfig", "RunResult", "run_experiment", "evaluate"]

import json
import math
import platform
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from foundry.archspec.compiler import compile_spec
from foundry.archspec.estimator import count_parameters, measure_flops
from foundry.archspec.spec import ArchSpec
from foundry.benchmarks.base import Benchmark, Split


@dataclass
class TrainConfig:
    """Training budget. Shared verbatim by every architecture in a comparison."""

    steps: int = 1000
    batch_size: int = 32
    lr: float = 1.5e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    #: Weight on the proposal's ponder cost. Zero for models without halting.
    ponder_weight: float = 1e-3
    #: Multiplier on the model's own consistency term.
    consistency_weight: float = 1.0
    eval_every: int = 200
    #: Training accuracy below this at the end of training marks the run
    #: divergent. Declared before running; applied identically to all models.
    divergence_train_acc: float = 0.15
    #: Depths at which to re-evaluate the trained model with its halting policy
    #: overridden. This is the direct intervention on the recursion mechanism:
    #: if depth is what produces a gain, forcing fewer steps must destroy it.
    #: Applied to every architecture; models with no adaptive depth simply
    #: ignore the override, which is itself recorded.
    intervention_steps: Sequence[int] = (1, 2, 4, 8)
    intervention_split: str = "test_ood_deep"
    device: str = "cpu"
    threads: int = 1

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class RunResult:
    """Everything one run produced. Serialisable; this is the unit of record."""

    spec_name: str
    spec_hash: str
    task_name: str
    seed: int
    data_seed: int
    metrics: Dict[str, float]
    per_difficulty: Dict[str, Dict[str, float]]
    history: List[Dict[str, float]]
    params: int
    train_flops_per_step: int
    train_flops_total: int
    inference_flops_per_example: int
    wall_time_s: float
    diverged: bool
    divergence_reason: str = ""
    #: split name -> per-item correctness, for paired tests. Not serialised.
    per_item: Dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    config: Dict[str, Any] = field(default_factory=dict)
    environment: Dict[str, str] = field(default_factory=dict)

    def to_dict(self, include_per_item: bool = False) -> Dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k != "per_item"}
        if include_per_item:
            d["per_item"] = {k: v.to(torch.uint8).tolist()
                             for k, v in self.per_item.items()}
        return d


def _lr_at(step: int, cfg: TrainConfig) -> float:
    warmup = max(1, int(cfg.warmup_frac * cfg.steps))
    if step < warmup:
        return cfg.lr * (step + 1) / warmup
    prog = (step - warmup) / max(1, cfg.steps - warmup)
    return cfg.lr * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))


def _loss(logits: torch.Tensor, y: torch.Tensor,
          y_valid: Optional[torch.Tensor], label_smoothing: float) -> torch.Tensor:
    """Cross entropy, with a soft target when several answers are correct."""
    if y_valid is None:
        return F.cross_entropy(logits, y, label_smoothing=label_smoothing)
    target = y_valid.to(logits.dtype)
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1.0)
    return -(target * F.log_softmax(logits, dim=-1)).sum(dim=1).mean()


def _correct(logits: torch.Tensor, y: torch.Tensor,
             y_valid: Optional[torch.Tensor]) -> torch.Tensor:
    pred = logits.argmax(dim=-1)
    if y_valid is None:
        return pred == y
    return y_valid[torch.arange(len(pred)), pred]


@torch.no_grad()
def evaluate(model: nn.Module, split: Split, batch_size: int = 256,
             force_steps: Optional[int] = None) -> Dict[str, Any]:
    """Accuracy, calibration and per-difficulty breakdown for one split."""
    model.eval()
    correct_parts, conf_parts, depth_parts = [], [], []
    for lo in range(0, len(split), batch_size):
        hi = min(lo + batch_size, len(split))
        out = model(split.x[lo:hi], force_steps=force_steps)
        probs = F.softmax(out.logits, dim=-1)
        correct_parts.append(_correct(
            out.logits, split.y[lo:hi],
            split.y_valid[lo:hi] if split.y_valid is not None else None))
        conf_parts.append(probs.max(dim=-1).values)
        depth_parts.append(out.expected_depth.expand(hi - lo).clone())

    correct = torch.cat(correct_parts)
    conf = torch.cat(conf_parts)
    acc = float(correct.float().mean())

    # Expected calibration error, 10 equal-width confidence bins.
    ece, n = 0.0, len(correct)
    for b in range(10):
        m = (conf >= b / 10) & (conf < (b + 1) / 10 if b < 9 else conf <= 1.0)
        if not bool(m.any()):
            continue
        ece += float(m.float().sum()) / n * abs(
            float(correct[m].float().mean()) - float(conf[m].mean()))

    per_diff: Dict[str, float] = {}
    for d in sorted({int(v) for v in split.difficulty.tolist()}):
        m = split.difficulty == d
        per_diff[str(d)] = float(correct[m].float().mean())

    return {
        "accuracy": acc,
        "ece": ece,
        "mean_confidence": float(conf.mean()),
        "majority_class_rate": split.majority_class_rate(),
        "mean_expected_depth": float(torch.cat(depth_parts).mean()),
        "per_difficulty": per_diff,
        "correct": correct,
    }


def run_experiment(spec: ArchSpec, benchmark: Benchmark, splits: Dict[str, Split],
                   cfg: TrainConfig, seed: int, data_seed: int,
                   keep_per_item: bool = True,
                   progress: Optional[Callable[[int, float], None]] = None
                   ) -> RunResult:
    """Train ``spec`` on ``benchmark`` at ``seed`` and evaluate every split."""
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(seed)
    t0 = time.time()

    model = compile_spec(spec, benchmark.meta)
    train = splits["train"]

    probe = train.x[: cfg.batch_size]
    train_flops = measure_flops(
        model, lambda m: m(probe).logits.float().pow(2).mean(), True)
    infer_flops = measure_flops(
        model, lambda m: m(probe).logits.float().pow(2).mean(), False)

    decay, no_decay = [], []
    for name, p in model.named_parameters():
        (no_decay if p.ndim <= 1 else decay).append(p)
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr, betas=(0.9, 0.95))

    order_gen = torch.Generator().manual_seed(seed * 7919 + 13)
    history: List[Dict[str, float]] = []
    best_val, best_state = -1.0, None
    diverged, reason = False, ""
    running_correct, running_seen = 0.0, 0

    model.train()
    for step in range(cfg.steps):
        for g in opt.param_groups:
            g["lr"] = _lr_at(step, cfg)
        idx = torch.randint(0, len(train), (cfg.batch_size,), generator=order_gen)
        xb, yb = train.x[idx], train.y[idx]
        vb = train.y_valid[idx] if train.y_valid is not None else None

        out = model(xb)
        task_loss = _loss(out.logits, yb, vb, cfg.label_smoothing)
        loss = (task_loss
                + cfg.ponder_weight * out.ponder_cost
                + cfg.consistency_weight * out.consistency_loss)

        if not torch.isfinite(loss):
            diverged, reason = True, f"non-finite loss at step {step}"
            break

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()

        with torch.no_grad():
            running_correct += float(_correct(out.logits, yb, vb).float().sum())
            running_seen += len(yb)

        if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
            val = evaluate(model, splits["val_id"])
            history.append({
                "step": step + 1,
                "train_loss": float(task_loss.detach()),
                "train_acc_running": running_correct / max(running_seen, 1),
                "val_id_accuracy": val["accuracy"],
            })
            running_correct, running_seen = 0.0, 0
            if val["accuracy"] > best_val:
                # Selection uses in-distribution validation only. No OOD split is
                # consulted until the final evaluation below.
                best_val = val["accuracy"]
                best_state = {k: v.detach().clone()
                              for k, v in model.state_dict().items()}
            model.train()
            if progress is not None:
                progress(step + 1, val["accuracy"])

    if not diverged and best_state is not None:
        model.load_state_dict(best_state)

    metrics: Dict[str, float] = {}
    per_difficulty: Dict[str, Dict[str, float]] = {}
    per_item: Dict[str, torch.Tensor] = {}
    if not diverged:
        for name, split in splits.items():
            ev = evaluate(model, split)
            metrics[f"{name}_accuracy"] = ev["accuracy"]
            metrics[f"{name}_ece"] = ev["ece"]
            metrics[f"{name}_majority_class_rate"] = ev["majority_class_rate"]
            metrics[f"{name}_mean_expected_depth"] = ev["mean_expected_depth"]
            per_difficulty[name] = ev["per_difficulty"]
            if keep_per_item:
                per_item[name] = ev["correct"]
        metrics["best_val_id_accuracy"] = best_val
        metrics["steps_to_val_threshold"] = float(_steps_to_threshold(history))
        target = splits.get(cfg.intervention_split)
        if target is not None:
            for k in cfg.intervention_steps:
                ev = evaluate(model, target, force_steps=k)
                metrics[f"intervention_T{k}_accuracy"] = ev["accuracy"]
        final_train_acc = history[-1]["train_acc_running"] if history else 0.0
        if final_train_acc < cfg.divergence_train_acc:
            diverged = True
            reason = (f"final training accuracy {final_train_acc:.3f} below the "
                      f"declared divergence floor {cfg.divergence_train_acc}")

    return RunResult(
        spec_name=spec.name,
        spec_hash=spec.content_hash(),
        task_name=benchmark.meta.name,
        seed=seed,
        data_seed=data_seed,
        metrics=metrics,
        per_difficulty=per_difficulty,
        history=history,
        params=count_parameters(model),
        train_flops_per_step=train_flops,
        train_flops_total=train_flops * cfg.steps,
        inference_flops_per_example=infer_flops // max(cfg.batch_size, 1),
        wall_time_s=time.time() - t0,
        diverged=diverged,
        divergence_reason=reason,
        per_item=per_item,
        config=cfg.to_dict(),
        environment={
            "torch": torch.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
    )


def _steps_to_threshold(history: Sequence[Dict[str, float]],
                        threshold: float = 0.8) -> int:
    """Optimiser steps to first reach ``threshold`` validation accuracy.

    The sample-efficiency metric. Returns -1 when the threshold was never met, so
    that "never reached" is visible rather than silently becoming the budget.
    """
    for h in history:
        if h["val_id_accuracy"] >= threshold:
            return int(h["step"])
    return -1
