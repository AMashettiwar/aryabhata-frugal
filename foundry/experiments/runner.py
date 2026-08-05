"""Seeded experiment runner with full provenance instrumentation.

One function, :func:`run_experiment`, trains one spec on one task with one seed
and returns a self-describing :class:`RunResult`. Everything the protocol
requires is produced here rather than reconstructed later.

What a record carries, and why
------------------------------
Study FAF-2026-01 could not answer several audit questions about its own runs.
Each gap is closed by a specific field:

===========================  =================================================
``environment``              hardware model, thread counts, numerical
                             precision, library versions — a run that cannot
                             say where it executed cannot be compared to one
                             that ran elsewhere
``memory``                   three separately-named memory figures; see
                             :mod:`foundry.provenance.environment` for why one
                             number would have been misleading
``checkpoint_path``/         the best-validation weights are written to disk
``checkpoint_sha256``        and hashed, so a reported metric can be recomputed
                             from the exact weights that produced it
``optimizer_config``/        full optimiser and scheduler state, so an
``scheduler_state``          interrupted run resumes on the same trajectory
``dataset_split_hashes``     hashes taken at generation time, cited by the run
``flop_methodology``         one documented method, recorded verbatim
``completion_status``        explicit terminal state; only ``completed`` runs
                             enter confirmatory statistics
===========================  =================================================

Fairness invariants enforced by construction
--------------------------------------------
* **Identical data.** Splits come from ``data_seed``, a property of the study.
* **Identical budget.** ``steps`` and ``batch_size`` are shared, so training
  tokens and optimiser updates are equal by construction.
* **Identical loss.** Auxiliary terms exist for all models; baselines return
  zero, so no model gets an objective the others were denied.
* **Blind model selection.** Checkpoint and hyper-parameter selection read
  ``val_id`` only. No out-of-distribution split is touched before the final
  evaluation.
"""
from __future__ import annotations

__all__ = ["RunResult", "TrainConfig", "evaluate", "run_experiment"]

import time
import traceback
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F

from foundry.archspec.compiler import compile_spec
from foundry.archspec.estimator import count_parameters, measure_flops
from foundry.archspec.spec import ArchSpec
from foundry.benchmarks.base import Benchmark, Split
from foundry.experiments.scheduler import CosineWithWarmup
from foundry.provenance.environment import (
    FLOP_METHODOLOGY,
    MemoryTracker,
    capture_environment,
)
from foundry.provenance.hashing import hash_file
from foundry.provenance.records import CompletionStatus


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
    betas: tuple = (0.9, 0.95)
    #: Weight on the proposal's ponder cost. Zero for models without halting.
    ponder_weight: float = 1e-3
    #: Multiplier on the model's own consistency term.
    consistency_weight: float = 1.0
    eval_every: int = 200
    #: Training accuracy below this at the end of training marks the run
    #: divergent. Declared before running; applied identically to all models.
    divergence_train_acc: float = 0.15
    #: Depths at which to re-evaluate the trained model with its halting policy
    #: overridden — the direct intervention on the recursion mechanism. Applied
    #: to every architecture; models without adaptive depth ignore the override,
    #: and that they ignore it is the control.
    intervention_steps: Sequence[int] = (1, 2, 4, 8)
    intervention_split: str = "test_ood_deep"
    save_checkpoints: bool = True
    checkpoint_dir: str = "results/checkpoints"
    device: str = "cpu"
    threads: int = 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        d["intervention_steps"] = list(self.intervention_steps)
        return d

    def optimizer_config(self) -> dict[str, Any]:
        return {
            "type": "AdamW",
            "lr": self.lr,
            "betas": list(self.betas),
            "weight_decay": self.weight_decay,
            "weight_decay_applies_to": "tensors with ndim > 1 only",
            "grad_clip_norm": self.grad_clip,
        }


@dataclass
class RunResult:
    """Everything one run produced. Serialisable; this is the unit of record."""

    spec_name: str
    spec_hash: str
    task_name: str
    seed: int
    data_seed: int
    completion_status: str
    metrics: dict[str, float]
    per_difficulty: dict[str, dict[str, float]]
    history: list[dict[str, float]]
    params: int
    train_flops_per_step: int
    train_flops_total: int
    inference_flops_per_example: int
    flop_methodology: str
    training_examples_drawn: int
    wall_time_s: float
    memory: dict[str, Any]
    environment: dict[str, Any]
    optimizer_config: dict[str, Any]
    scheduler_state: dict[str, Any]
    dataset_split_hashes: dict[str, str]
    checkpoint_path: str = ""
    checkpoint_sha256: str = ""
    failure_reason: str = ""
    protocol_deviation: str = ""
    #: split name -> per-item correctness, for paired tests. Not serialised.
    per_item: dict[str, torch.Tensor] = field(default_factory=dict, repr=False)
    config: dict[str, Any] = field(default_factory=dict)

    @property
    def diverged(self) -> bool:
        """Backward-compatible view: anything that is not a clean completion."""
        return self.completion_status != CompletionStatus.COMPLETED.value

    def to_dict(self, include_per_item: bool = False) -> dict[str, Any]:
        d = {k: v for k, v in asdict(self).items() if k != "per_item"}
        d["diverged"] = self.diverged
        if include_per_item:
            d["per_item"] = {k: v.to(torch.uint8).tolist()
                             for k, v in self.per_item.items()}
        return d


def _loss(logits: torch.Tensor, y: torch.Tensor,
          y_valid: torch.Tensor | None, label_smoothing: float) -> torch.Tensor:
    """Cross entropy, with a soft target when several answers are correct."""
    if y_valid is None:
        return F.cross_entropy(logits, y, label_smoothing=label_smoothing)
    target = y_valid.to(logits.dtype)
    target = target / target.sum(dim=1, keepdim=True).clamp_min(1.0)
    return -(target * F.log_softmax(logits, dim=-1)).sum(dim=1).mean()


def _correct(logits: torch.Tensor, y: torch.Tensor,
             y_valid: torch.Tensor | None) -> torch.Tensor:
    pred = logits.argmax(dim=-1)
    if y_valid is None:
        return pred == y
    return y_valid[torch.arange(len(pred)), pred]


@torch.no_grad()
def evaluate(model: nn.Module, split: Split, batch_size: int = 256,
             force_steps: int | None = None) -> dict[str, Any]:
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

    # Expected calibration error, 10 equal-width confidence bins.
    ece, n = 0.0, len(correct)
    for b in range(10):
        upper = (conf < (b + 1) / 10) if b < 9 else (conf <= 1.0)
        m = (conf >= b / 10) & upper
        if not bool(m.any()):
            continue
        ece += float(m.float().sum()) / n * abs(
            float(correct[m].float().mean()) - float(conf[m].mean()))

    per_diff: dict[str, float] = {}
    for d in sorted({int(v) for v in split.difficulty.tolist()}):
        m = split.difficulty == d
        per_diff[str(d)] = float(correct[m].float().mean())

    return {
        "accuracy": float(correct.float().mean()),
        "ece": ece,
        "mean_confidence": float(conf.mean()),
        "majority_class_rate": split.majority_class_rate(),
        "mean_expected_depth": float(torch.cat(depth_parts).mean()),
        "per_difficulty": per_diff,
        "correct": correct,
    }


def _steps_to_threshold(history: Sequence[dict[str, float]],
                        threshold: float = 0.8) -> int:
    """Optimiser steps to first reach ``threshold`` validation accuracy.

    Returns -1 when never reached, so "never" stays visible instead of silently
    becoming the training budget.
    """
    for h in history:
        if h["val_id_accuracy"] >= threshold:
            return int(h["step"])
    return -1


def run_experiment(spec: ArchSpec, benchmark: Benchmark, splits: dict[str, Split],
                   cfg: TrainConfig, seed: int, data_seed: int,
                   keep_per_item: bool = True,
                   progress: Callable[[int, float], None] | None = None,
                   run_tag: str = "") -> RunResult:
    """Train ``spec`` on ``benchmark`` at ``seed`` and evaluate every split."""
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(seed)
    t0 = time.time()
    env = capture_environment()
    split_hashes = benchmark.split_hashes(splits)

    def result(status: CompletionStatus, *, metrics=None, per_difficulty=None,
               history=None, per_item=None, params=0, train_flops=0,
               infer_flops=0, checkpoint="", checkpoint_hash="",
               scheduler_state=None, memory=None, failure="") -> RunResult:
        return RunResult(
            spec_name=spec.name, spec_hash=spec.content_hash(),
            task_name=benchmark.meta.name, seed=seed, data_seed=data_seed,
            completion_status=status.value,
            metrics=metrics or {}, per_difficulty=per_difficulty or {},
            history=history or [], params=params,
            train_flops_per_step=train_flops,
            train_flops_total=train_flops * cfg.steps,
            inference_flops_per_example=infer_flops,
            flop_methodology=FLOP_METHODOLOGY,
            training_examples_drawn=cfg.steps * cfg.batch_size,
            wall_time_s=time.time() - t0,
            memory=memory or {}, environment=env.to_dict(),
            optimizer_config=cfg.optimizer_config(),
            scheduler_state=scheduler_state or {},
            dataset_split_hashes=split_hashes,
            checkpoint_path=checkpoint, checkpoint_sha256=checkpoint_hash,
            failure_reason=failure, per_item=per_item or {},
            config=cfg.to_dict())

    tracker = MemoryTracker()
    try:
        with tracker:
            model = compile_spec(spec, benchmark.meta)
            train = splits["train"]
            probe = train.x[: cfg.batch_size]
            train_flops = measure_flops(
                model, lambda m: m(probe).logits.float().pow(2).mean(), True)
            infer_flops = measure_flops(
                model, lambda m: m(probe).logits.float().pow(2).mean(), False)
            infer_flops //= max(cfg.batch_size, 1)

            decay: list[torch.nn.Parameter] = []
            no_decay: list[torch.nn.Parameter] = []
            for _, p in model.named_parameters():
                (no_decay if p.ndim <= 1 else decay).append(p)
            opt = torch.optim.AdamW(
                [{"params": decay, "weight_decay": cfg.weight_decay},
                 {"params": no_decay, "weight_decay": 0.0}],
                lr=cfg.lr, betas=tuple(cfg.betas))
            sched = CosineWithWarmup(cfg.lr, cfg.steps, cfg.warmup_frac)

            order_gen = torch.Generator().manual_seed(seed * 7919 + 13)
            history: list[dict[str, float]] = []
            best_val, best_state = -1.0, None
            running_correct, running_seen = 0.0, 0
            failure = ""

            model.train()
            for step in range(cfg.steps):
                lr = sched.step()
                for g in opt.param_groups:
                    g["lr"] = lr
                idx = torch.randint(0, len(train), (cfg.batch_size,),
                                    generator=order_gen)
                xb, yb = train.x[idx], train.y[idx]
                vb = train.y_valid[idx] if train.y_valid is not None else None

                out = model(xb)
                task_loss = _loss(out.logits, yb, vb, cfg.label_smoothing)
                loss = (task_loss
                        + cfg.ponder_weight * out.ponder_cost
                        + cfg.consistency_weight * out.consistency_loss)

                if not torch.isfinite(loss):
                    failure = f"non-finite loss at step {step}"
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
                        "lr": lr,
                        "train_loss": float(task_loss.detach()),
                        "train_acc_running": running_correct / max(running_seen, 1),
                        "val_id_accuracy": val["accuracy"],
                    })
                    running_correct, running_seen = 0.0, 0
                    if val["accuracy"] > best_val:
                        # Selection reads in-distribution validation only.
                        best_val = val["accuracy"]
                        best_state = {k: v.detach().clone()
                                      for k, v in model.state_dict().items()}
                    model.train()
                    if progress is not None:
                        progress(step + 1, val["accuracy"])

            if failure:
                return result(CompletionStatus.DIVERGED, history=history,
                              params=count_parameters(model),
                              train_flops=train_flops, infer_flops=infer_flops,
                              scheduler_state=sched.state_dict(),
                              memory=tracker.usage.to_dict() if tracker.usage else {},
                              failure=failure)

            if best_state is not None:
                model.load_state_dict(best_state)

            # ── persist the exact weights the reported metrics come from ──
            ckpt_path, ckpt_hash = "", ""
            if cfg.save_checkpoints and best_state is not None:
                tag = run_tag or f"{spec.name}_{benchmark.meta.name}_s{seed}"
                out_dir = Path(cfg.checkpoint_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path = str(out_dir / f"{tag}.pt")
                torch.save({
                    "model_state_dict": best_state,
                    "optimizer_state_dict": opt.state_dict(),
                    "scheduler_state_dict": sched.state_dict(),
                    "spec": spec.to_dict(),
                    "seed": seed,
                    "data_seed": data_seed,
                    "best_val_id_accuracy": best_val,
                    "dataset_split_hashes": split_hashes,
                }, ckpt_path)
                ckpt_hash = hash_file(ckpt_path)

            metrics: dict[str, float] = {}
            per_difficulty: dict[str, dict[str, float]] = {}
            per_item: dict[str, torch.Tensor] = {}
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
                    metrics[f"intervention_T{k}_accuracy"] = evaluate(
                        model, target, force_steps=k)["accuracy"]

            final_train_acc = history[-1]["train_acc_running"] if history else 0.0
            status = CompletionStatus.COMPLETED
            if final_train_acc < cfg.divergence_train_acc:
                status = CompletionStatus.DIVERGED
                failure = (f"final training accuracy {final_train_acc:.3f} below "
                           f"the declared divergence floor {cfg.divergence_train_acc}")

        return result(status, metrics=metrics, per_difficulty=per_difficulty,
                      history=history, per_item=per_item,
                      params=count_parameters(model), train_flops=train_flops,
                      infer_flops=infer_flops, checkpoint=ckpt_path,
                      checkpoint_hash=ckpt_hash, scheduler_state=sched.state_dict(),
                      memory=tracker.usage.to_dict() if tracker.usage else {},
                      failure=failure)

    except Exception:
        # A crashed run is recorded as a crashed run. It is never silently
        # dropped, and it is never silently retried into a better number.
        return result(CompletionStatus.FAILED,
                      memory=tracker.usage.to_dict() if tracker.usage else {},
                      failure=traceback.format_exc(limit=8))
