"""Seq2seq training runner with the same provenance guarantees as the
classification runner.

Everything `foundry.experiments.runner` records is recorded here: environment,
three memory figures, measured train/inference FLOPs over the *whole*
encoder-decoder, optimiser and scheduler state, a hashed checkpoint, dataset
split hashes, and an explicit completion status.

Two seq2seq-specific points:

* **The decoder is inside the budget.** FLOPs are measured over encoder and
  decoder together, so a model cannot look cheap by pushing work into a part
  of the graph the accounting ignores.
* **Free-running generation is the metric.** Teacher-forced token accuracy is
  logged for training curves only; it is systematically optimistic because the
  reference prefix is supplied. Exact-match on greedy decodes is what counts.
"""
from __future__ import annotations

__all__ = ["Seq2SeqTrainConfig", "evaluate_seq2seq", "run_seq2seq"]

import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

from foundry.archspec.compiler import compile_spec
from foundry.archspec.estimator import count_parameters, measure_flops
from foundry.archspec.spec import ArchSpec
from foundry.benchmarks.seq2seq import Seq2SeqSplit, score_sequences
from foundry.experiments.runner import RunResult
from foundry.experiments.scheduler import CosineWithWarmup
from foundry.models.decoder import EncoderDecoder, sequence_loss, token_accuracy
from foundry.provenance.environment import (
    FLOP_METHODOLOGY,
    MemoryTracker,
    capture_environment,
)
from foundry.provenance.hashing import hash_file
from foundry.provenance.records import CompletionStatus


@dataclass
class Seq2SeqTrainConfig:
    """Training budget. Shared verbatim by every architecture."""

    steps: int = 3000
    batch_size: int = 64
    lr: float = 3e-3
    weight_decay: float = 0.01
    warmup_frac: float = 0.1
    grad_clip: float = 1.0
    label_smoothing: float = 0.0
    betas: tuple = (0.9, 0.95)
    ponder_weight: float = 1e-3
    consistency_weight: float = 1.0
    eval_every: int = 500
    eval_batch: int = 256
    #: Cap on validation items scored by full generation during training.
    #: Generation is the expensive part; the final evaluation uses every item.
    val_generate_limit: int = 512
    #: A run whose free-running validation exact match never exceeds this is
    #: declared divergent. Declared before running, applied to every model.
    divergence_exact_match: float = 0.02
    save_checkpoints: bool = True
    checkpoint_dir: str = "results/checkpoints"
    decoder_layers: int = 2
    device: str = "cpu"
    threads: int = 1

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["betas"] = list(self.betas)
        return d

    def optimizer_config(self) -> dict[str, Any]:
        return {"type": "AdamW", "lr": self.lr, "betas": list(self.betas),
                "weight_decay": self.weight_decay,
                "weight_decay_applies_to": "tensors with ndim > 1 only",
                "grad_clip_norm": self.grad_clip}


def _slice(split: Seq2SeqSplit, n: int) -> Seq2SeqSplit:
    return Seq2SeqSplit(
        name=split.name, src=split.src[:n], tgt_in=split.tgt_in[:n],
        tgt_out=split.tgt_out[:n], src_len=split.src_len[:n],
        tgt_len=split.tgt_len[:n], is_ood=split.is_ood, meta=dict(split.meta))


def _aux_losses(model: EncoderDecoder) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Auxiliary terms an encoder produced during the last forward.

    Models without them return zeros, so every architecture trains under the
    same objective and none is handed a term the others were denied.
    """
    inner = model.encoder.model
    aux = getattr(inner, "_last_aux", None)
    if aux is None:
        z = torch.zeros((), device=next(model.parameters()).device)
        return z, z, 0.0
    ponder, consistency, depth = aux
    return ponder, consistency, float(depth)


@torch.no_grad()
def evaluate_seq2seq(model: EncoderDecoder, split: Seq2SeqSplit,
                     target_ids: tuple[int, ...], batch_size: int = 256,
                     limit: int | None = None,
                     max_decode_len: int | None = None) -> dict[str, Any]:
    """Free-running generation plus teacher-forced token accuracy."""
    model.eval()
    view = _slice(split, limit) if limit and limit < len(split) else split
    tokens, tf_acc, seen = [], 0.0, 0
    for lo in range(0, len(view), batch_size):
        hi = min(lo + batch_size, len(view))
        chunk = view.src[lo:hi]
        tokens.append(model.generate(chunk, max_len=max_decode_len).tokens)
        logits = model(chunk, view.tgt_in[lo:hi])
        n = hi - lo
        tf_acc += token_accuracy(logits, view.tgt_out[lo:hi]) * n
        seen += n
    scored = score_sequences(torch.cat(tokens), view, target_ids)
    scored["teacher_forced_token_accuracy"] = tf_acc / max(seen, 1)
    scored["n_scored"] = len(view)
    return scored


def run_seq2seq(spec: ArchSpec, benchmark: Any, splits: dict[str, Seq2SeqSplit],
                cfg: Seq2SeqTrainConfig, seed: int, data_seed: int,
                eval_splits: list[str] | None = None,
                run_tag: str = "", keep_per_item: bool = True) -> RunResult:
    """Train one spec on a seq2seq benchmark and evaluate the named splits."""
    torch.set_num_threads(cfg.threads)
    torch.manual_seed(seed)
    t0 = time.time()
    env = capture_environment()
    meta = benchmark.meta
    split_hashes = {k: v.meta.get("content_sha256", "") for k, v in splits.items()}
    to_eval = eval_splits or [k for k in splits if k != "train"]

    def result(status: CompletionStatus, **kw: Any) -> RunResult:
        base = {
            "spec_name": spec.name, "spec_hash": spec.content_hash(),
            "task_name": meta.name, "seed": seed, "data_seed": data_seed,
            "completion_status": status.value, "metrics": {}, "per_difficulty": {},
            "history": [], "params": 0, "train_flops_per_step": 0, "train_flops_total": 0,
            "inference_flops_per_example": 0, "flop_methodology": FLOP_METHODOLOGY,
            "training_examples_drawn": cfg.steps * cfg.batch_size,
            "wall_time_s": time.time() - t0, "memory": {}, "environment": env.to_dict(),
            "optimizer_config": cfg.optimizer_config(), "scheduler_state": {},
            "dataset_split_hashes": split_hashes, "config": cfg.to_dict()}
        base.update(kw)
        return RunResult(**base)

    tracker = MemoryTracker()
    try:
        with tracker:
            encoder = compile_spec(spec, meta)
            model = EncoderDecoder(
                encoder, meta.vocab_size, spec.dims["d_model"], meta.max_tgt_len,
                n_heads=spec.dims.get("n_heads", 4),
                decoder_layers=cfg.decoder_layers)

            tr = splits["train"]
            probe_src = tr.src[: cfg.batch_size]
            probe_tgt = tr.tgt_in[: cfg.batch_size]

            def step_fn(m: Any) -> torch.Tensor:
                return sequence_loss(m(probe_src, probe_tgt),
                                     tr.tgt_out[: cfg.batch_size])

            train_flops = measure_flops(model, step_fn, True)
            infer_flops = measure_flops(model, step_fn, False) // max(cfg.batch_size, 1)

            decay: list[torch.nn.Parameter] = []
            no_decay: list[torch.nn.Parameter] = []
            for _, p in model.named_parameters():
                (no_decay if p.ndim <= 1 else decay).append(p)
            opt = torch.optim.AdamW(
                [{"params": decay, "weight_decay": cfg.weight_decay},
                 {"params": no_decay, "weight_decay": 0.0}],
                lr=cfg.lr, betas=tuple(cfg.betas))
            sched = CosineWithWarmup(cfg.lr, cfg.steps, cfg.warmup_frac)

            gen = torch.Generator().manual_seed(seed * 7919 + 13)
            history: list[dict[str, float]] = []
            best_val, best_state = -1.0, None
            failure = ""

            model.train()
            for step in range(cfg.steps):
                lr = sched.step()
                for grp in opt.param_groups:
                    grp["lr"] = lr
                idx = torch.randint(0, len(tr), (cfg.batch_size,), generator=gen)
                logits = model(tr.src[idx], tr.tgt_in[idx])
                task_loss = sequence_loss(logits, tr.tgt_out[idx],
                                          cfg.label_smoothing)
                ponder, consistency, depth = _aux_losses(model)
                loss = (task_loss + cfg.ponder_weight * ponder
                        + cfg.consistency_weight * consistency)

                if not torch.isfinite(loss):
                    failure = f"non-finite loss at step {step}"
                    break

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                opt.step()

                if (step + 1) % cfg.eval_every == 0 or step == cfg.steps - 1:
                    ev = evaluate_seq2seq(
                        model, splits["val_id"], meta.target_ids,
                        cfg.eval_batch, cfg.val_generate_limit)
                    history.append({
                        "step": step + 1, "lr": lr,
                        "train_loss": float(task_loss.detach()),
                        "val_id_exact_match": ev["exact_match_accuracy"],
                        "val_id_token_accuracy": ev["token_accuracy"],
                        "val_id_teacher_forced_token_accuracy":
                            ev["teacher_forced_token_accuracy"],
                        "expected_depth": depth,
                    })
                    # Selection reads in-distribution validation only.
                    if ev["exact_match_accuracy"] > best_val:
                        best_val = ev["exact_match_accuracy"]
                        best_state = {k: v.detach().clone()
                                      for k, v in model.state_dict().items()}
                    model.train()

            if failure:
                return result(CompletionStatus.DIVERGED, history=history,
                              params=count_parameters(model),
                              train_flops_per_step=train_flops,
                              train_flops_total=train_flops * cfg.steps,
                              inference_flops_per_example=infer_flops,
                              scheduler_state=sched.state_dict(),
                              memory=tracker.usage.to_dict() if tracker.usage else {},
                              failure_reason=failure)

            if best_state is not None:
                model.load_state_dict(best_state)

            ckpt_path, ckpt_hash = "", ""
            if cfg.save_checkpoints and best_state is not None:
                tag = run_tag or f"{spec.name}_{meta.name}_s{seed}"
                out_dir = Path(cfg.checkpoint_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
                ckpt_path = str(out_dir / f"{tag}.pt")
                torch.save({"model_state_dict": best_state,
                            "optimizer_state_dict": opt.state_dict(),
                            "scheduler_state_dict": sched.state_dict(),
                            "spec": spec.to_dict(), "seed": seed,
                            "data_seed": data_seed,
                            "best_val_id_exact_match": best_val,
                            "dataset_split_hashes": split_hashes}, ckpt_path)
                ckpt_hash = hash_file(ckpt_path)

            metrics: dict[str, float] = {"best_val_id_exact_match": best_val}
            per_item: dict[str, torch.Tensor] = {}
            for name in to_eval:
                ev = evaluate_seq2seq(model, splits[name], meta.target_ids,
                                      cfg.eval_batch)
                for key in ("exact_match_accuracy", "token_accuracy",
                            "invalid_token_rate", "premature_termination_rate",
                            "nontermination_rate", "wrong_content_rate",
                            "teacher_forced_token_accuracy"):
                    metrics[f"{name}_{key}"] = ev[key]
                if keep_per_item:
                    per_item[name] = ev["correct"]

            status = CompletionStatus.COMPLETED
            if best_val < cfg.divergence_exact_match:
                status = CompletionStatus.DIVERGED
                failure = (f"best validation exact match {best_val:.4f} below the "
                           f"declared floor {cfg.divergence_exact_match}")

        return result(status, metrics=metrics, history=history, per_item=per_item,
                      params=count_parameters(model),
                      train_flops_per_step=train_flops,
                      train_flops_total=train_flops * cfg.steps,
                      inference_flops_per_example=infer_flops,
                      checkpoint_path=ckpt_path, checkpoint_sha256=ckpt_hash,
                      scheduler_state=sched.state_dict(),
                      memory=tracker.usage.to_dict() if tracker.usage else {},
                      failure_reason=failure)

    except Exception:
        return result(CompletionStatus.FAILED,
                      memory=tracker.usage.to_dict() if tracker.usage else {},
                      failure_reason=traceback.format_exc(limit=8))
