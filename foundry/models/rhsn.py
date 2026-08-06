"""Recursive Hierarchical State Network (RHSN) and every variant of it.

One class implements the proposal and all of its ablations, controls and
lesions. That is deliberate: an ablation built from a separate code path is an
ablation of two things at once, and the difference that gets reported is
whatever the second thing was. Here each ablation is a flag, so the compiled
graphs differ in exactly the component named in the spec.

Structure
---------
Three state levels, following the level-Markov constraint of the hierarchy
principle:

* **token state** ``H`` — (B, N, d), one vector per position;
* **segment state** ``G`` — (B, M, d), one per contiguous block of ``S`` tokens;
* **episode state** ``e`` — (B, d), one per example, persistent across steps.

A single refinement operator ``Phi`` is applied ``T`` times:

    H <- token block, attending within its own segment plus [G_seg, e]
    G <- segment block, attending over all segments plus [e], after absorbing
         a pooled summary of its own tokens
    e <- gated update from pooled G, with a learned scope-reset toward e_0

Information between non-adjacent levels must traverse the intermediate level:
tokens never see other segments' tokens, and the episode state never reads
tokens directly. That absence of edges is the constraint being tested.

Flags and what each one tests
-----------------------------
==========================  ====================================================
``tie_weights=False``       untie Phi across steps — removes the shared-operator
                            recursion at identical FLOPs and structure
``n_levels=1``              collapse to flat token state — removes hierarchy
``n_levels=2``              drop the episode state — removes scoped inheritance
``halting=False``           fixed T instead of quiescence-based stopping
``consistency_weight=0``    drop the cross-level consistency objective
``segment_mode="random"``   fixed random (non-contiguous) segment assignment —
                            same compute, destroyed structure
``segment_mode="strided"``  interleaved assignment — a wrong but equally complex
                            grouping
``episode_reset=False``     episode state persists with no scope termination
==========================  ====================================================

The ponder cost and consistency term are returned as auxiliary losses rather
than folded into the logits, so the training loop can report them separately and
the attribution runner can zero them without touching the forward pass.

Note on adaptive compute: halting is per example and the batch is dense, so a
halted example still costs a full step in wall-clock terms. ``T`` steps of
compute are therefore always spent regardless of halting, and the FLOP
accounting reflects that. Halting is under test here as an inductive bias and as
a measure of expected depth, not as a compute saving; any claim of the latter
would need a gather-based implementation and is out of scope for this phase.
"""
from __future__ import annotations

__all__ = ["RHSN", "RHSNOutput"]

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from foundry.models.common import (
    Embedder,
    ModelOutput,
    Readout,
    TransformerBlock,
    init_weights,
    masked_mean,
)

SEGMENT_MODES = ("contiguous", "random", "strided")


#: RHSN returns the suite-wide output type; the alias keeps the name local.
RHSNOutput = ModelOutput


def _segment_assignment(padded_len: int, segment_size: int, mode: str,
                        seed: int = 0) -> torch.Tensor:
    """Fixed position -> segment map. Structural, not resampled per batch."""
    if padded_len % segment_size:
        raise ValueError("padded_len must be divisible by segment_size")
    n_seg = padded_len // segment_size
    if mode == "contiguous":
        return torch.arange(padded_len) // segment_size
    if mode == "strided":
        # Interleaved: neighbouring tokens land in different segments. Same
        # segment count and same compute; the grouping is simply wrong.
        return torch.arange(padded_len) % n_seg
    if mode == "random":
        g = torch.Generator().manual_seed(seed)
        base = torch.arange(padded_len) // segment_size
        return base[torch.randperm(padded_len, generator=g)]
    raise ValueError(f"unknown segment_mode {mode!r}; expected one of {SEGMENT_MODES}")


class _EpisodeUpdate(nn.Module):
    """Gated episode state with an explicit learned scope-reset.

    Implements ``e_t = (1 - r_t) * U(e_{t-1}, g_t) + r_t * e_0`` — persistent by
    default, reset only where a boundary is predicted, with no built-in decay
    timescale.
    """

    def __init__(self, d: int, allow_reset: bool = True):
        super().__init__()
        self.allow_reset = allow_reset
        self.norm = nn.LayerNorm(d)
        self.gates = nn.Linear(2 * d, 3 * d)

    def forward(self, e: torch.Tensor, g: torch.Tensor,
                e0: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.norm(e), self.norm(g)], dim=-1)
        z, cand, r = self.gates(h).chunk(3, dim=-1)
        z = torch.sigmoid(z)
        e_hat = (1 - z) * e + z * torch.tanh(cand)
        if not self.allow_reset:
            return e_hat
        r = torch.sigmoid(r)
        return (1 - r) * e_hat + r * e0


class _RefinementStep(nn.Module):
    """One application of Phi across all active levels."""

    def __init__(self, d: int, n_heads: int, n_levels: int, ff_mult: int,
                 dropout: float, episode_reset: bool):
        super().__init__()
        self.n_levels = n_levels
        self.token_block = TransformerBlock(d, n_heads, ff_mult, dropout)
        if n_levels >= 2:
            self.absorb = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d))
            self.segment_block = TransformerBlock(d, n_heads, ff_mult, dropout)
        if n_levels >= 3:
            self.episode = _EpisodeUpdate(d, allow_reset=episode_reset)


class RHSN(nn.Module):
    """Recursive hierarchical state network."""

    def __init__(self, vocab: int, max_len: int, n_classes: int, *,
                 d_model: int = 96, n_heads: int = 4, n_steps: int = 4,
                 segment_size: int = 8, n_levels: int = 3,
                 tie_weights: bool = True, halting: bool = True,
                 consistency_weight: float = 0.1,
                 segment_mode: str = "contiguous", episode_reset: bool = True,
                 ff_mult: int = 4, dropout: float = 0.0, pad_id: int = 0,
                 halt_eps: float = 0.01, structure_seed: int = 0):
        super().__init__()
        if n_levels not in (1, 2, 3):
            raise ValueError(f"n_levels must be 1, 2 or 3, got {n_levels}")
        if segment_mode not in SEGMENT_MODES:
            raise ValueError(f"segment_mode must be one of {SEGMENT_MODES}")
        self.d = d_model
        self.n_steps = n_steps
        self.n_levels = n_levels
        self.tie_weights = tie_weights
        self.halting = halting
        self.consistency_weight = consistency_weight
        self.halt_eps = halt_eps
        self.segment_size = segment_size

        self.embed = Embedder(vocab, d_model, max_len, pad_id, dropout)

        self.padded_len = math.ceil(max_len / segment_size) * segment_size
        self.n_segments = self.padded_len // segment_size
        self.register_buffer(
            "seg_assign",
            _segment_assignment(self.padded_len, segment_size, segment_mode,
                                structure_seed),
            persistent=True)
        order = torch.argsort(self.seg_assign, stable=True)
        self.register_buffer("order", order, persistent=True)
        self.register_buffer("inv_order", torch.argsort(order), persistent=True)

        n_copies = 1 if tie_weights else n_steps
        self.steps = nn.ModuleList([
            _RefinementStep(d_model, n_heads, n_levels, ff_mult, dropout,
                            episode_reset)
            for _ in range(n_copies)])

        if n_levels >= 2:
            self.level_embed = nn.Parameter(torch.zeros(1, 1, d_model))
        if halting:
            self.halt_proj = nn.Linear(d_model, 1)
        self.readout = Readout(d_model, n_classes, use_summary=n_levels >= 3)
        init_weights(self)
        if halting:
            # Start biased towards continuing, so early training sees the full
            # depth and the halting policy is learned rather than collapsed.
            nn.init.constant_(self.halt_proj.bias, -2.0)

    # ------------------------------------------------------------------
    def _step_module(self, t: int) -> _RefinementStep:
        return self.steps[0] if self.tie_weights else self.steps[t]

    def _to_blocks(self, x: torch.Tensor) -> torch.Tensor:
        """(B, P, d) -> (B*M, S, d), grouped by segment."""
        B, _P, D = x.shape
        return x[:, self.order].view(B * self.n_segments, self.segment_size, D)

    def _from_blocks(self, x: torch.Tensor, B: int) -> torch.Tensor:
        """Inverse of :meth:`_to_blocks`."""
        P = self.padded_len
        return x.view(B, P, -1)[:, self.inv_order]

    def _pad_to_blocks(self, h: torch.Tensor, mask: torch.Tensor
                       ) -> tuple[torch.Tensor, torch.Tensor]:
        _B, N, _D = h.shape
        if self.padded_len == N:
            return h, mask
        pad = self.padded_len - N
        return (F.pad(h, (0, 0, 0, pad)),
                F.pad(mask, (0, pad), value=False))

    # ------------------------------------------------------------------
    def forward(self, ids: torch.Tensor,
                force_steps: int | None = None) -> RHSNOutput:
        """Run refinement.

        ``force_steps`` overrides the halting policy at inference time, which is
        how the attribution runner intervenes on the mechanism directly: run the
        trained model at fewer or more steps than it would choose and observe
        whether the predicted failure mode appears.
        """
        h, mask = self.embed(ids)
        B, _N, D = h.shape
        device = h.device

        if self.n_levels >= 2:
            h_pad, mask_pad = self._pad_to_blocks(h, mask)
            blocks_mask = mask_pad[:, self.order].view(
                B * self.n_segments, self.segment_size)
            g = masked_mean(self._to_blocks(h_pad), blocks_mask, dim=1)
            g = g.view(B, self.n_segments, D) + self.level_embed
        else:
            g = None
        e = masked_mean(g, None, dim=1) if self.n_levels >= 3 else None
        e0 = e.clone() if e is not None else None

        n_steps = self.n_steps if force_steps is None else force_steps
        use_halting = self.halting and force_steps is None

        halting_prob = torch.zeros(B, device=device)
        remainders = torch.zeros(B, device=device)
        n_updates = torch.zeros(B, device=device)
        acc_h = torch.zeros_like(h)
        acc_e = torch.zeros_like(e) if e is not None else None
        acc_g = torch.zeros_like(g) if g is not None else None
        trace = []
        consistency = torch.zeros((), device=device)

        for t in range(n_steps):
            step = self._step_module(min(t, len(self.steps) - 1))

            if use_halting:
                still = (halting_prob < 1.0 - self.halt_eps).float()
                p = torch.sigmoid(self.halt_proj(h[:, 0])).squeeze(-1)
                trace.append(p.detach())
                # An example halts either because its accumulated halting mass
                # would exceed the threshold, or because this is the last step
                # available. Forcing the latter is what makes the per-step
                # weights sum to one; without it the readout would be a
                # fractionally scaled state, which trains but trains badly.
                exhausts = ((halting_prob + p) > 1.0 - self.halt_eps).float()
                if t == n_steps - 1:
                    exhausts = torch.ones_like(exhausts)
                take_all = still * exhausts
                take_p = still - take_all
                leftover = 1.0 - halting_prob
                w = take_p * p + take_all * leftover
                halting_prob = halting_prob + w
                remainders = remainders + take_all * leftover
                n_updates = n_updates + still
            else:
                w = torch.ones(B, device=device)
                n_updates = n_updates + 1.0

            h, g, e, step_cons = self._apply_step(step, h, g, e, e0, mask, B, D)
            consistency = consistency + step_cons

            acc_h = acc_h + h * w[:, None, None]
            if acc_g is not None:
                acc_g = acc_g + g * w[:, None, None]
            if acc_e is not None:
                acc_e = acc_e + e * w[:, None]

            if use_halting and float((halting_prob < 1.0 - self.halt_eps).sum()) == 0:
                break

        if not use_halting:
            acc_h, acc_g, acc_e = h, g, e
            ponder = torch.zeros((), device=device)
        else:
            ponder = (n_updates + remainders).mean()

        logits = self.readout(acc_h, acc_e if self.n_levels >= 3 else None)
        self._last_memory = (acc_h, mask)
        return ModelOutput(
            logits=logits,
            ponder_cost=ponder,
            consistency_loss=consistency / max(n_steps, 1),
            expected_depth=n_updates.mean().detach(),
            halting_trace=torch.stack(trace, dim=1) if trace else None,
        )

    # ------------------------------------------------------------------
    def encode(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token states and validity mask, for seq2seq use.

        Returns the halting-weighted token states — the same tensor the
        classification readout consumes — so the encoder a seq2seq comparison
        tests is the one the classification benchmarks tested, not a variant.

        The auxiliary ponder and consistency terms are still produced by
        ``forward`` and must be added to a seq2seq loss by the caller; dropping
        them here would silently train a different objective.
        """
        out = self.forward(ids)
        memory, mask = self._last_memory
        self._last_aux = (out.ponder_cost, out.consistency_loss, out.expected_depth)
        return memory, mask

    # ------------------------------------------------------------------
    def _apply_step(self, step: _RefinementStep, h: torch.Tensor,
                    g: torch.Tensor | None, e: torch.Tensor | None,
                    e0: torch.Tensor | None, mask: torch.Tensor,
                    B: int, D: int):
        consistency = torch.zeros((), device=h.device)

        if self.n_levels == 1:
            return step.token_block(h, key_padding_mask=mask), None, None, consistency

        h_pad, mask_pad = self._pad_to_blocks(h, mask)
        blocks = self._to_blocks(h_pad)
        blocks_mask = mask_pad[:, self.order].view(
            B * self.n_segments, self.segment_size)

        # Downward: each token sees its own segment's tokens, its segment state
        # and (when present) the episode state. It never sees another segment.
        ctx = [g.reshape(B * self.n_segments, 1, D)]
        if e is not None:
            ctx.append(e[:, None, :].expand(B, self.n_segments, D)
                       .reshape(B * self.n_segments, 1, D))
        blocks = step.token_block(blocks, key_padding_mask=blocks_mask,
                                  extra=torch.cat(ctx, dim=1))
        h = self._from_blocks(blocks, B)[:, :mask.shape[1]]

        # Upward: segment states absorb a pooled summary of their own tokens.
        pooled = masked_mean(blocks, blocks_mask, dim=1).view(B, self.n_segments, D)
        g = g + step.absorb(pooled)
        g = step.segment_block(
            g, extra=e[:, None, :] if e is not None else None)

        if self.consistency_weight > 0:
            consistency = consistency + F.mse_loss(
                F.layer_norm(g, (D,)), F.layer_norm(pooled.detach(), (D,)))

        if e is not None:
            g_pool = masked_mean(g, None, dim=1)
            e = step.episode(e, g_pool, e0)
            if self.consistency_weight > 0:
                consistency = consistency + F.mse_loss(
                    F.layer_norm(e, (D,)), F.layer_norm(g_pool.detach(), (D,)))

        return h, g, e, consistency
