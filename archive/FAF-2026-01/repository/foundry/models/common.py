"""Shared building blocks.

Every model in the suite is assembled from the components here, so that a
difference between two results is a difference in *structure* and not in
normalisation placement, activation choice, initialisation or readout. Anything
shared is defined once.

Conventions fixed across the suite:

* pre-LayerNorm residual blocks, GELU feed-forward at 4x width;
* learned absolute position embeddings (all tasks fit a fixed window, so no
  model gains or loses from an extrapolating position scheme);
* classification read out from a dedicated ``[CLS]`` position at index 0;
* padding excluded from attention and from every pooling operation.
"""
from __future__ import annotations

__all__ = [
    "ModelOutput",
    "masked_mean",
    "FeedForward",
    "SelfAttention",
    "TransformerBlock",
    "Embedder",
    "Readout",
    "init_weights",
]

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelOutput:
    """Uniform return type for every model in the suite.

    Baselines with no adaptive depth and no auxiliary objective return zeros for
    the corresponding fields, so the training loop is identical for all models
    and cannot accidentally give one of them an extra loss term.
    """

    logits: torch.Tensor
    ponder_cost: torch.Tensor
    consistency_loss: torch.Tensor
    expected_depth: torch.Tensor
    halting_trace: Optional[torch.Tensor] = None

    @staticmethod
    def plain(logits: torch.Tensor, depth: float) -> "ModelOutput":
        z = torch.zeros((), device=logits.device)
        return ModelOutput(
            logits=logits, ponder_cost=z, consistency_loss=z,
            expected_depth=torch.tensor(float(depth), device=logits.device))


def masked_mean(x: torch.Tensor, mask: Optional[torch.Tensor],
                dim: int = 1) -> torch.Tensor:
    """Mean over ``dim`` ignoring masked-out positions.

    ``mask`` is True at *valid* positions. Empty groups return zeros rather than
    NaN, which matters because a random segment assignment can leave a segment
    holding only padding.
    """
    if mask is None:
        return x.mean(dim=dim)
    m = mask.unsqueeze(-1).to(x.dtype)
    total = (x * m).sum(dim=dim)
    count = m.sum(dim=dim).clamp_min(1.0)
    return total / count


class FeedForward(nn.Module):
    def __init__(self, d: int, mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d, mult * d), nn.GELU(),
            nn.Dropout(dropout), nn.Linear(mult * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SelfAttention(nn.Module):
    """Multi-head attention with optional extra key/value context.

    ``extra`` lets a token attend to a small number of additional states — the
    segment summary and the episode state — without materialising them as
    sequence positions. This is the mechanism by which the hierarchy levels
    communicate downward.
    """

    def __init__(self, d: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        if d % n_heads:
            raise ValueError(f"d_model {d} not divisible by n_heads {n_heads}")
        self.h, self.dk = n_heads, d // n_heads
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.dropout = dropout

    def forward(self, x: torch.Tensor, key_padding_mask: Optional[torch.Tensor] = None,
                extra: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, N, D = x.shape
        if extra is not None:
            full = torch.cat([x, extra], dim=1)
        else:
            full = x
        M = full.shape[1]
        q, k, v = self.qkv(full).chunk(3, dim=-1)
        q = q[:, :N].view(B, N, self.h, self.dk).transpose(1, 2)
        k = k.view(B, M, self.h, self.dk).transpose(1, 2)
        v = v.view(B, M, self.h, self.dk).transpose(1, 2)

        attn_mask = None
        if key_padding_mask is not None:
            km = key_padding_mask
            if extra is not None:  # extra context is always visible
                km = torch.cat(
                    [km, torch.ones(B, extra.shape[1], dtype=torch.bool,
                                    device=x.device)], dim=1)
            attn_mask = km[:, None, None, :]

        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        return self.proj(out.transpose(1, 2).reshape(B, N, D))


class TransformerBlock(nn.Module):
    """Pre-LN block. The unit of depth accounting across the whole suite."""

    def __init__(self, d: int, n_heads: int, ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = SelfAttention(d, n_heads, dropout)
        self.ff = FeedForward(d, ff_mult, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor,
                key_padding_mask: Optional[torch.Tensor] = None,
                extra: Optional[torch.Tensor] = None) -> torch.Tensor:
        x = x + self.drop(self.attn(self.n1(x), key_padding_mask, extra))
        return x + self.drop(self.ff(self.n2(x)))


class Embedder(nn.Module):
    """Token + learned absolute position embedding."""

    def __init__(self, vocab: int, d: int, max_len: int, pad_id: int = 0,
                 dropout: float = 0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab, d, padding_idx=pad_id)
        self.pos = nn.Embedding(max_len, d)
        self.norm = nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)
        self.pad_id = pad_id

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, N = ids.shape
        pos = torch.arange(N, device=ids.device).unsqueeze(0).expand(B, N)
        x = self.drop(self.norm(self.tok(ids) + self.pos(pos)))
        return x, ids != self.pad_id


class Readout(nn.Module):
    """Classification head over the ``[CLS]`` position, optionally fused with
    an extra summary state so that hierarchical models can read from the level
    that actually holds the answer."""

    def __init__(self, d: int, n_classes: int, use_summary: bool = False):
        super().__init__()
        self.use_summary = use_summary
        self.norm = nn.LayerNorm(d * (2 if use_summary else 1))
        self.head = nn.Linear(d * (2 if use_summary else 1), n_classes)

    def forward(self, x: torch.Tensor,
                summary: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = x[:, 0]
        if self.use_summary:
            if summary is None:
                raise ValueError("readout configured with use_summary but got None")
            h = torch.cat([h, summary], dim=-1)
        return self.head(self.norm(h))


def init_weights(module: nn.Module) -> None:
    """One initialisation scheme for every model in the suite."""
    for m in module.modules():
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)
            if m.padding_idx is not None:
                with torch.no_grad():
                    m.weight[m.padding_idx].zero_()
