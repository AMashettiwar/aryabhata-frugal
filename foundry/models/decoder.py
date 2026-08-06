"""Shared autoregressive decoder and the encoder-decoder wrapper.

**One decoder, every architecture.** The decoder is identical in structure,
parameter count and initialisation for every model in a seq2seq comparison, so a
difference in results is a difference in *encoders*. Giving each architecture
its own decoder would make the comparison unfalsifiable: any gap could be the
decoder's.

The encoder contract is narrow on purpose — a model needs only

    encode(src_ids) -> (memory: (B, N, d), memory_mask: (B, N) bool)

to participate. `EncoderAdapter` derives that from the existing classification
models without changing them, so the encoders under test are the same objects
the classification benchmarks exercised.

Compute accounting: `train_flops_per_step` and `inference_flops_per_example` are
measured over the *whole* encoder-decoder, through the same
`FlopCounterMode` methodology as the classification path. Decoder cost is
therefore inside the budget matching, not excluded from it.
"""
from __future__ import annotations

__all__ = [
    "EncoderAdapter",
    "EncoderDecoder",
    "GenerationOutput",
    "SharedDecoder",
    "sequence_loss",
    "token_accuracy",
]

from dataclasses import dataclass
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

from foundry.benchmarks.seq2seq import BOS_ID, EOS_ID, PAD_ID
from foundry.models.common import FeedForward, init_weights


class SupportsEncode(Protocol):
    def encode(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...


@dataclass
class GenerationOutput:
    tokens: torch.Tensor          # (B, L) generated ids, EOS-terminated, PAD-filled
    finished: torch.Tensor        # (B,) bool — did it emit EOS within budget?
    steps_used: torch.Tensor      # (B,) decode steps before EOS


class _DecoderBlock(nn.Module):
    """Pre-LN block: causal self-attention, cross-attention, feed-forward."""

    def __init__(self, d: int, n_heads: int, ff_mult: int, dropout: float):
        super().__init__()
        self.h, self.dk = n_heads, d // n_heads
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.self_qkv = nn.Linear(d, 3 * d)
        self.self_proj = nn.Linear(d, d)
        self.q = nn.Linear(d, d)
        self.kv = nn.Linear(d, 2 * d)
        self.cross_proj = nn.Linear(d, d)
        self.ff = FeedForward(d, ff_mult, dropout)
        self.dropout = dropout

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return x.view(b, n, self.h, self.dk).transpose(1, 2)

    def forward(self, x: torch.Tensor, memory: torch.Tensor,
                memory_mask: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.n1(x)
        q, k, v = (self._heads(z) for z in self.self_qkv(h).chunk(3, dim=-1))
        attn = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            dropout_p=self.dropout if self.training else 0.0)
        x = x + self.self_proj(attn.transpose(1, 2).reshape(b, t, d))

        h = self.n2(x)
        qc = self._heads(self.q(h))
        kc, vc = (self._heads(z) for z in self.kv(memory).chunk(2, dim=-1))
        cross = F.scaled_dot_product_attention(
            qc, kc, vc, attn_mask=memory_mask[:, None, None, :],
            dropout_p=self.dropout if self.training else 0.0)
        x = x + self.cross_proj(cross.transpose(1, 2).reshape(b, t, d))

        return x + self.ff(self.n3(x))


class SharedDecoder(nn.Module):
    """Autoregressive transformer decoder. Identical across architectures."""

    def __init__(self, vocab: int, d_model: int, max_tgt_len: int,
                 n_heads: int = 4, n_layers: int = 2, ff_mult: int = 4,
                 dropout: float = 0.0):
        super().__init__()
        self.tok = nn.Embedding(vocab, d_model, padding_idx=PAD_ID)
        self.pos = nn.Embedding(max_tgt_len, d_model)
        self.in_norm = nn.LayerNorm(d_model)
        self.blocks = nn.ModuleList([
            _DecoderBlock(d_model, n_heads, ff_mult, dropout)
            for _ in range(n_layers)])
        self.out_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab)
        self.max_tgt_len = max_tgt_len

    def forward(self, tgt_in: torch.Tensor, memory: torch.Tensor,
                memory_mask: torch.Tensor) -> torch.Tensor:
        b, t = tgt_in.shape
        pos = torch.arange(t, device=tgt_in.device).unsqueeze(0).expand(b, t)
        x = self.in_norm(self.tok(tgt_in) + self.pos(pos))
        for blk in self.blocks:
            x = blk(x, memory, memory_mask)
        return self.head(self.out_norm(x))


class EncoderAdapter(nn.Module):
    """Expose an existing classification model as an encoder.

    Wraps the model's own embedding and body and returns per-token states,
    without touching the model. The encoders in a seq2seq comparison are
    therefore the same objects the classification benchmarks used.
    """

    def __init__(self, model: nn.Module):
        super().__init__()
        self.model = model
        if not hasattr(model, "encode"):
            raise TypeError(
                f"{type(model).__name__} does not implement encode(); a model "
                f"that cannot produce per-token states cannot participate in a "
                f"seq2seq comparison, and must be excluded rather than adapted "
                f"into something else")

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.encode(ids)


class EncoderDecoder(nn.Module):
    """Encoder under test + the shared decoder."""

    def __init__(self, encoder: nn.Module, vocab: int, d_model: int,
                 max_tgt_len: int, n_heads: int = 4, decoder_layers: int = 2,
                 ff_mult: int = 4, dropout: float = 0.0):
        super().__init__()
        self.encoder = EncoderAdapter(encoder)
        self.decoder = SharedDecoder(vocab, d_model, max_tgt_len, n_heads,
                                     decoder_layers, ff_mult, dropout)
        init_weights(self.decoder)
        self.max_tgt_len = max_tgt_len

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Teacher-forced: one pass, all positions."""
        memory, memory_mask = self.encoder(src)
        return self.decoder(tgt_in, memory, memory_mask)

    @torch.no_grad()
    def generate(self, src: torch.Tensor,
                 max_len: int | None = None) -> GenerationOutput:
        """Greedy autoregressive decoding with a hard length cap.

        The cap is the nontermination protection: a model that never emits EOS
        stops at ``max_len`` and is *recorded* as non-terminating rather than
        looping. Rows that have finished are frozen — once EOS is emitted the
        row is padded, so a finished sequence cannot be extended by later steps.
        """
        limit = min(max_len or self.max_tgt_len, self.max_tgt_len)
        b = src.shape[0]
        device = src.device
        memory, memory_mask = self.encoder(src)

        tokens = torch.full((b, limit), PAD_ID, dtype=torch.long, device=device)
        running = torch.ones(b, dtype=torch.bool, device=device)
        steps_used = torch.zeros(b, dtype=torch.long, device=device)
        prefix = torch.full((b, 1), BOS_ID, dtype=torch.long, device=device)

        for step in range(limit):
            logits = self.decoder(prefix, memory, memory_mask)[:, -1]
            nxt = logits.argmax(dim=-1)
            nxt = torch.where(running, nxt,
                              torch.full_like(nxt, PAD_ID))
            tokens[:, step] = nxt
            steps_used += running.long()
            running = running & (nxt != EOS_ID)
            if not bool(running.any()):
                break
            prefix = torch.cat([prefix, nxt.unsqueeze(1)], dim=1)

        return GenerationOutput(tokens=tokens, finished=~running,
                                steps_used=steps_used)


def sequence_loss(logits: torch.Tensor, tgt_out: torch.Tensor,
                  label_smoothing: float = 0.0) -> torch.Tensor:
    """Token-level cross entropy over non-padding target positions."""
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), tgt_out.reshape(-1),
        ignore_index=PAD_ID, label_smoothing=label_smoothing)


def token_accuracy(logits: torch.Tensor, tgt_out: torch.Tensor) -> float:
    """Teacher-forced token accuracy, for training curves only.

    Not a headline metric: it is measured with the reference prefix supplied,
    so it is systematically optimistic relative to free-running generation.
    """
    mask = tgt_out != PAD_ID
    if not bool(mask.any()):
        return 0.0
    correct = (logits.argmax(dim=-1) == tgt_out) & mask
    return float(correct.sum()) / float(mask.sum())
