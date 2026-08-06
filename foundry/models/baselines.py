"""Required baselines.

The protocol forbids comparing a tuned proposal against untuned baselines, so
every model here shares the proposal's embedding, normalisation, initialisation,
readout and training loop, and each is given the same hyper-parameter search
budget. Differences that survive are structural.

Four families are implemented:

``Transformer``        standard pre-LN encoder; also serves as the depth-matched
                       and FLOP-matched control by varying ``n_layers``
``SelectiveSSM``       Mamba-family selective state-space model, bidirectional
                       so that a position-0 readout is not artificially blinded
``MemoryTransformer``  memory-augmented baseline with learned persistent slots
                       that are read from and written to at every layer
``TokenMixer``         parameter-matched neutral architecture (all-MLP mixer,
                       no attention and no recurrence)
"""
from __future__ import annotations

__all__ = ["MemoryTransformer", "SelectiveSSM", "TokenMixer", "Transformer"]


import torch
import torch.nn as nn
import torch.nn.functional as F

from foundry.models.common import (
    Embedder,
    FeedForward,
    ModelOutput,
    Readout,
    TransformerBlock,
    init_weights,
)


class Transformer(nn.Module):
    """Standard encoder. ``n_layers`` is the knob for budget matching."""

    def __init__(self, vocab: int, max_len: int, n_classes: int, *,
                 d_model: int = 96, n_heads: int = 4, n_layers: int = 4,
                 ff_mult: int = 4, dropout: float = 0.0, pad_id: int = 0):
        super().__init__()
        self.embed = Embedder(vocab, d_model, max_len, pad_id, dropout)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_mult, dropout)
            for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.readout = Readout(d_model, n_classes)
        self.n_layers = n_layers
        init_weights(self)

    def encode(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token states and validity mask, for seq2seq use."""
        x, mask = self.embed(ids)
        for blk in self.blocks:
            x = blk(x, key_padding_mask=mask)
        return self.norm(x), mask

    def forward(self, ids: torch.Tensor,
                force_steps: int | None = None) -> ModelOutput:
        memory, _ = self.encode(ids)
        return ModelOutput.plain(self.readout(memory), self.n_layers)


class _SelectiveScan(nn.Module):
    """One direction of a selective (input-dependent) state-space scan.

    The recurrence ``h_t = dA_t * h_{t-1} + dBx_t`` is evaluated by an
    associative (Hillis-Steele) scan rather than a step-by-step Python loop.
    Pairs compose as ``(a_l, b_l) then (a_r, b_r) -> (a_r a_l, a_r b_l + b_r)``,
    which is associative, so an inclusive scan needs ``ceil(log2 N)`` rounds of
    elementwise work instead of ``N`` sequential ones. Decays stay in ``(0, 1)``,
    so nothing overflows — unlike the divide-by-cumulative-product trick.

    This is a pure speed change: the computed recurrence is identical to the
    sequential one up to floating point, which
    ``tests/test_foundry_models.py`` checks against an explicit loop. It matters
    for fairness, not only throughput — a baseline ten times slower than the
    proposal because of Python overhead is a baseline that quietly gets fewer
    seeds, or gets dropped.
    """

    def __init__(self, d_inner: int, d_state: int, d_conv: int):
        super().__init__()
        self.d_inner, self.d_state = d_inner, d_state
        self.conv = nn.Conv1d(d_inner, d_inner, d_conv, groups=d_inner,
                              padding=d_conv - 1)
        self.x_proj = nn.Linear(d_inner, 2 * d_state + 1)
        self.dt_proj = nn.Linear(1, d_inner)
        self.A_log = nn.Parameter(
            torch.log(torch.arange(1, d_state + 1, dtype=torch.float32)
                      .repeat(d_inner, 1)))
        self.D = nn.Parameter(torch.ones(d_inner))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _B, N, _ = x.shape
        x = self.conv(x.transpose(1, 2))[..., :N].transpose(1, 2)
        x = F.silu(x)
        dt, Bm, Cm = torch.split(
            self.x_proj(x), [1, self.d_state, self.d_state], dim=-1)
        dt = F.softplus(self.dt_proj(dt))                     # (B,N,d_inner)
        A = -torch.exp(self.A_log)                            # (d_inner,d_state)
        a = torch.exp(dt.unsqueeze(-1) * A)                   # (B,N,d_inner,d_state)
        b = dt.unsqueeze(-1) * Bm.unsqueeze(2) * x.unsqueeze(-1)

        shift = 1
        while shift < N:
            # Identity element of the composition is (a=1, b=0), so positions
            # with no partner at distance `shift` compose with the identity.
            a_prev = F.pad(a[:, :-shift], (0, 0, 0, 0, shift, 0), value=1.0)
            b_prev = F.pad(b[:, :-shift], (0, 0, 0, 0, shift, 0), value=0.0)
            b = a * b_prev + b
            a = a * a_prev
            shift *= 2

        return torch.einsum("btdn,btn->btd", b, Cm) + self.D * x


class SelectiveSSM(nn.Module):
    """Bidirectional Mamba-family baseline.

    Bidirectional because the suite reads out at position 0: a causal scan would
    have seen nothing there, and the resulting number would say something about
    the readout convention rather than about state-space models.
    """

    def __init__(self, vocab: int, max_len: int, n_classes: int, *,
                 d_model: int = 96, n_layers: int = 4, d_state: int = 8,
                 expand: int = 2, d_conv: int = 4, dropout: float = 0.0,
                 pad_id: int = 0, **_ignored):
        super().__init__()
        d_inner = expand * d_model
        self.embed = Embedder(vocab, d_model, max_len, pad_id, dropout)
        self.norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.in_proj = nn.ModuleList([
            nn.Linear(d_model, 2 * d_inner) for _ in range(n_layers)])
        self.fwd = nn.ModuleList([
            _SelectiveScan(d_inner, d_state, d_conv) for _ in range(n_layers)])
        self.bwd = nn.ModuleList([
            _SelectiveScan(d_inner, d_state, d_conv) for _ in range(n_layers)])
        self.out_proj = nn.ModuleList([
            nn.Linear(d_inner, d_model) for _ in range(n_layers)])
        self.ff = nn.ModuleList([FeedForward(d_model) for _ in range(n_layers)])
        self.ff_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.readout = Readout(d_model, n_classes)
        self.n_layers = n_layers
        init_weights(self)

    def encode(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token states and validity mask, for seq2seq use."""
        x, mask = self.embed(ids)
        m = mask.unsqueeze(-1).to(x.dtype)
        for i in range(self.n_layers):
            u, z = self.in_proj[i](self.norms[i](x)).chunk(2, dim=-1)
            u = u * m  # padding must not leak into the recurrence
            y = self.fwd[i](u) + self.bwd[i](u.flip(1)).flip(1)
            x = x + self.out_proj[i](y * F.silu(z))
            x = x + self.ff[i](self.ff_norms[i](x))
        return self.norm(x), mask

    def forward(self, ids: torch.Tensor,
                force_steps: int | None = None) -> ModelOutput:
        memory, _ = self.encode(ids)
        return ModelOutput.plain(self.readout(memory), self.n_layers)


class MemoryTransformer(nn.Module):
    """Transformer with learned persistent memory slots, read and written each layer."""

    def __init__(self, vocab: int, max_len: int, n_classes: int, *,
                 d_model: int = 96, n_heads: int = 4, n_layers: int = 4,
                 n_memory: int = 8, ff_mult: int = 4, dropout: float = 0.0,
                 pad_id: int = 0):
        super().__init__()
        self.embed = Embedder(vocab, d_model, max_len, pad_id, dropout)
        self.memory = nn.Parameter(torch.zeros(1, n_memory, d_model))
        nn.init.normal_(self.memory, std=0.02)
        self.blocks = nn.ModuleList([
            TransformerBlock(d_model, n_heads, ff_mult, dropout)
            for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.readout = Readout(d_model, n_classes)
        self.n_memory, self.n_layers = n_memory, n_layers
        init_weights(self)

    def encode(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token states and validity mask. Memory slots are dropped
        from the returned memory: they are a workspace, not source positions."""
        x, mask = self.embed(ids)
        B = x.shape[0]
        mem = self.memory.expand(B, -1, -1)
        # Slots join the sequence, so every layer both reads from and writes to
        # them; they persist across layers as a workspace.
        joint = torch.cat([mem, x], dim=1)
        joint_mask = torch.cat(
            [torch.ones(B, self.n_memory, dtype=torch.bool, device=x.device),
             mask], dim=1)
        for blk in self.blocks:
            joint = blk(joint, key_padding_mask=joint_mask)
        out = joint[:, self.n_memory:]
        return self.norm(out), mask

    def forward(self, ids: torch.Tensor,
                force_steps: int | None = None) -> ModelOutput:
        memory, _ = self.encode(ids)
        return ModelOutput.plain(self.readout(memory), self.n_layers)


class TokenMixer(nn.Module):
    """All-MLP neutral architecture: no attention, no recurrence, no hierarchy.

    Present so that any reported gain can be checked against a model that has
    the same parameters and sees the same data but has none of the structural
    machinery under discussion.
    """

    def __init__(self, vocab: int, max_len: int, n_classes: int, *,
                 d_model: int = 96, n_layers: int = 4, token_mult: int = 2,
                 ff_mult: int = 4, dropout: float = 0.0, pad_id: int = 0,
                 **_ignored):
        super().__init__()
        self.embed = Embedder(vocab, d_model, max_len, pad_id, dropout)
        self.max_len = max_len
        self.tok_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.tok_mix = nn.ModuleList([
            nn.Sequential(nn.Linear(max_len, token_mult * max_len), nn.GELU(),
                          nn.Linear(token_mult * max_len, max_len))
            for _ in range(n_layers)])
        self.ch_norms = nn.ModuleList([nn.LayerNorm(d_model) for _ in range(n_layers)])
        self.ch_mix = nn.ModuleList([
            FeedForward(d_model, ff_mult, dropout) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(d_model)
        self.readout = Readout(d_model, n_classes)
        self.n_layers = n_layers
        init_weights(self)

    def encode(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token states and validity mask.

        Note the fixed-width constraint: the token-mixing MLP has one weight
        per position, so every batch must be padded to ``max_len``. This is a
        real architectural limitation, not a wrapper detail, and it is why
        this model is the weakest seq2seq encoder in the suite.
        """
        x, mask = self.embed(ids)
        N = x.shape[1]
        if self.max_len != N:
            raise ValueError(
                f"TokenMixer is built for a fixed width of {self.max_len} tokens "
                f"but received {N}; pad the batch to the task's max_seq_len")
        m = mask.unsqueeze(-1).to(x.dtype)
        for i in range(self.n_layers):
            h = self.tok_norms[i](x * m).transpose(1, 2)
            x = x + self.tok_mix[i](h).transpose(1, 2)
            x = x + self.ch_mix[i](self.ch_norms[i](x))
        return self.norm(x), mask

    def forward(self, ids: torch.Tensor,
                force_steps: int | None = None) -> ModelOutput:
        memory, _ = self.encode(ids)
        return ModelOutput.plain(self.readout(memory), self.n_layers)
