"""Benchmark-agnostic sequence-to-sequence task interface.

Nothing here knows what SCAN is. A benchmark supplies pairs of token lists; this
module handles vocabulary, special tokens, padding, teacher-forcing tensors and
scoring. Any other seq2seq benchmark reuses it unchanged.

Layout of one example
---------------------
Given source ``s = [s1..sn]`` and target ``t = [t1..tm]``::

    src        = [s1 .. sn, PAD ..]                 length max_src
    tgt_in     = [BOS, t1 .. tm, PAD ..]            length max_tgt   (decoder input)
    tgt_out    = [t1 .. tm, EOS, PAD ..]            length max_tgt   (loss target)

``tgt_in`` and ``tgt_out`` are the same sequence shifted by one, which is what
makes a single forward pass teacher-forced: position *i* of the decoder sees
``tgt_in[:i+1]`` and must predict ``tgt_out[i]``.

Scoring beyond accuracy
-----------------------
Exact-match accuracy alone hides *how* a model fails, so four failure modes are
counted separately:

``invalid_token``          emitted a token outside the target vocabulary
``premature_termination``  emitted EOS before the reference ended
``nontermination``         never emitted EOS within the decode budget
``wrong_content``          terminated correctly, but the tokens are wrong

A model that scores 0% exact match because it never terminates is a different
object from one that terminates immediately, and the report must be able to say
which.
"""
from __future__ import annotations

__all__ = [
    "BOS_ID",
    "EOS_ID",
    "N_SPECIAL",
    "PAD_ID",
    "Seq2SeqBenchmark",
    "Seq2SeqSplit",
    "Seq2SeqTaskMeta",
    "Vocabulary",
    "score_sequences",
]

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
N_SPECIAL = 3


class Vocabulary:
    """Joint source/target vocabulary with reserved special tokens.

    One vocabulary for both sides, so every model uses identical embedding and
    output-projection shapes and the comparison cannot be confounded by a
    tokenisation difference. Source-only and target-only id sets are tracked so
    that emitting a source token in the output can be counted as invalid.
    """

    def __init__(self, source_tokens: Sequence[str], target_tokens: Sequence[str]):
        self.itos: list[str] = ["<pad>", "<bos>", "<eos>"]
        self.stoi: dict[str, int] = {t: i for i, t in enumerate(self.itos)}
        self.source_ids: set[int] = set()
        self.target_ids: set[int] = set()
        for tok in sorted(set(source_tokens)):
            self.source_ids.add(self._add(tok))
        for tok in sorted(set(target_tokens)):
            self.target_ids.add(self._add(tok))

    def _add(self, token: str) -> int:
        if token not in self.stoi:
            self.stoi[token] = len(self.itos)
            self.itos.append(token)
        return self.stoi[token]

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: Sequence[str]) -> list[int]:
        return [self.stoi[t] for t in tokens]

    def decode(self, ids: Sequence[int]) -> list[str]:
        return [self.itos[i] for i in ids
                if i not in (PAD_ID, BOS_ID, EOS_ID)]

    def to_dict(self) -> dict[str, Any]:
        return {"size": len(self), "itos": self.itos,
                "n_source_tokens": len(self.source_ids),
                "n_target_tokens": len(self.target_ids)}


@dataclass(frozen=True)
class Seq2SeqTaskMeta:
    """What a model needs to be built for a seq2seq task."""

    name: str
    task_family: str
    vocab_size: int
    max_src_len: int
    max_tgt_len: int
    pad_id: int = PAD_ID
    bos_id: int = BOS_ID
    eos_id: int = EOS_ID
    description: str = ""
    #: Ids legal in a generated sequence. Anything else is an invalid emission.
    target_ids: tuple[int, ...] = ()

    # The classification runner reads these; seq2seq has no fixed class count,
    # so ``n_classes`` is the vocabulary and ``max_seq_len`` is the source width.
    @property
    def n_classes(self) -> int:
        return self.vocab_size

    @property
    def max_seq_len(self) -> int:
        return self.max_src_len

    @property
    def cls_id(self) -> int:
        return self.bos_id

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_ids"] = list(self.target_ids)
        return d


@dataclass
class Seq2SeqSplit:
    """A materialised seq2seq split."""

    name: str
    src: torch.Tensor          # (n, max_src) int64
    tgt_in: torch.Tensor       # (n, max_tgt) int64, BOS-prefixed
    tgt_out: torch.Tensor      # (n, max_tgt) int64, EOS-terminated
    src_len: torch.Tensor      # (n,)
    tgt_len: torch.Tensor      # (n,) reference length excluding EOS
    is_ood: bool = False
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.src.shape[0])

    @property
    def src_mask(self) -> torch.Tensor:
        return self.src != PAD_ID

    @property
    def tgt_mask(self) -> torch.Tensor:
        """True where a loss target exists (i.e. not padding)."""
        return self.tgt_out != PAD_ID

    def content_hash(self) -> str:
        from foundry.provenance.hashing import hash_json, hash_tensor
        return hash_json({
            "name": self.name,
            "src": hash_tensor(self.src),
            "tgt_out": hash_tensor(self.tgt_out),
            "n": len(self),
        })

    def length_summary(self) -> dict[str, float]:
        return {
            "src_min": float(self.src_len.min()), "src_max": float(self.src_len.max()),
            "src_mean": float(self.src_len.float().mean()),
            "tgt_min": float(self.tgt_len.min()), "tgt_max": float(self.tgt_len.max()),
            "tgt_mean": float(self.tgt_len.float().mean()),
        }


def build_split(name: str, pairs: Sequence[tuple[Sequence[str], Sequence[str]]],
                vocab: Vocabulary, max_src: int, max_tgt: int,
                is_ood: bool = False,
                meta: dict[str, Any] | None = None) -> Seq2SeqSplit:
    """Tensorise pairs. Examples exceeding a length budget are an error, not a
    silent truncation — truncating would change the task."""
    n = len(pairs)
    src = torch.full((n, max_src), PAD_ID, dtype=torch.long)
    tgt_in = torch.full((n, max_tgt), PAD_ID, dtype=torch.long)
    tgt_out = torch.full((n, max_tgt), PAD_ID, dtype=torch.long)
    src_len = torch.zeros(n, dtype=torch.long)
    tgt_len = torch.zeros(n, dtype=torch.long)

    for i, (s, t) in enumerate(pairs):
        s_ids, t_ids = vocab.encode(s), vocab.encode(t)
        if len(s_ids) > max_src:
            raise ValueError(f"{name}[{i}]: source length {len(s_ids)} exceeds "
                             f"max_src {max_src}; widen the budget rather than "
                             f"truncating, which would change the task")
        if len(t_ids) + 1 > max_tgt:
            raise ValueError(f"{name}[{i}]: target length {len(t_ids)}+EOS "
                             f"exceeds max_tgt {max_tgt}")
        src[i, :len(s_ids)] = torch.tensor(s_ids)
        src_len[i] = len(s_ids)
        tgt_in[i, 0] = BOS_ID
        tgt_in[i, 1:len(t_ids) + 1] = torch.tensor(t_ids)
        tgt_out[i, :len(t_ids)] = torch.tensor(t_ids)
        tgt_out[i, len(t_ids)] = EOS_ID
        tgt_len[i] = len(t_ids)

    return Seq2SeqSplit(name=name, src=src, tgt_in=tgt_in, tgt_out=tgt_out,
                        src_len=src_len, tgt_len=tgt_len, is_ood=is_ood,
                        meta=dict(meta or {}))


class Seq2SeqBenchmark:
    """Base class. Subclasses implement :meth:`build_splits`."""

    meta: Seq2SeqTaskMeta
    vocab: Vocabulary
    ood_splits: Sequence[str] = ()

    def build_splits(self) -> dict[str, Seq2SeqSplit]:  # pragma: no cover
        raise NotImplementedError

    def split_hashes(self, splits: dict[str, Seq2SeqSplit]) -> dict[str, str]:
        return {k: v.meta.get("content_sha256", "") for k, v in splits.items()}


def score_sequences(predicted: torch.Tensor, split: Seq2SeqSplit,
                    target_ids: Sequence[int]) -> dict[str, Any]:
    """Score greedy decodes against references.

    ``predicted`` is (n, L) of generated ids, EOS-terminated and PAD-filled.
    Returns exact-match and token accuracy plus a breakdown of failure modes,
    and a per-item correctness vector for paired statistics.
    """
    n = len(split)
    if predicted.shape[0] != n:
        # Scoring a partial decode against a full split would silently divide by
        # the wrong denominator and report an accuracy that means nothing.
        raise ValueError(
            f"predicted has {predicted.shape[0]} rows but split {split.name!r} "
            f"has {n}; score the split these predictions came from")
    legal = torch.zeros(max(int(predicted.max()) + 1,
                           int(split.tgt_out.max()) + 1, N_SPECIAL),
                        dtype=torch.bool)
    for i in target_ids:
        legal[i] = True
    legal[EOS_ID] = True
    legal[PAD_ID] = True

    exact = torch.zeros(n, dtype=torch.bool)
    invalid = torch.zeros(n, dtype=torch.bool)
    premature = torch.zeros(n, dtype=torch.bool)
    nonterm = torch.zeros(n, dtype=torch.bool)
    tok_correct = 0
    tok_total = 0

    for i in range(n):
        ref_len = int(split.tgt_len[i])
        ref = split.tgt_out[i, :ref_len]
        row = predicted[i]
        eos_pos = (row == EOS_ID).nonzero()
        if len(eos_pos) == 0:
            nonterm[i] = True
            hyp = row
        else:
            hyp = row[:int(eos_pos[0])]
            if len(hyp) < ref_len:
                premature[i] = True
        if len(hyp) and not bool(legal[hyp].all()):
            invalid[i] = True
        exact[i] = len(hyp) == ref_len and bool((hyp == ref).all())
        overlap = min(len(hyp), ref_len)
        if overlap:
            tok_correct += int((hyp[:overlap] == ref[:overlap]).sum())
        tok_total += ref_len

    wrong_content = (~exact) & (~invalid) & (~premature) & (~nonterm)
    return {
        "exact_match_accuracy": float(exact.float().mean()),
        "token_accuracy": tok_correct / max(tok_total, 1),
        "invalid_token_rate": float(invalid.float().mean()),
        "premature_termination_rate": float(premature.float().mean()),
        "nontermination_rate": float(nonterm.float().mean()),
        "wrong_content_rate": float(wrong_content.float().mean()),
        "correct": exact,
    }
