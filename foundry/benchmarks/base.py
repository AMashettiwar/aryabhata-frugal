"""Benchmark interface.

A benchmark is a deterministic generator of labelled splits. Two conventions
carry scientific weight and are enforced by construction:

* **Data seeds are independent of model seeds.** Every architecture in a
  comparison sees byte-identical data, so seed variance measures the model's
  initialisation and data *ordering*, not a different dataset. This is what
  makes the per-item paired tests in :mod:`foundry.stats` legitimate.
* **Out-of-distribution splits are declared by the generator**, not carved out
  after the fact. ``Benchmark.ood_splits`` is fixed when the task is written;
  the protocol forbids choosing an evaluation split after seeing results, and
  the only way to make that stick is to make the split part of the task.
"""
from __future__ import annotations

__all__ = ["Benchmark", "Split", "TaskMeta"]

from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from typing import Any

import torch


@dataclass(frozen=True)
class TaskMeta:
    """Everything a model needs to know about a task to be built for it."""

    name: str
    task_family: str          # reasoning | memory | planning | continual_learning
    vocab_size: int
    max_seq_len: int
    n_classes: int
    pad_id: int = 0
    cls_id: int = 1
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class Split:
    """A materialised dataset split."""

    name: str
    x: torch.Tensor           # (n, L) int64 token ids, right-padded
    y: torch.Tensor           # (n,)   int64 labels
    lengths: torch.Tensor     # (n,)   int64 true lengths, before padding
    difficulty: torch.Tensor  # (n,)   int64 the task's complexity axis (e.g. depth)
    is_ood: bool = False
    #: (n, n_classes) bool. Set when several answers are equally correct — e.g.
    #: a planning item with two optimal first moves. When present, training uses
    #: a soft target uniform over the valid set and scoring credits any member,
    #: so a model is not punished for breaking a tie differently than the
    #: generator did.
    y_valid: torch.Tensor | None = None
    meta: dict[str, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.x.shape[0])

    def content_hash(self) -> str:
        """SHA-256 over the split's tokens, labels and difficulty.

        Computed at generation time and stored in ``meta['content_sha256']`` by
        :meth:`Benchmark.build_all`, so a run record can cite the hash of the
        data it actually trained on rather than a hash recomputed later from
        code that may since have changed.
        """
        from foundry.provenance.hashing import hash_json, hash_tensor
        return hash_json({
            "name": self.name,
            "x": hash_tensor(self.x),
            "y": hash_tensor(self.y),
            "difficulty": hash_tensor(self.difficulty),
            "y_valid": hash_tensor(self.y_valid) if self.y_valid is not None else None,
            "n": len(self),
        })

    def majority_class_rate(self) -> float:
        """Accuracy of always predicting this split's most frequent label.

        Reported next to every accuracy: some splits are not label-balanced, and
        a model can look above chance while being below the constant predictor.
        """
        if len(self) == 0:
            return 0.0
        return float(torch.bincount(self.y).max()) / len(self)

    def length_summary(self) -> dict[str, float]:
        L = self.lengths.float()
        return {"min": float(L.min()), "p05": float(L.quantile(0.05)),
                "mean": float(L.mean()), "p95": float(L.quantile(0.95)),
                "max": float(L.max())}


class Benchmark:
    """Base class. Subclasses implement :meth:`generate`."""

    meta: TaskMeta
    #: Names of splits held out as out-of-distribution. Fixed at authoring time.
    ood_splits: Sequence[str] = ()
    #: Chance-level accuracy, used by the divergence exclusion rule.
    chance_accuracy: float = 0.0

    def generate(self, split: str, n: int, seed: int) -> Split:  # pragma: no cover
        raise NotImplementedError

    def build_all(self, sizes: dict[str, int], data_seed: int) -> dict[str, Split]:
        """Materialise every requested split from one root data seed.

        Each split gets a distinct derived seed so that enlarging one split does
        not shift the contents of another — otherwise a change to the test-set
        size would silently change the training set.
        """
        out: dict[str, Split] = {}
        for i, (name, n) in enumerate(sorted(sizes.items())):
            split = self.generate(name, n, seed=data_seed * 1000 + i)
            # Hash at generation time, not on demand later. A hash recomputed
            # after the fact is a hash of whatever the generator does *now*,
            # which is exactly the thing it is supposed to detect changing.
            split.meta["content_sha256"] = split.content_hash()
            split.meta["generated_by_data_seed"] = data_seed
            out[name] = split
        return out

    def split_hashes(self, splits: dict[str, Split]) -> dict[str, str]:
        """Stored split hashes, for citation in a run record."""
        return {name: sp.meta.get("content_sha256", "") for name, sp in splits.items()}

    def overlap_report(self, splits: dict[str, Split],
                       train_split: str = "train") -> dict[str, Any]:
        """Report length and difficulty overlap between train and OOD splits.

        Depth-generalisation claims are worthless if the OOD split is merely
        *longer* than anything seen in training, because then a length effect is
        indistinguishable from a depth effect. This report is emitted with every
        result so the confound is visible rather than argued about.
        """
        tr = splits[train_split]
        tr_lo, tr_hi = float(tr.lengths.min()), float(tr.lengths.max())
        rep: dict[str, Any] = {
            "train_lengths": tr.length_summary(),
            "train_difficulty": sorted({int(d) for d in tr.difficulty.tolist()}),
            "splits": {},
        }
        for name, s in splits.items():
            if name == train_split:
                continue
            covered = ((s.lengths >= tr_lo) & (s.lengths <= tr_hi)).float().mean()
            rep["splits"][name] = {
                "lengths": s.length_summary(),
                "difficulty": sorted({int(d) for d in s.difficulty.tolist()}),
                "fraction_within_train_length_range": round(float(covered), 4),
                "is_ood": s.is_ood,
            }
        return rep
