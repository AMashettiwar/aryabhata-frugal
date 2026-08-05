"""Nested Reduction (NR-10) — the primary synthetic reasoning benchmark.

An item is a nested expression over the digits 0-9 built from three reduction
operators, and the label is its value:

    MIN ( 7 MAX ( 3 SUM ( 2 9 ) ) 4 )   ->   3

The complexity axis is **nesting depth**. Training draws depths 1-3; the
preregistered out-of-distribution split draws depths 4-5, which appear nowhere
in training. Evaluating a value therefore requires composing one more reduction
than any training item ever did.

Controlling the length confound
-------------------------------
Nesting deeper makes an expression longer, so a naive generator produces an OOD
split that is both deeper *and* longer than training — and then a model that
merely fails on long inputs looks like a model that fails to recurse. This
generator decouples the two axes by giving every node a random arity in
``arity_range`` and padding all splits to one fixed width:

* **train** — depths 1-3, arity 2-6, so training lengths span roughly the full
  range the task ever produces.
* **test_ood_deep** — depths 4-5, arity 2-3, deliberately *narrow* so that its
  lengths sit inside the training length range.

The generated splits are checked by
:meth:`foundry.benchmarks.base.Benchmark.overlap_report`, which reports the
fraction of OOD items whose length falls inside the training range. The
preregistration requires that fraction to be at least 0.90, and the value is
published with the results.

A second OOD split, ``test_ood_wide``, holds depth in the training range but
pushes arity beyond it. It exists as a discriminating control: a model that has
learned to iterate a reduction should generalise to deeper nesting, whereas a
model that has learned a shallow pattern-matching shortcut should degrade on
both splits roughly alike. The two splits' *relative* degradation is therefore
informative about mechanism, not just about difficulty.
"""
from __future__ import annotations

__all__ = ["OP_NAMES", "NestedReduction"]

import random
from collections.abc import Sequence
from typing import ClassVar

import torch

from foundry.benchmarks.base import Benchmark, Split, TaskMeta

# --- token layout ------------------------------------------------------
PAD_ID = 0
CLS_ID = 1
DIGIT_BASE = 2          # digits 0-9 occupy ids 2..11
OP_BASE = 12            # MIN, MAX, SUM occupy ids 12..14
OPEN_ID = 15
CLOSE_ID = 16
VOCAB_SIZE = 17

OP_NAMES = ("MIN", "MAX", "SUM")


def _apply(op: int, values: Sequence[int]) -> int:
    if op == 0:
        return min(values)
    if op == 1:
        return max(values)
    return sum(values) % 10


class _Node:
    __slots__ = ("children", "depth", "op", "value")

    def __init__(self, op: int | None, children: list[_Node] | None,
                 value: int | None, depth: int):
        self.op, self.children, self.value, self.depth = op, children, value, depth


class NestedReduction(Benchmark):
    """Nested reduction over digits with a held-out nesting depth range."""

    ood_splits = ("test_ood_deep", "test_ood_wide")
    chance_accuracy = 0.10  # 10 balanced-ish classes

    #: (min_depth, max_depth, min_arity, max_arity) per split.
    SPLIT_SPEC: ClassVar[dict[str, tuple[int, int, int, int]]] = {
        "train":         (1, 3, 2, 6),
        "val_id":        (1, 3, 2, 6),
        "test_id":       (1, 3, 2, 6),
        "test_ood_deep": (4, 5, 2, 3),
        "test_ood_wide": (2, 3, 7, 9),
    }

    def __init__(self, max_seq_len: int = 48):
        self.max_seq_len = max_seq_len
        self.meta = TaskMeta(
            name="nested_reduction_10",
            task_family="reasoning",
            vocab_size=VOCAB_SIZE,
            max_seq_len=max_seq_len,
            n_classes=10,
            pad_id=PAD_ID,
            cls_id=CLS_ID,
            description=(
                "Evaluate a nested MIN/MAX/SUM-mod-10 expression over digits. "
                "Complexity axis is nesting depth; depths 4-5 are held out."
            ),
        )

    # ------------------------------------------------------------------
    def _build_tree(self, rng: random.Random, depth: int,
                    min_arity: int, max_arity: int) -> _Node:
        """Build a tree of *exactly* ``depth``.

        Exactly one child recurses to ``depth - 1``; the rest are leaves. This
        keeps token count linear in depth (rather than exponential), which is
        what makes it possible to hold length roughly fixed while varying depth.
        """
        if depth == 0:
            v = rng.randrange(10)
            return _Node(None, None, v, 0)
        arity = rng.randint(min_arity, max_arity)
        deep_slot = rng.randrange(arity)
        children: list[_Node] = []
        for i in range(arity):
            child_depth = depth - 1 if i == deep_slot else 0
            children.append(self._build_tree(rng, child_depth, min_arity, max_arity))
        op = rng.randrange(len(OP_NAMES))
        # Children are fully built here, so every value is set.
        value = _apply(op, [c.value for c in children if c.value is not None])
        return _Node(op, children, value, depth)

    @staticmethod
    def _tokenise(node: _Node, out: list[int]) -> None:
        if node.children is None:
            assert node.value is not None, "leaf node must carry a value"
            out.append(DIGIT_BASE + node.value)
            return
        assert node.op is not None, "branch node must carry an operator"
        out.append(OP_BASE + node.op)
        out.append(OPEN_ID)
        for c in node.children:
            NestedReduction._tokenise(c, out)
        out.append(CLOSE_ID)

    # ------------------------------------------------------------------
    def generate(self, split: str, n: int, seed: int) -> Split:
        if split not in self.SPLIT_SPEC:
            raise KeyError(f"unknown split {split!r}; "
                           f"available: {sorted(self.SPLIT_SPEC)}")
        d_lo, d_hi, a_lo, a_hi = self.SPLIT_SPEC[split]
        rng = random.Random(seed)

        xs: list[list[int]] = []
        ys: list[int] = []
        lens: list[int] = []
        diffs: list[int] = []
        seen: set[tuple[int, ...]] = set()
        attempts = 0
        max_attempts = n * 60
        while len(xs) < n and attempts < max_attempts:
            attempts += 1
            depth = rng.randint(d_lo, d_hi)
            node = self._build_tree(rng, depth, a_lo, a_hi)
            toks: list[int] = [CLS_ID]
            self._tokenise(node, toks)
            if len(toks) > self.max_seq_len:
                continue
            key = tuple(toks)
            if key in seen:      # exact duplicates would inflate accuracy
                continue
            seen.add(key)
            lens.append(len(toks))
            diffs.append(depth)
            assert node.value is not None
            ys.append(node.value)
            toks = toks + [PAD_ID] * (self.max_seq_len - len(toks))
            xs.append(toks)

        if len(xs) < n:
            raise RuntimeError(
                f"{split}: generated only {len(xs)}/{n} unique items within "
                f"max_seq_len={self.max_seq_len}; widen the length budget or "
                f"reduce n")

        return Split(
            name=split,
            x=torch.tensor(xs, dtype=torch.long),
            y=torch.tensor(ys, dtype=torch.long),
            lengths=torch.tensor(lens, dtype=torch.long),
            difficulty=torch.tensor(diffs, dtype=torch.long),
            is_ood=split in self.ood_splits,
            meta={"depth_range": [d_lo, d_hi], "arity_range": [a_lo, a_hi],
                  "seed": seed},
        )

    # ------------------------------------------------------------------
    @staticmethod
    def decode(tokens: Sequence[int]) -> str:  # pragma: no cover - debugging aid
        parts = []
        for t in tokens:
            if t == PAD_ID:
                break
            if t == CLS_ID:
                continue
            if DIGIT_BASE <= t < DIGIT_BASE + 10:
                parts.append(str(t - DIGIT_BASE))
            elif OP_BASE <= t < OP_BASE + len(OP_NAMES):
                parts.append(OP_NAMES[t - OP_BASE])
            elif t == OPEN_ID:
                parts.append("(")
            elif t == CLOSE_ID:
                parts.append(")")
        return " ".join(parts)
