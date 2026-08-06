"""SCAN as a runnable seq2seq benchmark.

Data provenance, licence and content pins live in
:class:`foundry.benchmarks.external.ScanLengthSplit`; this module turns those
pinned files into tensors. The split is the authors' published one, used
verbatim — no re-splitting, no re-balancing, no subsampling.

Two splits are exposed:

``simple``  the authors' simple split. Used only as the **baseline
            reproduction check**: a working pipeline must reach near-ceiling
            exact match here. A pipeline that cannot is broken, and no result
            from the length split means anything until it does.
``length``  the preregistered evaluation. Training targets are at most 22
            actions; every test target is longer, so the test set requires
            composing more steps than any training example did.

A validation split is carved from *training* data only, so model selection never
touches a test split. It is carved deterministically from a declared data seed.
"""
from __future__ import annotations

__all__ = ["ScanSeq2Seq"]

import random
from typing import Any

from foundry.benchmarks.external import ScanLengthSplit
from foundry.benchmarks.seq2seq import (
    Seq2SeqBenchmark,
    Seq2SeqSplit,
    Seq2SeqTaskMeta,
    Vocabulary,
    build_split,
)


class ScanSeq2Seq(Seq2SeqBenchmark):
    """SCAN length split, plus the simple split for baseline validation."""

    ood_splits = ("test_ood_length",)

    def __init__(self, val_fraction: float = 0.05, data_seed: int = 20260202,
                 adapter: ScanLengthSplit | None = None):
        self.adapter = adapter or ScanLengthSplit()
        self.val_fraction = val_fraction
        self.data_seed = data_seed
        paths = self.adapter.fetch_all()
        self._train = self.adapter._parse(paths["scan_train_length.txt"])
        self._test = self.adapter._parse(paths["scan_test_length.txt"])
        self._simple = self.adapter._parse(paths["scan_train_simple.txt"])
        self._simple_test = self.adapter._parse(paths["scan_test_simple.txt"])

        src_tokens = [t for pairs in (self._train, self._test, self._simple, self._simple_test)
                      for c, _ in pairs for t in c]
        tgt_tokens = [t for pairs in (self._train, self._test, self._simple, self._simple_test)
                      for _, a in pairs for t in a]
        self.vocab = Vocabulary(src_tokens, tgt_tokens)

        max_src = max(len(c) for pairs in (self._train, self._test, self._simple, self._simple_test)
                      for c, _ in pairs)
        max_tgt = max(len(a) for pairs in (self._train, self._test, self._simple, self._simple_test)
                      for _, a in pairs) + 1          # +1 for EOS
        self.meta = Seq2SeqTaskMeta(
            name="scan_length",
            task_family="reasoning",
            vocab_size=len(self.vocab),
            max_src_len=max_src,
            max_tgt_len=max_tgt,
            description=(
                "SCAN (Lake & Baroni 2018), authors' length split. Train targets "
                "<= 22 actions; every test target is longer."),
            target_ids=tuple(sorted(self.vocab.target_ids)),
        )

    # ------------------------------------------------------------------
    def build_splits(self, include_simple: bool = True) -> dict[str, Seq2SeqSplit]:
        rng = random.Random(self.data_seed)
        idx = list(range(len(self._train)))
        rng.shuffle(idx)
        n_val = int(self.val_fraction * len(idx))
        val_idx, train_idx = set(idx[:n_val]), idx[n_val:]

        splits: dict[str, Seq2SeqSplit] = {
            "train": build_split(
                "train", [self._train[i] for i in train_idx], self.vocab,
                self.meta.max_src_len, self.meta.max_tgt_len,
                meta={"source": "tasks_train_length.txt", "data_seed": self.data_seed}),
            # Validation comes out of training data. No test split is ever
            # consulted for model or hyper-parameter selection.
            "val_id": build_split(
                "val_id", [self._train[i] for i in sorted(val_idx)], self.vocab,
                self.meta.max_src_len, self.meta.max_tgt_len,
                meta={"source": "held out from tasks_train_length.txt"}),
            "test_ood_length": build_split(
                "test_ood_length", self._test, self.vocab,
                self.meta.max_src_len, self.meta.max_tgt_len, is_ood=True,
                meta={"source": "tasks_test_length.txt"}),
        }
        if include_simple:
            # The authors' simple split, used verbatim, for the baseline
            # reproduction check only. Never a study metric.
            splits["simple_train"] = build_split(
                "simple_train", self._simple, self.vocab,
                self.meta.max_src_len, self.meta.max_tgt_len,
                meta={"source": "tasks_train_simple.txt",
                      "purpose": "pipeline validation only, never a study metric"})
            splits["simple_test"] = build_split(
                "simple_test", self._simple_test, self.vocab,
                self.meta.max_src_len, self.meta.max_tgt_len,
                meta={"source": "tasks_test_simple.txt",
                      "purpose": "pipeline validation only, never a study metric"})
        for sp in splits.values():
            sp.meta["content_sha256"] = sp.content_hash()
        return splits

    # ------------------------------------------------------------------
    def integrity_report(self, splits: dict[str, Seq2SeqSplit]) -> dict[str, Any]:
        """Duplicate and overlap checks, reported with every study run."""
        def keys(pairs):
            return {(" ".join(c), " ".join(a)) for c, a in pairs}

        train_cmds = {" ".join(c) for c, _ in self._train}
        test_cmds = {" ".join(c) for c, _ in self._test}
        train_acts = {" ".join(a) for _, a in self._train}
        test_acts = {" ".join(a) for _, a in self._test}

        train_rows = {tuple(r) for r in splits["train"].src.tolist()}
        val_rows = {tuple(r) for r in splits["val_id"].src.tolist()}

        return {
            "n_train_pairs": len(self._train),
            "n_test_pairs": len(self._test),
            "duplicate_train_pairs": len(self._train) - len(keys(self._train)),
            "duplicate_test_pairs": len(self._test) - len(keys(self._test)),
            "command_overlap_train_test": len(train_cmds & test_cmds),
            "action_sequence_overlap_train_test": len(train_acts & test_acts),
            "max_train_target_len": max(len(a) for _, a in self._train),
            "min_test_target_len": min(len(a) for _, a in self._test),
            "max_test_target_len": max(len(a) for _, a in self._test),
            "length_split_disjoint": (min(len(a) for _, a in self._test)
                                      > max(len(a) for _, a in self._train)),
            # The val split is carved from train, so its *commands* may recur;
            # what must not happen is a val row identical to a train row.
            "val_rows_also_in_train": len(train_rows & val_rows),
            "vocab": self.vocab.to_dict(),
            "max_src_len": self.meta.max_src_len,
            "max_tgt_len": self.meta.max_tgt_len,
            "split_hashes": {k: v.meta["content_sha256"] for k, v in splits.items()},
            "dataset_sha256": self.adapter.dataset_hash(),
        }
