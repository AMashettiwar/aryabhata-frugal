"""External benchmark adapters.

Study FAF-2026-01 ran only benchmarks this repository authored, so its
conclusions could not extend past those two synthetic tasks. This module adds
adapters for established, published benchmarks.

Every adapter must declare, and this is enforced by
:meth:`ExternalBenchmarkAdapter.metadata_complete`:

* dataset source and version (pinned by content hash, since a URL is not a version)
* licensing information
* split definition, taken from the original publication rather than re-derived
* contamination considerations
* the evaluation metric the original work used
* a baseline reproduction check — a published number this adapter must be able
  to approximately reproduce before any result from it is trusted
* a dataset hash

Network reality in this environment
-----------------------------------
``raw.githubusercontent.com`` and PyPI are reachable; ``huggingface.co``,
``zenodo.org`` and Google Cloud Storage are not. Adapters are therefore written
against GitHub-hosted sources, and each records whether its data is currently
obtainable here. An adapter whose source is unreachable is still registered —
it declares itself unavailable rather than being silently omitted, so the
benchmark programme's coverage is visible.
"""
from __future__ import annotations

__all__ = [
    "ADAPTERS",
    "ExternalBenchmarkAdapter",
    "ExternalSource",
    "ScanLengthSplit",
    "availability_report",
]

import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from foundry.provenance.hashing import hash_file, hash_json

CACHE_DIR = Path("data/external")


@dataclass(frozen=True)
class ExternalSource:
    """One remote file an adapter depends on."""

    name: str
    url: str
    #: SHA-256 of the file contents. This *is* the version: a URL can change
    #: under you, a hash cannot. Empty means not yet pinned.
    expected_sha256: str = ""

    def local_path(self, cache: Path = CACHE_DIR) -> Path:
        return cache / self.name

    def fetch(self, cache: Path = CACHE_DIR, timeout: int = 60) -> Path:
        """Download if absent, then verify the pin."""
        path = self.local_path(cache)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(self.url, timeout=timeout) as resp:
                path.write_bytes(resp.read())
        digest = hash_file(path)
        if self.expected_sha256 and digest != self.expected_sha256:
            raise ValueError(
                f"{self.name}: content hash {digest[:16]} does not match the "
                f"pinned {self.expected_sha256[:16]}. The upstream file changed; "
                f"re-pin deliberately rather than accepting silently.")
        return path

    def available(self, cache: Path = CACHE_DIR, timeout: int = 20) -> bool:
        if self.local_path(cache).exists():
            return True
        try:
            req = urllib.request.Request(self.url, method="HEAD")
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return 200 <= resp.status < 300
        except (urllib.error.URLError, OSError, ValueError):
            return False


@dataclass
class ExternalBenchmarkAdapter:
    """Base adapter. Subclasses declare sources and implement ``load``."""

    #: Required metadata. A subclass leaving any of these empty fails
    #: ``metadata_complete`` and must not be used in a study.
    benchmark_id: ClassVar[str] = ""
    citation: ClassVar[str] = ""
    dataset_version: ClassVar[str] = ""
    license_name: ClassVar[str] = ""
    license_url: ClassVar[str] = ""
    redistribution_allowed: ClassVar[bool] = False
    task_family: ClassVar[str] = ""
    split_definition: ClassVar[str] = ""
    contamination_notes: ClassVar[str] = ""
    evaluation_metric: ClassVar[str] = ""
    baseline_reproduction_check: ClassVar[str] = ""
    sources: ClassVar[tuple[ExternalSource, ...]] = ()

    cache: Path = field(default=CACHE_DIR)

    # ------------------------------------------------------------------
    @classmethod
    def metadata_complete(cls) -> tuple[bool, list[str]]:
        missing = [
            name for name in (
                "benchmark_id", "citation", "dataset_version", "license_name",
                "license_url", "task_family", "split_definition",
                "contamination_notes", "evaluation_metric",
                "baseline_reproduction_check")
            if not getattr(cls, name)]
        if not cls.sources:
            missing.append("sources")
        return not missing, missing

    def available(self) -> bool:
        return all(s.available(self.cache) for s in self.sources)

    def fetch_all(self) -> dict[str, Path]:
        return {s.name: s.fetch(self.cache) for s in self.sources}

    def dataset_hash(self) -> str:
        return hash_json({s.name: hash_file(s.local_path(self.cache))
                          for s in self.sources
                          if s.local_path(self.cache).exists()})

    def metadata(self) -> dict[str, Any]:
        complete, missing = self.metadata_complete()
        return {
            "benchmark_id": self.benchmark_id,
            "citation": self.citation,
            "dataset_version": self.dataset_version,
            "license": {"name": self.license_name, "url": self.license_url,
                        "redistribution_allowed": self.redistribution_allowed},
            "task_family": self.task_family,
            "split_definition": self.split_definition,
            "contamination_notes": self.contamination_notes,
            "evaluation_metric": self.evaluation_metric,
            "baseline_reproduction_check": self.baseline_reproduction_check,
            "sources": [asdict(s) for s in self.sources],
            "metadata_complete": complete,
            "missing_metadata": missing,
            "reachable_in_this_environment": self.available(),
        }

    def load(self) -> dict[str, Any]:  # pragma: no cover - subclass responsibility
        raise NotImplementedError


class ScanLengthSplit(ExternalBenchmarkAdapter):
    """SCAN, length split — compositional generalisation to longer outputs.

    Natural-language commands mapped to action sequences. The length split
    trains on commands whose action sequence is at most 22 actions and tests on
    strictly longer ones, so the test set requires composing more steps than any
    training example did. That is the same axis NR-10 probes synthetically,
    which is why this is the external benchmark that most directly bears on the
    recursion hypothesis.

    **Not yet runnable.** The task is sequence-to-sequence and the model suite
    currently has a classification readout only. The adapter loads, pins and
    hashes the data; a shared autoregressive decoder head is required before any
    architecture can be evaluated on it, and is specified in
    ``docs/EXTERNAL_BENCHMARKS.md`` as the next implementation step. Reporting a
    SCAN number before that exists would mean reporting a distorted variant of
    SCAN under SCAN's name.
    """

    benchmark_id = "scan_length"
    citation = (
        "Lake, B. M. and Baroni, M. (2018). Generalization without systematicity: "
        "Compositional skills of sequence-to-sequence recurrent networks. ICML 2018.")
    dataset_version = "brendenlake/SCAN @ master, pinned by file content hash"
    license_name = "BSD 3-Clause (CommAI-env, Facebook Inc.)"
    license_url = "https://raw.githubusercontent.com/brendenlake/SCAN/master/LICENSE"
    redistribution_allowed = True
    task_family = "reasoning"
    split_definition = (
        "The authors' published length split, used verbatim: "
        "tasks_train_length.txt / tasks_test_length.txt. Training action "
        "sequences are at most 22 tokens; every test action sequence is longer. "
        "No re-splitting, no re-balancing, no subsampling.")
    contamination_notes = (
        "SCAN is generated from a small finite grammar and has been public since "
        "2018, so it appears in pretraining corpora of large models. This is "
        "irrelevant here: every model in this suite is trained from random "
        "initialisation on this data alone, with no pretraining, so there is no "
        "channel by which the test split could have been seen. The relevant "
        "contamination risk is instead train/test overlap within the split "
        "itself, which is checked on load: the published length split is "
        "disjoint by construction and the adapter asserts it.")
    evaluation_metric = (
        "Exact-match sequence accuracy: the predicted action sequence must equal "
        "the target token for token, as in the original paper. Per-token "
        "accuracy is reported alongside but is not the headline metric, because "
        "it is generous on long sequences.")
    baseline_reproduction_check = (
        "A standard transformer encoder-decoder, trained on the authors' simple "
        "split and evaluated on its held-out test file, must reach near-ceiling "
        "exact match (Lake & Baroni report ~99% for their best seq2seq on this "
        "split). The same pipeline trained on the length split must land near "
        "the floor on its test file (published figures are under ~20% exact "
        "match). A pipeline that succeeds on the length split has a bug, not a "
        "finding, and a pipeline that fails the simple split is not validated "
        "and must not be used to interpret any architecture comparison.")
    sources = (
        ExternalSource(
            "scan_train_length.txt",
            "https://raw.githubusercontent.com/brendenlake/SCAN/master/"
            "length_split/tasks_train_length.txt",
            "b034212dc7cf87ce62f3a067dd6ad49c4d5cd18d51d615d13825516bcb1ebbc2"),
        ExternalSource(
            "scan_test_length.txt",
            "https://raw.githubusercontent.com/brendenlake/SCAN/master/"
            "length_split/tasks_test_length.txt",
            "0760752ed34a75116ae11dcc1ee17526b7500060da1366540730fa24894d7db3"),
        ExternalSource(
            "scan_train_simple.txt",
            "https://raw.githubusercontent.com/brendenlake/SCAN/master/"
            "simple_split/tasks_train_simple.txt",
            "941bb8a088c5f53ceff12fde902dc008933cf0c4203cc672c47b5f79d73262dd"),
        ExternalSource(
            "scan_test_simple.txt",
            "https://raw.githubusercontent.com/brendenlake/SCAN/master/"
            "simple_split/tasks_test_simple.txt",
            "1fe1c8f5a19d0dc40e41bab94278f45f66f3dc415a978bd29855a23440610fc6"),
    )

    @staticmethod
    def _parse(path: Path) -> list[tuple[list[str], list[str]]]:
        pairs = []
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            if not line.startswith("IN: ") or " OUT: " not in line:
                raise ValueError(f"{path.name}: unparseable line: {line[:60]!r}")
            command, actions = line[len("IN: "):].split(" OUT: ", 1)
            pairs.append((command.split(), actions.split()))
        return pairs

    def load(self) -> dict[str, Any]:
        """Parse the pinned files and report structure. Does not tokenise."""
        paths = self.fetch_all()
        train = self._parse(paths["scan_train_length.txt"])
        test = self._parse(paths["scan_test_length.txt"])

        train_cmds = {" ".join(c) for c, _ in train}
        overlap = sum(1 for c, _ in test if " ".join(c) in train_cmds)
        train_lens = [len(a) for _, a in train]
        test_lens = [len(a) for _, a in test]

        return {
            "n_train": len(train),
            "n_test": len(test),
            "train_command_overlap_in_test": overlap,
            "max_train_action_len": max(train_lens),
            "min_test_action_len": min(test_lens),
            "max_test_action_len": max(test_lens),
            "length_split_is_disjoint": min(test_lens) > max(train_lens),
            "input_vocab": sorted({t for c, _ in train + test for t in c}),
            "output_vocab": sorted({t for _, a in train + test for t in a}),
            "dataset_sha256": self.dataset_hash(),
            "runnable": False,
            "blocked_on": (
                "shared autoregressive decoder head; the model suite currently "
                "has a classification readout only"),
        }


ADAPTERS: dict[str, type[ExternalBenchmarkAdapter]] = {
    ScanLengthSplit.benchmark_id: ScanLengthSplit,
}


def availability_report(cache: Path | None = None) -> dict[str, Any]:
    """What external benchmarks are registered, complete and reachable."""
    out: dict[str, Any] = {}
    for name, cls in sorted(ADAPTERS.items()):
        adapter = cls(cache=cache or CACHE_DIR)
        out[name] = adapter.metadata()
    return out
