"""Wire model classes into the spec compiler.

Importing :mod:`foundry.models` registers every kind. A spec's ``dims`` and
``hparams`` are passed through as constructor keywords, and task-derived values
(vocabulary, width, class count) come from the :class:`~foundry.benchmarks.base.TaskMeta`
so that one spec runs unchanged across the benchmark suite.
"""
from __future__ import annotations

__all__ = ["build_from_spec"]

from typing import Any, Dict, Optional

import torch.nn as nn

from foundry.archspec.compiler import register_arch
from foundry.archspec.spec import ArchSpec
from foundry.models.baselines import (
    MemoryTransformer,
    SelectiveSSM,
    TokenMixer,
    Transformer,
)
from foundry.models.rhsn import RHSN

_CLASSES = {
    "transformer": Transformer,
    "rhsn": RHSN,
    "ssm": SelectiveSSM,
    "memory_transformer": MemoryTransformer,
    "token_mixer": TokenMixer,
}


def _kwargs(spec: ArchSpec, task: Any) -> Dict[str, Any]:
    kw: Dict[str, Any] = dict(spec.dims)
    kw.update(spec.hparams)
    kw.pop("vocab", None)
    kw.pop("max_len", None)
    kw.pop("n_classes", None)
    return kw


def build_from_spec(spec: ArchSpec, task: Any) -> nn.Module:
    if task is None:
        raise ValueError(
            f"{spec.name}: a TaskMeta is required to build a model; specs are "
            f"task-agnostic by design")
    cls = _CLASSES[spec.kind]
    return cls(vocab=task.vocab_size, max_len=task.max_seq_len,
               n_classes=task.n_classes, pad_id=task.pad_id, **_kwargs(spec, task))


for _kind in _CLASSES:
    register_arch(_kind)(
        lambda spec, task, _k=_kind: build_from_spec(spec, task))
