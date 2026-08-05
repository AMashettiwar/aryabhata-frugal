"""Canonical hashing for artefacts and records.

One hashing convention is used everywhere so that a hash computed by the runner,
by the analysis, by the freeze check and by a third party auditing the archive
are the same number. The convention is:

* **JSON objects** are serialised with sorted keys, no whitespace padding, and
  ``ensure_ascii=False``, then hashed as UTF-8. Floats are serialised by
  ``repr`` semantics, so a record that round-trips through JSON hashes
  identically to the record that produced it.
* **Files** are hashed in 64 KiB chunks.
* **Tensors** are hashed over their raw little-endian bytes together with dtype
  and shape, so two arrays that print the same but differ in dtype do not
  collide.
* **Directories** are hashed as a sorted list of ``(relative path, file hash)``
  pairs, so the hash covers structure as well as contents.

A record's own hash field is always excluded from its hash — otherwise the hash
would have to contain itself.
"""
from __future__ import annotations

__all__ = [
    "HASH_ALGORITHM",
    "canonical_json",
    "hash_directory",
    "hash_file",
    "hash_json",
    "hash_tensor",
    "hash_text",
]

import hashlib
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

HASH_ALGORITHM = "sha256"

#: Fields never included when hashing a run record: they are derived from the
#: record itself and would make the hash self-referential.
_SELF_REFERENTIAL = ("record_sha256", "_hash_excluded")


def canonical_json(obj: Any, exclude: Sequence[str] = ()) -> str:
    """Serialise ``obj`` deterministically."""
    if isinstance(obj, dict):
        drop = set(exclude) | set(_SELF_REFERENTIAL)
        obj = {k: v for k, v in obj.items() if k not in drop}
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def hash_json(obj: Any, exclude: Sequence[str] = ()) -> str:
    return hash_text(canonical_json(obj, exclude))


def hash_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_directory(root: Path | str, patterns: Iterable[str] = ("**/*",),
                   skip_suffixes: Sequence[str] = (".pyc",)) -> str:
    """Hash a directory tree: structure plus contents."""
    root = Path(root)
    entries: dict[str, str] = {}
    for pattern in patterns:
        for path in sorted(root.glob(pattern)):
            if not path.is_file() or path.suffix in skip_suffixes:
                continue
            if "__pycache__" in path.parts:
                continue
            entries[str(path.relative_to(root))] = hash_file(path)
    return hash_json(entries)


def hash_tensor(tensor: Any) -> str:
    """Hash a torch tensor or numpy array over dtype, shape and raw bytes."""
    if hasattr(tensor, "detach"):
        tensor = tensor.detach().cpu().numpy()
    h = hashlib.sha256()
    h.update(str(tensor.dtype).encode())
    h.update(str(tensor.shape).encode())
    h.update(tensor.tobytes())
    return h.hexdigest()
