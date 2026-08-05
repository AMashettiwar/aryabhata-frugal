"""Spec -> PyTorch compiler and builder registry.

Model implementations register themselves under a ``kind``. Experiment
configurations name a spec; the spec names a kind; the compiler resolves it.
Nothing outside this module needs to import a model class, which is what makes
an experiment record replayable from JSON.

The ``framework`` argument is the plugin seam for a second backend. Only
``"torch"`` is implemented; a JAX adapter would register builders under the
same kinds and the rest of the platform would be unchanged.
"""
from __future__ import annotations

__all__ = ["register_arch", "compile_spec", "available_kinds", "BuilderNotFound"]

from typing import Any, Callable, Dict, Optional

from foundry.archspec.spec import ArchSpec

_REGISTRY: Dict[str, Dict[str, Callable[..., Any]]] = {"torch": {}}


class BuilderNotFound(KeyError):
    pass


def register_arch(kind: str, framework: str = "torch"):
    """Decorator registering ``build(spec, task) -> nn.Module`` under ``kind``."""

    def deco(fn: Callable[..., Any]) -> Callable[..., Any]:
        _REGISTRY.setdefault(framework, {})
        if kind in _REGISTRY[framework]:
            raise ValueError(f"architecture kind {kind!r} already registered "
                             f"for framework {framework!r}")
        _REGISTRY[framework][kind] = fn
        return fn

    return deco


def available_kinds(framework: str = "torch") -> list[str]:
    return sorted(_REGISTRY.get(framework, {}))


def compile_spec(spec: ArchSpec, task: Optional[Any] = None,
                 framework: str = "torch") -> Any:
    """Instantiate the model described by ``spec``.

    ``task`` supplies vocabulary size, sequence length and class count so that a
    spec stays task-agnostic and the same architecture can be run across the
    benchmark suite without editing its dims.
    """
    spec.validate()
    builders = _REGISTRY.get(framework)
    if not builders:
        raise BuilderNotFound(f"no builders registered for framework {framework!r}")
    if spec.kind not in builders:
        raise BuilderNotFound(
            f"no builder for kind {spec.kind!r} in framework {framework!r}; "
            f"available: {sorted(builders)}")
    return builders[spec.kind](spec, task)
