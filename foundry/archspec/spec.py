"""Architecture specification format.

An :class:`ArchSpec` is a declarative, hashable description of a model. It is
the only thing an experiment configuration refers to — never a Python class —
so that a result can be replayed from a JSON record alone.

Three properties matter for the scientific protocol:

* **Traceability.** Every spec lists the ``principle_ids`` it claims to realise
  and the ``role`` it plays (proposal, baseline, or a specific kind of control).
  An analysis can therefore check mechanically that a claimed principle effect
  is supported by the right controls.
* **Typed shape validation.** Components declare symbolic input and output
  signatures which are checked to compose before anything is built, so a
  malformed sweep fails at configuration time rather than an hour into a job.
* **Budget declaration.** Parameter counts and FLOPs are properties of the spec,
  so matched-budget comparisons are constructed and verified before training.

The spec layer has no dependency on :mod:`foundry.principles`; ``principle_ids``
are opaque strings. A researcher using none of the textual material still gets
the whole matched-budget and control apparatus.
"""
from __future__ import annotations

__all__ = [
    "ArchRole",
    "ShapeSignature",
    "ComponentSpec",
    "ArchSpec",
    "SpecValidationError",
]

import hashlib
import json
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Sequence, Tuple


class SpecValidationError(ValueError):
    """Raised when a specification is malformed or does not compose."""


class ArchRole(str, Enum):
    """What a spec is for. Determines which comparisons it may appear in."""

    PROPOSAL = "proposal"
    #: A conventional strong baseline (transformer, SSM, memory-augmented, ...).
    BASELINE = "baseline"
    #: Same added compute as the proposal, without the proposed principle.
    COMPUTE_MATCHED_CONTROL = "compute_matched_control"
    #: Proposal with its structure randomised but its compute preserved.
    RANDOM_STRUCTURE_CONTROL = "random_structure_control"
    #: Proposal with exactly one principle removed (the ablation matrix).
    ABLATION = "ablation"
    #: A deliberately wrong but equally complex structure.
    LESION_CONTROL = "lesion_control"


@dataclass(frozen=True)
class ShapeSignature:
    """Symbolic tensor signature, e.g. ``("B", "N", "d")``.

    Dimensions are symbols, not sizes: two components compose if their symbol
    tuples match, which catches "this block returns pooled state but the next
    expects per-token state" without instantiating anything.
    """

    dims: Tuple[str, ...]

    def __str__(self) -> str:  # pragma: no cover - display only
        return "[" + ", ".join(self.dims) + "]"

    def matches(self, other: "ShapeSignature") -> bool:
        return self.dims == other.dims


TOKENS = ShapeSignature(("B", "N"))            # integer token ids
SEQUENCE = ShapeSignature(("B", "N", "d"))     # per-token states
POOLED = ShapeSignature(("B", "d"))            # one vector per example
LOGITS = ShapeSignature(("B", "C"))            # class scores


@dataclass(frozen=True)
class ComponentSpec:
    """One typed stage of a model."""

    kind: str
    name: str
    inputs: ShapeSignature
    outputs: ShapeSignature
    config: Dict[str, Any] = field(default_factory=dict)
    #: Principles this component claims to realise. Empty for neutral plumbing.
    principle_ids: Tuple[str, ...] = ()
    #: Set when the component is the *carrier* of a principle, i.e. the thing an
    #: ablation would remove. Used by the attribution runner to check that every
    #: claimed principle has something to ablate.
    is_principle_carrier: bool = False

    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["inputs"] = list(self.inputs.dims)
        d["outputs"] = list(self.outputs.dims)
        d["principle_ids"] = list(self.principle_ids)
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ComponentSpec":
        return cls(
            kind=d["kind"], name=d["name"],
            inputs=ShapeSignature(tuple(d["inputs"])),
            outputs=ShapeSignature(tuple(d["outputs"])),
            config=dict(d.get("config", {})),
            principle_ids=tuple(d.get("principle_ids", ())),
            is_principle_carrier=bool(d.get("is_principle_carrier", False)),
        )


@dataclass
class ArchSpec:
    """A complete, replayable model specification."""

    name: str
    kind: str                       # key into the builder registry
    role: ArchRole
    dims: Dict[str, int]            # d_model, n_heads, n_layers, ... (integers)
    #: Non-integer configuration (floats, strings, bools). Kept separate from
    #: ``dims`` because ``dims`` is what the budget matcher searches over, and a
    #: search knob has to be an ordered integer.
    hparams: Dict[str, Any] = field(default_factory=dict)
    components: List[ComponentSpec] = field(default_factory=list)
    principle_ids: List[str] = field(default_factory=list)
    #: Name of the spec this one is a control or ablation *of*.
    controls_for: Optional[str] = None
    #: For ablations: which principle this variant removes.
    removes_principle: Optional[str] = None
    description: str = ""
    spec_version: str = "1.0.0"

    # ------------------------------------------------------------------
    def validate(self, known_principles: Optional[Sequence[str]] = None) -> None:
        if not self.name.strip():
            raise SpecValidationError("spec.name is required")
        if not self.kind.strip():
            raise SpecValidationError(f"{self.name}: spec.kind is required")
        for req in ("d_model",):
            if req not in self.dims:
                raise SpecValidationError(f"{self.name}: dims.{req} is required")
        for k, v in self.dims.items():
            if not isinstance(v, int) or v <= 0:
                raise SpecValidationError(
                    f"{self.name}: dims.{k} must be a positive int, got {v!r}")

        self.validate_composition()

        if known_principles is not None:
            unknown = [p for p in self.principle_ids if p not in known_principles]
            if unknown:
                raise SpecValidationError(
                    f"{self.name}: references unregistered principles {unknown}")

        if self.role in (ArchRole.ABLATION, ArchRole.COMPUTE_MATCHED_CONTROL,
                         ArchRole.RANDOM_STRUCTURE_CONTROL, ArchRole.LESION_CONTROL):
            if not self.controls_for:
                raise SpecValidationError(
                    f"{self.name}: role {self.role.value} requires controls_for, "
                    f"naming the proposal it is a control for")
        if self.role is ArchRole.ABLATION and not self.removes_principle:
            raise SpecValidationError(
                f"{self.name}: an ablation must name the principle it removes")
        if self.role is ArchRole.PROPOSAL and not self.principle_ids:
            raise SpecValidationError(
                f"{self.name}: a proposal must cite at least one principle, or it "
                f"is a baseline")

        # Every claimed principle needs a carrier component, otherwise there is
        # nothing for the attribution runner to remove and the claim is untestable.
        if self.role is ArchRole.PROPOSAL and self.components:
            carried = {p for c in self.components if c.is_principle_carrier
                       for p in c.principle_ids}
            orphans = sorted(set(self.principle_ids) - carried)
            if orphans:
                raise SpecValidationError(
                    f"{self.name}: principles {orphans} are claimed but no component "
                    f"is marked as their carrier; an unablatable claim is not a claim")

    def validate_composition(self) -> None:
        """Check that consecutive component signatures compose."""
        for a, b in zip(self.components, self.components[1:]):
            if not a.outputs.matches(b.inputs):
                raise SpecValidationError(
                    f"{self.name}: component {a.name} outputs {a.outputs} but "
                    f"{b.name} expects {b.inputs}")

    # ------------------------------------------------------------------
    def carriers_of(self, principle_id: str) -> List[ComponentSpec]:
        return [c for c in self.components
                if principle_id in c.principle_ids and c.is_principle_carrier]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "role": self.role.value,
            "dims": dict(self.dims),
            "hparams": dict(self.hparams),
            "components": [c.to_dict() for c in self.components],
            "principle_ids": list(self.principle_ids),
            "controls_for": self.controls_for,
            "removes_principle": self.removes_principle,
            "description": self.description,
            "spec_version": self.spec_version,
        }

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "ArchSpec":
        return cls(
            name=d["name"], kind=d["kind"], role=ArchRole(d["role"]),
            dims=dict(d["dims"]),
            hparams=dict(d.get("hparams", {})),
            components=[ComponentSpec.from_dict(c) for c in d.get("components", [])],
            principle_ids=list(d.get("principle_ids", [])),
            controls_for=d.get("controls_for"),
            removes_principle=d.get("removes_principle"),
            description=d.get("description", ""),
            spec_version=d.get("spec_version", "1.0.0"),
        )

    def content_hash(self) -> str:
        return hashlib.sha256(
            json.dumps(self.to_dict(), sort_keys=True).encode()).hexdigest()[:16]

    def with_dims(self, **overrides: int) -> "ArchSpec":
        """Return a copy with modified dims — used by the baseline matcher."""
        d = ArchSpec.from_dict(self.to_dict())
        d.dims.update(overrides)
        return d
