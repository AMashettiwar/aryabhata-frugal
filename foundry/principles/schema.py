"""Formal principle schema.

A *formal principle* is the unit of transfer between the Textual Formalization
Team and the Architecture Team. It carries four strictly separated epistemic
layers:

    OBSERVATION      what a source passage literally says (provenance-bearing)
    INTERPRETATION   what qualified scholars take the passage to mean
    ABSTRACTION      a source-independent mathematical statement
    IMPLEMENTATION   a computational operator realising the abstraction

Only ABSTRACTION and IMPLEMENTATION cross the bias-blind boundary into the
Architecture Team (see :mod:`foundry.principles.registry`). The schema is
deliberately hostile to vague submissions: a principle that cannot be reduced
to a machine-checkable falsifiable prediction is rejected by ``validate()``.

Nothing in this module asserts that a historical text anticipated, described or
predicted machine learning. A principle record asserts only that a modern
reader, working from a stated edition and a stated scholarly reading, chose to
formalise a structural pattern in a particular way.
"""
from __future__ import annotations

__all__ = [
    "Confidence",
    "ReviewStatus",
    "TaskFamily",
    "Direction",
    "LicenseStatus",
    "Provenance",
    "Interpretation",
    "FalsifiablePrediction",
    "FormalPrinciple",
    "PrincipleValidationError",
    "PROVENANCE_LEAK_TOKENS",
    "find_leak_tokens",
]

import hashlib
import json
import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional


class PrincipleValidationError(ValueError):
    """Raised when a principle record fails schema or falsifiability checks."""


class Confidence(str, Enum):
    """Confidence that the structural reading is defensible *as a reading*.

    This grades the textual scholarship, not the machine-learning hypothesis.
    A ``LOW`` principle may still yield a strong architecture, and a ``HIGH``
    principle may yield nothing; the two axes are independent by construction.
    """

    HIGH = "high"          # near-consensus structural reading in the literature
    MEDIUM = "medium"      # defensible, actively debated
    LOW = "low"            # one scholar's structural reading, contested
    SPECULATIVE = "speculative"  # a modern projection; retained only for contrast


class ReviewStatus(str, Enum):
    DRAFT = "draft"
    UNDER_REVIEW = "under_review"
    APPROVED = "approved"
    CHALLENGED = "challenged"
    REJECTED = "rejected"


class LicenseStatus(str, Enum):
    PUBLIC_DOMAIN = "public_domain"
    CC_BY = "cc_by"
    CC_BY_SA = "cc_by_sa"
    COPYRIGHTED_NOT_REDISTRIBUTABLE = "copyrighted_not_redistributable"
    UNKNOWN = "unknown"


class TaskFamily(str, Enum):
    REASONING = "reasoning"
    MEMORY = "memory"
    PLANNING = "planning"
    CONTINUAL_LEARNING = "continual_learning"


class Direction(str, Enum):
    """Direction of the predicted effect on the named metric."""

    INCREASE = "increase"
    DECREASE = "decrease"
    NO_CHANGE = "no_change"


@dataclass(frozen=True)
class Provenance:
    """Where a structural observation came from. Never crosses the blind."""

    work_title: str
    passage_ref: str
    tradition: str
    source_language: str
    edition: str
    editor_or_translator: str
    approximate_date: str
    license_status: LicenseStatus
    translation_license_status: LicenseStatus = LicenseStatus.UNKNOWN
    quoted_text: Optional[str] = None
    notes: str = ""

    def validate(self, pid: str) -> None:
        for f in ("work_title", "passage_ref", "tradition", "source_language",
                  "edition", "editor_or_translator", "approximate_date"):
            if not str(getattr(self, f)).strip():
                raise PrincipleValidationError(f"{pid}: provenance.{f} is required")
        if self.quoted_text and self.license_status not in (
            LicenseStatus.PUBLIC_DOMAIN, LicenseStatus.CC_BY, LicenseStatus.CC_BY_SA
        ):
            raise PrincipleValidationError(
                f"{pid}: quoted_text present but source license is "
                f"{self.license_status.value}; only openly licensed source text "
                f"may be stored inline"
            )


@dataclass(frozen=True)
class Interpretation:
    """A scholarly reading of the passage, attributed to whoever holds it."""

    summary: str
    held_by: str
    is_contested: bool = False
    dissent: str = ""

    def validate(self, pid: str, label: str) -> None:
        if not self.summary.strip():
            raise PrincipleValidationError(f"{pid}: {label}.summary is required")
        if not self.held_by.strip():
            raise PrincipleValidationError(
                f"{pid}: {label}.held_by is required — interpretations are "
                f"attributed, never anonymous"
            )


@dataclass(frozen=True)
class FalsifiablePrediction:
    """A machine-checkable prediction.

    Prose predictions are not accepted. The prediction must name a metric, a
    direction, a comparison target and a minimum effect, so that the analysis
    package can mechanically decide whether the principle survived.
    """

    metric: str
    direction: Direction
    versus: str
    minimum_effect: float
    condition: str
    units: str = "absolute"

    def validate(self, pid: str) -> None:
        if not self.metric.strip():
            raise PrincipleValidationError(f"{pid}: prediction.metric is required")
        if not self.versus.strip():
            raise PrincipleValidationError(
                f"{pid}: prediction.versus is required — a prediction with no "
                f"comparison target cannot be falsified"
            )
        if not self.condition.strip():
            raise PrincipleValidationError(f"{pid}: prediction.condition is required")
        if self.direction is Direction.NO_CHANGE:
            if self.minimum_effect != 0.0:
                raise PrincipleValidationError(
                    f"{pid}: no_change predictions must set minimum_effect=0"
                )
        elif not self.minimum_effect > 0:
            raise PrincipleValidationError(
                f"{pid}: prediction.minimum_effect must be > 0 (got "
                f"{self.minimum_effect!r}); an effect of zero is unfalsifiable"
            )

    def describe(self) -> str:
        if self.direction is Direction.NO_CHANGE:
            return f"{self.metric} unchanged vs {self.versus} when {self.condition}"
        arrow = "+" if self.direction is Direction.INCREASE else "-"
        return (f"{self.metric} {self.direction.value}s by >= {arrow}"
                f"{self.minimum_effect}{'' if self.units == 'absolute' else ' ' + self.units} "
                f"vs {self.versus} when {self.condition}")


# Vocabulary that would let the Architecture Team infer which tradition, school
# or passage generated a schema. Anonymised views are scanned for these; a hit
# is a blind leak and fails validation. The list is deliberately broad — false
# positives cost one rewrite, false negatives cost the study's credibility.
PROVENANCE_LEAK_TOKENS: tuple[str, ...] = (
    "veda", "vedic", "vedanga", "vedanta", "tantra", "tantric", "sanskrit",
    "panini", "astadhyayi", "ashtadhyayi", "sutra", "sutras", "shiva", "siva",
    "pingala", "chandas", "aryabhat", "sankhya", "samkhya", "yantra", "mandala",
    "mantra", "yuga", "kalpa", "brahman", "upanishad", "hindu", "india",
    "indian", "krama", "jata", "ghana", "patha", "pratisakhya", "mimamsa",
    "nyaya", "tattva", "bindu", "avarana", "anuvrtti", "adhikara", "paribhasa",
    "utsarga", "apavada", "tripadi", "srividya", "yogini", "shastra", "sastra",
    "sacred", "scripture", "ritual", "liturg", "religio", "deity", "divine",
)

_WORD_RE = re.compile(r"[a-z]+")


def find_leak_tokens(text: str) -> List[str]:
    """Return provenance-leaking tokens found in ``text``."""
    words = set(_WORD_RE.findall(text.lower()))
    hits = []
    for tok in PROVENANCE_LEAK_TOKENS:
        # substring match against whole words catches inflected forms
        # ("vedic" from "veda", "sutras" from "sutra") without matching
        # innocuous words that merely contain the token as a fragment.
        if any(w == tok or w.startswith(tok) for w in words):
            hits.append(tok)
    return sorted(set(hits))


@dataclass
class FormalPrinciple:
    """A single entry in the principle registry.

    Field order follows the required schema. ``principle_id`` is stable and is
    the only identifier that appears in experiment configurations, so that every
    architectural claim can be traced back to its formal hypothesis.
    """

    # --- identity -------------------------------------------------------
    principle_id: str
    neutral_name: str

    # --- OBSERVATION layer (provenance-bearing; never crosses the blind) --
    provenance: Provenance

    # --- INTERPRETATION layer (never crosses the blind) ------------------
    scholarly_interpretation: Interpretation
    alternative_interpretations: List[Interpretation]
    confidence: Confidence

    # --- ABSTRACTION layer (crosses the blind; must be source-independent) -
    mathematical_definition: str
    invariance_or_constraint: str

    # --- IMPLEMENTATION layer (crosses the blind) ------------------------
    computational_operator: str
    expected_inductive_bias: str
    falsifiable_prediction: FalsifiablePrediction
    applicable_task_families: List[TaskFamily]
    related_modern_methods: List[str]
    no_advantage_conditions: List[str]

    # --- review ----------------------------------------------------------
    review_status: ReviewStatus = ReviewStatus.DRAFT
    reviewer_challenges: List[str] = field(default_factory=list)
    #: Named identity of the qualified independent reviewer who approved this
    #: record, and the documented process under which they did so. Both are
    #: required for APPROVED status — see validate(). Empty means unreviewed,
    #: and unreviewed records must not claim approval.
    reviewer_identity: str = ""
    review_process: str = ""
    #: Who wrote the record. Distinct from who reviewed it; an author cannot
    #: serve as their own independent reviewer.
    authored_by: str = ""
    schema_version: str = "1.1.0"

    # ------------------------------------------------------------------
    # validation
    # ------------------------------------------------------------------
    def validate(self) -> None:
        """Raise :class:`PrincipleValidationError` if the record is unusable.

        Enforces, in order: identity format, provenance completeness, attributed
        interpretations, an explicit alternative reading whenever the primary
        reading is contested, a non-trivial mathematical definition, a
        machine-checkable prediction, declared prior art, declared null
        conditions, and source-independence of every field that crosses the
        bias-blind boundary.
        """
        pid = self.principle_id
        if not re.fullmatch(r"FP-\d{3}", pid):
            raise PrincipleValidationError(
                f"principle_id must match FP-NNN, got {pid!r}")
        if not self.neutral_name.strip():
            raise PrincipleValidationError(f"{pid}: neutral_name is required")

        self.provenance.validate(pid)
        self.scholarly_interpretation.validate(pid, "scholarly_interpretation")
        for i, alt in enumerate(self.alternative_interpretations):
            alt.validate(pid, f"alternative_interpretations[{i}]")
        if self.scholarly_interpretation.is_contested and not self.alternative_interpretations:
            raise PrincipleValidationError(
                f"{pid}: primary interpretation is marked contested but no "
                f"alternative interpretation is recorded; scholarly "
                f"disagreement must be stored, not resolved silently")

        if len(self.mathematical_definition.strip()) < 40:
            raise PrincipleValidationError(
                f"{pid}: mathematical_definition is too short to be a "
                f"definition ({len(self.mathematical_definition.strip())} chars)")
        if not self.invariance_or_constraint.strip():
            raise PrincipleValidationError(
                f"{pid}: invariance_or_constraint is required — state what is "
                f"held fixed or forbidden, not merely what is computed")
        if not self.computational_operator.strip():
            raise PrincipleValidationError(f"{pid}: computational_operator is required")
        if not self.expected_inductive_bias.strip():
            raise PrincipleValidationError(f"{pid}: expected_inductive_bias is required")

        self.falsifiable_prediction.validate(pid)

        if not self.applicable_task_families:
            raise PrincipleValidationError(
                f"{pid}: at least one applicable task family is required")
        if not self.related_modern_methods:
            raise PrincipleValidationError(
                f"{pid}: related_modern_methods is required — a principle with "
                f"no declared prior art is presumed to be undeclared prior art")
        if not self.no_advantage_conditions:
            raise PrincipleValidationError(
                f"{pid}: no_advantage_conditions is required — state when the "
                f"principle should provide no benefit")

        # Approval is a claim about a *person and a process*, not a flag an
        # author can set on their own work. Without both, the record cannot
        # claim approved status.
        if self.review_status is ReviewStatus.APPROVED:
            if not self.reviewer_identity.strip() or not self.review_process.strip():
                raise PrincipleValidationError(
                    f"{pid}: review_status=approved requires both "
                    f"reviewer_identity and review_process; an unreviewed record "
                    f"must not claim approval")
            if (self.authored_by.strip()
                    and self.authored_by.strip() == self.reviewer_identity.strip()):
                raise PrincipleValidationError(
                    f"{pid}: reviewer_identity is the same as authored_by; an "
                    f"author cannot be their own independent reviewer")

        leaks = self.check_source_independence()
        if leaks:
            raise PrincipleValidationError(
                f"{pid}: blind-crossing fields leak provenance via {leaks}; "
                f"rewrite the abstraction so it stands without the source")

    def check_source_independence(self) -> List[str]:
        """Return provenance tokens leaking into blind-crossing fields."""
        blob = " ".join([
            self.neutral_name,
            self.mathematical_definition,
            self.invariance_or_constraint,
            self.computational_operator,
            self.expected_inductive_bias,
            self.falsifiable_prediction.describe(),
            " ".join(self.related_modern_methods),
            " ".join(self.no_advantage_conditions),
        ])
        return find_leak_tokens(blob)

    # ------------------------------------------------------------------
    # serialisation
    # ------------------------------------------------------------------
    def to_dict(self) -> Dict[str, Any]:
        d = asdict(self)
        d["provenance"]["license_status"] = self.provenance.license_status.value
        d["provenance"]["translation_license_status"] = (
            self.provenance.translation_license_status.value)
        d["confidence"] = self.confidence.value
        d["review_status"] = self.review_status.value
        d["falsifiable_prediction"]["direction"] = (
            self.falsifiable_prediction.direction.value)
        d["applicable_task_families"] = [t.value for t in self.applicable_task_families]
        return d

    @classmethod
    def from_dict(cls, d: Dict[str, Any]) -> "FormalPrinciple":
        p = dict(d["provenance"])
        p["license_status"] = LicenseStatus(p["license_status"])
        p["translation_license_status"] = LicenseStatus(
            p.get("translation_license_status", "unknown"))
        pred = dict(d["falsifiable_prediction"])
        pred["direction"] = Direction(pred["direction"])
        return cls(
            principle_id=d["principle_id"],
            neutral_name=d["neutral_name"],
            provenance=Provenance(**p),
            scholarly_interpretation=Interpretation(**d["scholarly_interpretation"]),
            alternative_interpretations=[
                Interpretation(**a) for a in d.get("alternative_interpretations", [])],
            confidence=Confidence(d["confidence"]),
            mathematical_definition=d["mathematical_definition"],
            invariance_or_constraint=d["invariance_or_constraint"],
            computational_operator=d["computational_operator"],
            expected_inductive_bias=d["expected_inductive_bias"],
            falsifiable_prediction=FalsifiablePrediction(**pred),
            applicable_task_families=[
                TaskFamily(t) for t in d["applicable_task_families"]],
            related_modern_methods=list(d["related_modern_methods"]),
            no_advantage_conditions=list(d["no_advantage_conditions"]),
            review_status=ReviewStatus(d.get("review_status", "draft")),
            reviewer_challenges=list(d.get("reviewer_challenges", [])),
            reviewer_identity=d.get("reviewer_identity", ""),
            review_process=d.get("review_process", ""),
            authored_by=d.get("authored_by", ""),
            schema_version=d.get("schema_version", "1.1.0"),
        )

    # ------------------------------------------------------------------
    # bias-blind view
    # ------------------------------------------------------------------
    def anonymised(self, codename: str) -> Dict[str, Any]:
        """Return the source-independent view handed to the Architecture Team.

        Everything in the OBSERVATION and INTERPRETATION layers is dropped —
        not redacted in place, but absent from the returned structure, so that
        no field name hints at what was removed.
        """
        return {
            "schema_id": codename,
            "neutral_name": self.neutral_name,
            "mathematical_definition": self.mathematical_definition,
            "invariance_or_constraint": self.invariance_or_constraint,
            "computational_operator": self.computational_operator,
            "expected_inductive_bias": self.expected_inductive_bias,
            "falsifiable_prediction": {
                "metric": self.falsifiable_prediction.metric,
                "direction": self.falsifiable_prediction.direction.value,
                "versus": self.falsifiable_prediction.versus,
                "minimum_effect": self.falsifiable_prediction.minimum_effect,
                "units": self.falsifiable_prediction.units,
                "condition": self.falsifiable_prediction.condition,
            },
            "applicable_task_families": [t.value for t in self.applicable_task_families],
            "related_modern_methods": list(self.related_modern_methods),
            "no_advantage_conditions": list(self.no_advantage_conditions),
            "schema_version": self.schema_version,
        }

    def content_hash(self) -> str:
        """Stable hash over the full record, used for immutable seals."""
        blob = json.dumps(self.to_dict(), sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()
