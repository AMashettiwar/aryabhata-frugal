"""Independent scholarly review records.

A principle may claim textual inspiration only after a qualified independent
reviewer has approved the extraction. This module defines what "approved" has
to mean, so that the word cannot be applied by the record's own author — which
is exactly what happened in FAF-2026-01.

Every field the review protocol requires is mandatory and validated:
reviewer identity, their qualifications, the review date, the procedure they
followed, their declared conflicts of interest, their decision, and the
author's response. A review missing any of these is not a review.

Nothing here can manufacture a review. :func:`unreviewed` exists so a record can
state plainly that no qualified scholar has looked at it, which is the honest
status of every record currently in the library.
"""
from __future__ import annotations

__all__ = [
    "REVIEW_PROCEDURE_V1",
    "ReviewDecision",
    "ReviewerQualification",
    "ScholarlyReview",
    "unreviewed",
]

import re
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any

#: The documented procedure a reviewer must follow. Cited by identifier in each
#: review so that "reviewed" means something specific and checkable.
REVIEW_PROCEDURE_V1 = "FAF-REVIEW-PROCEDURE-v1"


class ReviewDecision(str, Enum):
    APPROVE = "approve"
    #: Approve the mathematical abstraction but reject the textual attribution.
    APPROVE_ABSTRACTION_ONLY = "approve_abstraction_only"
    REVISE = "revise"
    REJECT = "reject"


class ReviewerQualification(str, Enum):
    """Why this person is competent to judge this extraction.

    An AI system is deliberately absent from this enumeration. It may organise,
    summarise, cross-reference and draft; it cannot be the qualified independent
    reviewer, and the schema gives it no way to claim otherwise.
    """

    SANSKRITIST = "sanskritist"
    HISTORIAN_OF_MATHEMATICS = "historian_of_mathematics"
    HISTORIAN_OF_RELIGION = "historian_of_religion"
    PHILOLOGIST = "philologist"
    LINGUIST_GRAMMATICAL_TRADITION = "linguist_grammatical_tradition"
    INDOLOGIST = "indologist"
    OTHER_DOCUMENTED = "other_documented"


@dataclass(frozen=True)
class ScholarlyReview:
    """One independent review of one principle extraction."""

    reviewer_name: str
    reviewer_affiliation: str
    qualifications: list[ReviewerQualification]
    qualification_evidence: str
    review_date: str                 # ISO-8601
    procedure: str
    decision: ReviewDecision
    rationale: str
    author_response: str
    conflicts_of_interest: str
    #: What the reviewer actually inspected. A review that did not look at the
    #: source is a review of the summary, not of the extraction.
    sources_inspected: list[str] = field(default_factory=list)
    #: Preserved even when the reviewer approves — material disagreement is
    #: stored, never resolved away.
    material_disagreement: str = ""

    def validate(self, principle_id: str, author: str = "") -> None:
        pid = principle_id
        for name in ("reviewer_name", "reviewer_affiliation",
                     "qualification_evidence", "review_date", "procedure",
                     "rationale", "author_response", "conflicts_of_interest"):
            if not str(getattr(self, name)).strip():
                raise ValueError(f"{pid}: review.{name} is required")
        if not self.qualifications:
            raise ValueError(
                f"{pid}: review.qualifications is required — a reviewer whose "
                f"competence is not stated is not a qualified reviewer")
        if not re.match(r"^\d{4}-\d{2}-\d{2}", self.review_date):
            raise ValueError(
                f"{pid}: review.review_date must be ISO-8601, got "
                f"{self.review_date!r}")
        if self.procedure != REVIEW_PROCEDURE_V1:
            raise ValueError(
                f"{pid}: review.procedure must cite a documented procedure "
                f"({REVIEW_PROCEDURE_V1}), got {self.procedure!r}")
        if not self.sources_inspected:
            raise ValueError(
                f"{pid}: review.sources_inspected is required — a review that "
                f"did not inspect the source reviewed the summary, not the "
                f"extraction")
        if author and author.strip() == self.reviewer_name.strip():
            raise ValueError(
                f"{pid}: reviewer_name equals the record's author; an author "
                f"cannot be their own independent reviewer")
        lowered = self.reviewer_name.lower()
        if any(tok in lowered for tok in
               ("claude", "gpt", "llm", "ai model", "language model", "anthropic",
                "openai", "automated")):
            raise ValueError(
                f"{pid}: {self.reviewer_name!r} is an automated system. An AI "
                f"may assist organisation but cannot serve as the qualified "
                f"independent reviewer.")

    def approves(self) -> bool:
        return self.decision is ReviewDecision.APPROVE

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["qualifications"] = [q.value for q in self.qualifications]
        d["decision"] = self.decision.value
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> ScholarlyReview:
        return cls(
            reviewer_name=d["reviewer_name"],
            reviewer_affiliation=d["reviewer_affiliation"],
            qualifications=[ReviewerQualification(q) for q in d["qualifications"]],
            qualification_evidence=d["qualification_evidence"],
            review_date=d["review_date"],
            procedure=d["procedure"],
            decision=ReviewDecision(d["decision"]),
            rationale=d["rationale"],
            author_response=d["author_response"],
            conflicts_of_interest=d["conflicts_of_interest"],
            sources_inspected=list(d.get("sources_inspected", [])),
            material_disagreement=d.get("material_disagreement", ""),
        )


def unreviewed(reason: str = "") -> ScholarlyReview | None:
    """Explicit "no qualified scholar has reviewed this" marker.

    Returns ``None``. It exists as a named function so that the absence of a
    review is written deliberately at the call site rather than defaulting in
    silently, and so the reason is greppable.
    """
    _ = reason
    return None
