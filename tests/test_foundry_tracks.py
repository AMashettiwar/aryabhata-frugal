"""Tests for Track A review records, Track B neutrality, and external adapters."""
from __future__ import annotations

import pytest

from foundry.benchmarks.external import ADAPTERS, ExternalSource, ScanLengthSplit
from foundry.principles.neutral import NEUTRAL_CATALOGUE, catalogue_hash, get
from foundry.principles.review import (
    REVIEW_PROCEDURE_V1,
    ReviewDecision,
    ReviewerQualification,
    ScholarlyReview,
    unreviewed,
)


def _review(**over):
    base = {
        "reviewer_name": "Dr A. Scholar",
        "reviewer_affiliation": "University of Example, Dept. of South Asian Studies",
        "qualifications": [ReviewerQualification.SANSKRITIST],
        "qualification_evidence": "PhD in Sanskrit; publications on the grammarians",
        "review_date": "2026-09-01",
        "procedure": REVIEW_PROCEDURE_V1,
        "decision": ReviewDecision.APPROVE,
        "rationale": "The reading is defensible and the abstraction is separable.",
        "author_response": "Accepted without change.",
        "conflicts_of_interest": "None declared.",
        "sources_inspected": ["Böhtlingk 1887, sūtra 1.4.2"],
    }
    base.update(over)
    return ScholarlyReview(**base)


class TestScholarlyReview:
    def test_a_complete_review_validates(self):
        _review().validate("FP-001", author="Some Author")

    @pytest.mark.parametrize("missing", [
        "reviewer_name", "reviewer_affiliation", "qualification_evidence",
        "review_date", "rationale", "author_response", "conflicts_of_interest",
    ])
    def test_every_required_field_is_required(self, missing):
        with pytest.raises(ValueError, match=missing):
            _review(**{missing: "  "}).validate("FP-001")

    def test_qualifications_cannot_be_empty(self):
        with pytest.raises(ValueError, match="qualified reviewer"):
            _review(qualifications=[]).validate("FP-001")

    def test_procedure_must_be_the_documented_one(self):
        with pytest.raises(ValueError, match="documented procedure"):
            _review(procedure="I had a look").validate("FP-001")

    def test_sources_must_have_been_inspected(self):
        with pytest.raises(ValueError, match="inspect the source"):
            _review(sources_inspected=[]).validate("FP-001")

    def test_an_author_cannot_review_their_own_record(self):
        with pytest.raises(ValueError, match="own independent reviewer"):
            _review().validate("FP-001", author="Dr A. Scholar")

    @pytest.mark.parametrize("name", [
        "Claude (Anthropic)", "GPT-4", "an automated pipeline",
        "Anthropic language model", "LLM reviewer",
    ])
    def test_an_ai_system_cannot_be_the_reviewer(self, name):
        """The central guard: no AI can grant the approval that gates the blind."""
        with pytest.raises(ValueError, match="automated system"):
            _review(reviewer_name=name).validate("FP-001")

    def test_disagreement_survives_approval(self):
        r = _review(material_disagreement="Reviewer B reads 'para' as strength.")
        r.validate("FP-001")
        assert r.approves()
        assert r.to_dict()["material_disagreement"]

    def test_abstraction_only_approval_is_not_full_approval(self):
        r = _review(decision=ReviewDecision.APPROVE_ABSTRACTION_ONLY)
        r.validate("FP-001")
        assert not r.approves()

    def test_unreviewed_is_an_explicit_none(self):
        assert unreviewed("no scholar has seen this") is None

    def test_round_trip(self):
        r = _review()
        assert ScholarlyReview.from_dict(r.to_dict()) == r


class TestNeutralCatalogue:
    def test_catalogue_is_populated_and_hashable(self):
        assert len(NEUTRAL_CATALOGUE) >= 8
        assert len(catalogue_hash()) == 64

    def test_no_entry_requires_textual_review(self):
        """Track B must stand if every Track A extraction is rejected."""
        for op in NEUTRAL_CATALOGUE.values():
            assert op.requires_textual_review is False

    def test_every_entry_declares_prior_art_and_null_conditions(self):
        for op in NEUTRAL_CATALOGUE.values():
            assert op.closest_prior_art, op.operator_id
            assert op.no_advantage_conditions, op.operator_id
            assert op.falsifiable_prediction, op.operator_id

    def test_entries_carry_no_provenance_vocabulary(self):
        """Track B names and definitions must be source-neutral on their face."""
        import json

        from foundry.principles.schema import find_leak_tokens
        blob = json.dumps({k: v.to_dict() for k, v in NEUTRAL_CATALOGUE.items()})
        assert find_leak_tokens(blob) == []

    def test_lookup_rejects_unknown_ids(self):
        with pytest.raises(KeyError, match="unknown neutral operator"):
            get("OP-DOES-NOT-EXIST")

    def test_track_b_does_not_import_track_a(self):
        """Structural independence, not just documented independence."""
        import inspect

        from foundry.principles import neutral
        src = inspect.getsource(neutral)
        for forbidden in ("from foundry.principles.schema",
                          "from foundry.principles.registry",
                          "seed_library"):
            assert forbidden not in src


class TestExternalAdapters:
    def test_scan_metadata_is_complete(self):
        complete, missing = ScanLengthSplit.metadata_complete()
        assert complete, f"missing: {missing}"

    def test_every_registered_adapter_declares_full_metadata(self):
        for name, cls in ADAPTERS.items():
            complete, missing = cls.metadata_complete()
            assert complete, f"{name} missing: {missing}"

    def test_scan_sources_are_pinned_by_content_hash(self):
        for src in ScanLengthSplit.sources:
            assert len(src.expected_sha256) == 64, src.name

    def test_a_changed_upstream_file_is_refused(self, tmp_path):
        """A URL is not a version; the pin is."""
        f = tmp_path / "probe.txt"
        f.write_text("actual contents")
        src = ExternalSource("probe.txt", "file:///unused", "0" * 64)
        with pytest.raises(ValueError, match="does not match the pinned"):
            src.fetch(cache=tmp_path)

    @pytest.mark.skipif(not ScanLengthSplit().available(),
                        reason="SCAN source not reachable in this environment")
    def test_scan_reproduces_the_published_split_properties(self):
        """Verified against Lake & Baroni's description of the length split."""
        info = ScanLengthSplit().load()
        assert info["n_train"] == 16990
        assert info["n_test"] == 3920
        assert info["max_train_action_len"] == 22
        assert info["min_test_action_len"] > info["max_train_action_len"]
        assert info["length_split_is_disjoint"]
        assert info["train_command_overlap_in_test"] == 0

    @pytest.mark.skipif(not ScanLengthSplit().available(),
                        reason="SCAN source not reachable in this environment")
    def test_scan_is_declared_not_yet_runnable(self):
        """It must not be silently usable before the decoder head exists."""
        info = ScanLengthSplit().load()
        assert info["runnable"] is False
        assert "decoder" in info["blocked_on"]
