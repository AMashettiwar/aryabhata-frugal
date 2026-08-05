"""Tests for the principle schema, registry and bias-blind boundary."""
from __future__ import annotations

import json

import pytest

from foundry.principles.registry import PrincipleRegistry, SealError
from foundry.principles.schema import (
    Confidence,
    Direction,
    FalsifiablePrediction,
    FormalPrinciple,
    Interpretation,
    LicenseStatus,
    PrincipleValidationError,
    Provenance,
    ReviewStatus,
    TaskFamily,
    find_leak_tokens,
)


def _principle(**overrides):
    kwargs = {
        "principle_id": "FP-999",
        "neutral_name": "Test operator",
        "provenance": Provenance(
            work_title="W", passage_ref="1.1", tradition="T",
            source_language="L", edition="E", editor_or_translator="X",
            approximate_date="D", license_status=LicenseStatus.PUBLIC_DOMAIN),
        "scholarly_interpretation": Interpretation(summary="S", held_by="Someone"),
        "alternative_interpretations": [],
        "confidence": Confidence.MEDIUM,
        "mathematical_definition": (
            "A sufficiently long definition of an operator on a state space "
            "that a reader could implement without the source."),
        "invariance_or_constraint": "Something is held fixed.",
        "computational_operator": "An operator.",
        "expected_inductive_bias": "A bias.",
        "falsifiable_prediction": FalsifiablePrediction(
            metric="accuracy", direction=Direction.INCREASE, versus="a baseline",
            minimum_effect=1.0, condition="some condition"),
        "applicable_task_families": [TaskFamily.REASONING],
        "related_modern_methods": ["Prior art"],
        "no_advantage_conditions": ["When it will not help"],
    }
    kwargs.update(overrides)
    return FormalPrinciple(**kwargs)


class TestValidation:
    def test_a_well_formed_principle_validates(self):
        _principle().validate()

    def test_id_format_is_enforced(self):
        with pytest.raises(PrincipleValidationError, match="FP-NNN"):
            _principle(principle_id="bad").validate()

    def test_interpretation_must_be_attributed(self):
        with pytest.raises(PrincipleValidationError, match="held_by"):
            _principle(scholarly_interpretation=Interpretation(
                summary="S", held_by="")).validate()

    def test_contested_reading_requires_a_stored_alternative(self):
        with pytest.raises(PrincipleValidationError, match="disagreement"):
            _principle(scholarly_interpretation=Interpretation(
                summary="S", held_by="Someone", is_contested=True)).validate()

    def test_prediction_needs_a_comparison_target(self):
        with pytest.raises(PrincipleValidationError, match="versus"):
            _principle(falsifiable_prediction=FalsifiablePrediction(
                metric="accuracy", direction=Direction.INCREASE, versus="",
                minimum_effect=1.0, condition="c")).validate()

    def test_zero_effect_is_unfalsifiable_and_rejected(self):
        with pytest.raises(PrincipleValidationError, match="unfalsifiable"):
            _principle(falsifiable_prediction=FalsifiablePrediction(
                metric="accuracy", direction=Direction.INCREASE, versus="b",
                minimum_effect=0.0, condition="c")).validate()

    def test_prior_art_is_mandatory(self):
        with pytest.raises(PrincipleValidationError, match="prior art"):
            _principle(related_modern_methods=[]).validate()

    def test_null_conditions_are_mandatory(self):
        with pytest.raises(PrincipleValidationError, match="no benefit"):
            _principle(no_advantage_conditions=[]).validate()

    def test_copyrighted_source_may_not_be_stored_inline(self):
        prov = Provenance(
            work_title="W", passage_ref="1.1", tradition="T", source_language="L",
            edition="E", editor_or_translator="X", approximate_date="D",
            license_status=LicenseStatus.COPYRIGHTED_NOT_REDISTRIBUTABLE,
            quoted_text="some copyrighted text")
        with pytest.raises(PrincipleValidationError, match="openly licensed"):
            _principle(provenance=prov).validate()


class TestBlindBoundary:
    def test_leak_detection_matches_inflected_forms(self):
        # Reports the denylist token that matched, not the surface form.
        assert find_leak_tokens("derived from the Vedic corpus") == ["vedic"]
        assert "sutra" in find_leak_tokens("as the sutras describe")   # prefix match
        assert "veda" in find_leak_tokens("the Vedanga disciplines")   # prefix match
        assert find_leak_tokens("a hierarchical state space model") == []
        # Ordinary architecture vocabulary must not trip the scanner.
        assert find_leak_tokens(
            "index the sequence, size the state, invariant under permutation") == []

    def test_provenance_in_a_blind_field_fails_validation(self):
        with pytest.raises(PrincipleValidationError, match="leak"):
            _principle(computational_operator=(
                "An operator derived from the Vedic tradition.")).validate()

    def test_anonymised_view_omits_provenance_fields_entirely(self):
        view = _principle().anonymised("SCHEMA-TEST")
        # Absent, not blanked: a present-but-empty field would itself leak the
        # existence of the layer.
        for field in ("provenance", "scholarly_interpretation",
                      "alternative_interpretations", "confidence"):
            assert field not in view
        assert view["schema_id"] == "SCHEMA-TEST"
        assert view["mathematical_definition"]

    def test_shipped_library_is_free_of_leaks(self):
        reg = PrincipleRegistry.load()
        for p in reg:
            assert p.check_source_independence() == [], p.principle_id
        blob = json.dumps(reg.blind_view(only_approved=False))
        assert find_leak_tokens(blob) == []


class TestRegistry:
    def test_library_loads_and_every_record_validates(self):
        reg = PrincipleRegistry.load()
        assert len(reg) >= 10
        for p in reg:
            p.validate()

    def test_blind_view_withholds_unapproved_records(self):
        reg = PrincipleRegistry.load()
        approved = {p.principle_id for p in reg.approved()}
        assert "FP-006" not in approved   # challenged extraction
        assert "FP-005" not in approved   # under review
        assert len(reg.blind_view()) == len(approved) < len(reg)

    def test_no_shipped_record_claims_approval(self):
        """No qualified independent scholar reviewed any of these records."""
        for p in PrincipleRegistry.load():
            assert p.review_status is ReviewStatus.DRAFT, p.principle_id
            assert p.reviewer_identity == "", p.principle_id
            assert p.authored_by, f"{p.principle_id} must name its author"

    def test_speculative_record_keeps_its_recorded_objections(self):
        reg = PrincipleRegistry.load()
        fp006 = reg.get("FP-006")
        assert len(fp006.reviewer_challenges) >= 1
        # The objections were written by the author, not by an independent
        # reviewer, and must say so on their face.
        assert all("SELF-CRITIQUE" in c for c in fp006.reviewer_challenges)

    def test_approval_requires_a_named_reviewer_and_process(self):
        with pytest.raises(PrincipleValidationError, match="must not claim approval"):
            _principle(review_status=ReviewStatus.APPROVED).validate()
        with pytest.raises(PrincipleValidationError, match="must not claim approval"):
            _principle(review_status=ReviewStatus.APPROVED,
                       reviewer_identity="Dr X").validate()
        _principle(review_status=ReviewStatus.APPROVED, reviewer_identity="Dr X",
                   review_process="FAF review protocol v1, 2026-08").validate()

    def test_an_author_cannot_review_their_own_record(self):
        with pytest.raises(PrincipleValidationError, match="own independent reviewer"):
            _principle(review_status=ReviewStatus.APPROVED, authored_by="Dr X",
                       reviewer_identity="Dr X",
                       review_process="FAF review protocol v1").validate()

    def test_unreviewed_records_never_cross_the_blind(self):
        """With nothing approved, the Architecture Team sees nothing."""
        assert PrincipleRegistry.load().blind_view(only_approved=True) == []

    def test_codenames_are_stable_and_content_derived(self):
        a = PrincipleRegistry.load().codename_map()
        b = PrincipleRegistry.load().codename_map()
        assert a == b
        assert all(v.startswith("SCHEMA-") for v in a.values())

    def test_round_trip_through_json_preserves_the_record(self):
        p = _principle()
        assert FormalPrinciple.from_dict(p.to_dict()).content_hash() == p.content_hash()

    def test_reveal_refuses_without_a_seal(self, tmp_path):
        reg = PrincipleRegistry.load(seal_path=tmp_path / "nope.json")
        with pytest.raises(SealError, match="preregistration"):
            reg.reveal("SCHEMA-ANY")

    def test_seal_detects_a_preregistration_edited_after_sealing(self, tmp_path):
        prereg = tmp_path / "prereg.md"
        prereg.write_text("primary metric: X\n")
        reg = PrincipleRegistry.load(seal_path=tmp_path / "seal.json")
        reg.seal(prereg)
        assert reg.check_seal()["valid"]

        prereg.write_text("primary metric: Y\n")   # the failure mode that matters
        report = reg.check_seal()
        assert not report["valid"]
        assert any("changed since sealing" in p for p in report["problems"])
        with pytest.raises(SealError):
            reg.reveal(next(iter(reg.codename_map().values())))

    def test_shipped_seal_reports_the_post_seal_registry_change(self):
        """The registry was edited after sealing, to strip false approval
        claims. The seal must report that rather than silently accept it —
        this is the tamper-detection path firing on a real edit."""
        report = PrincipleRegistry.load().check_seal()
        assert report["sealed"]
        assert not report["valid"]
        assert any("registry changed since sealing" in p
                   for p in report["problems"])
