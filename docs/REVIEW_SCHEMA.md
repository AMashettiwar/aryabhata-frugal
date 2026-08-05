# Corrected Principle-Review Schema (Track A)

Implemented in `foundry/principles/review.py` and
`foundry/principles/schema.py`. This replaces the FAF-2026-01 arrangement in
which a record's own author could set `review_status = approved`.

## 1. What went wrong

All ten principle records shipped marked `approved`, `under_review` or
`challenged`. No qualified independent scholar had read any of them. The author
was an Anthropic model, which is not a Sanskritist. The "Reviewer A/B/C"
objections attached to FP-005 and FP-006 were written by that same author.

Because `blind_view(only_approved=True)` gated on that field, eight
self-approved schemas crossed the bias-blind boundary into the architecture
stage. The architecture under test was designed against unreviewed material.
That is recorded as fatal deviation **D3** in
`archive/FAF-2026-01/PROTOCOL_DEVIATIONS.md`.

## 2. Required fields of a textual record

Beyond the fourteen schema fields in `docs/PRINCIPLE_SCHEMA.md`, a Track A
record claiming textual inspiration must carry:

| Field | Status | Note |
|---|---|---|
| Original script | **not yet met** | no record carries Devanāgarī; 2 of 10 carry IAST |
| Standard transliteration | partial | FP-001, FP-002 only |
| Exact work / section / verse / sūtra identifier | met | e.g. `Aṣṭādhyāyī 1.4.2` |
| Critical edition | met | e.g. Böhtlingk 1887 |
| Editor | met | |
| Publication information | met | |
| Translation source | partial | paraphrased and attributed; no translation reproduced |
| Licensing status | met | source and translation licences separate |
| Historical and textual context | met | `provenance.notes` |
| Primary scholarly interpretation | met | attributed, never anonymous |
| Competing interpretation | met | mandatory when the primary is contested |
| Evidence supporting the extraction | **not yet met** | no field; added in §4 as required work |
| Extraction-confidence rating | met | `high` / `medium` / `low` / `speculative` |
| Reviewer identity | **empty for all 10** | |
| Reviewer qualifications | **empty for all 10** | |
| Review date | **empty for all 10** | |
| Review procedure | **empty for all 10** | |
| Conflicts of interest | **empty for all 10** | |
| Reviewer decision | **empty for all 10** | |
| Author response | **empty for all 10** | |

Every record is therefore `draft`, and `blind_view(only_approved=True)` returns
**zero** records.

## 3. The review object

```python
ScholarlyReview(
    reviewer_name, reviewer_affiliation,
    qualifications: list[ReviewerQualification],
    qualification_evidence, review_date,       # ISO-8601
    procedure,                                 # must cite FAF-REVIEW-PROCEDURE-v1
    decision: ReviewDecision,
    rationale, author_response, conflicts_of_interest,
    sources_inspected: list[str],
    material_disagreement: str = "",
)
```

`validate()` refuses:

- any empty required field;
- an empty `qualifications` list — a reviewer whose competence is unstated is
  not a qualified reviewer;
- a `review_date` that is not ISO-8601;
- a `procedure` that does not cite the documented procedure by identifier;
- an empty `sources_inspected` — a review that did not open the source reviewed
  the summary, not the extraction;
- `reviewer_name == authored_by` — an author cannot be their own independent
  reviewer;
- **any reviewer name matching an automated system** (`claude`, `gpt`, `llm`,
  `anthropic`, `openai`, `automated`, …). An AI may assist organisation,
  summarisation and cross-referencing. It cannot grant the approval that gates
  the blind, and the schema gives it no way to claim otherwise.

`ReviewerQualification` enumerates human qualifications only — Sanskritist,
historian of mathematics, historian of religion, philologist, linguist of the
grammatical tradition, indologist, or other-with-documented-evidence. There is
no AI member of that enumeration, deliberately.

`ReviewDecision` includes `APPROVE_ABSTRACTION_ONLY`: approve the mathematics,
reject the textual attribution. This is the expected outcome for records like
FP-006, where the operator may be worth testing but the historical claim is not
defensible. `approves()` returns `False` for it, so it does not open the blind.

## 4. Conditions for crossing the blind

A record may cross only when **all** hold:

1. The exact source is inspectable — edition, section, and where the licence
   permits, the text itself.
2. The interpretation is supported by cited scholarship, not asserted.
3. The mathematical abstraction is explicitly separated from the historical
   claim, and stands without it. This is machine-checked: blind-crossing fields
   are scanned for provenance vocabulary and a hit fails validation.
4. At least one qualified independent reviewer approves the extraction, with a
   complete `ScholarlyReview`.
5. Material disagreement is preserved, not resolved away.

**Required work not yet done** to satisfy these for the existing library:
add Devanāgarī alongside IAST; add an `extraction_evidence` field stating what
in the passage licenses the structural reading; obtain review from at least one
qualified scholar per record. None of this can be done by an AI, and none of it
has been done.

## 5. Enforcement

`FormalPrinciple.validate()` raises if `review_status == approved` without both
`reviewer_identity` and `review_process`, or if the reviewer equals the author.

The quality gate checks that the number of records exposed to the architecture
team equals the number approved. With zero approvals, zero exposure — a record
cannot leak through a stale cache or a default.

Tests: `tests/test_foundry_tracks.py::TestScholarlyReview` (18 cases, including
five distinct AI reviewer names, all rejected) and
`tests/test_foundry_principles.py::TestRegistry`.

## 6. Consequence for FAF-2026-02

No Track A record can back an architecture in FAF-2026-02 unless a qualified
scholar reviews it first, and no such reviewer is available in this environment.
**FAF-2026-02 is therefore specified as a Track B study**: it tests the
operators on their mathematics alone and makes no textual claim whatsoever. If
review is obtained later, Track A attribution can be added to an already-run
Track B result — which is the correct order, since the experiment never depended
on the attribution.
