# Blind-Boundary Threat Model

The bias blind exists to stop the prestige, exoticism and confirmation effects
of knowing that a proposed operator came from a revered source. This document
enumerates how the blind can fail, what stops each failure, and which of them
FAF-2026-01 actually suffered.

## 1. Assets and roles

| Role | Sees | Never sees |
|---|---|---|
| Textual team | sources, editions, interpretations, provenance | — |
| Architecture team | codenamed schema: id, mathematical definition, invariant, falsifiable prediction, expected inductive bias, task families, prior art, null conditions | tradition, text, source-language terminology, author identity, religious interpretation, prestige framing |
| Reviewer | sources and the extraction; not the experiment results | — |
| Analyst | results and specs; provenance only after unsealing | — |

The asset being protected is the **architecture team's ignorance** of where a
schema came from, up to the moment hypotheses and primary experiments are
preregistered.

## 2. Threats

### T1 — Vocabulary leak through the schema text
*A mathematical definition mentions the tradition, the work, or a term in the
source language.*

**Control.** `find_leak_tokens` scans every blind-crossing field against a
deliberately broad provenance vocabulary (tradition names, work titles, source
terminology, and words like `sacred`, `ritual`, `scripture`). A hit fails
validation, so the record cannot be saved, let alone crossed.
**Residual risk.** A determined author can paraphrase around a denylist
("the classical grammatical tradition of the subcontinent"). The denylist raises
the cost; it does not make evasion impossible. **Mitigation:** reviewer reads
the blind view as written, not the record.
**Status:** controlled. Tested (`test_shipped_library_is_free_of_leaks`).

### T2 — Structural leak through field presence
*A redacted field reveals that something was redacted.*

**Control.** `anonymised()` **omits** provenance fields rather than blanking
them. A `provenance: null` key would itself signal the layer's existence.
**Status:** controlled. Tested
(`test_anonymised_view_omits_provenance_fields_entirely`).

### T3 — Ordering leak
*Registry insertion order correlates with the order the corpus was worked
through, so schema position hints at source.*

**Control.** `blind_view` sorts by content-derived codename, not by
`principle_id`.
**Status:** controlled.

### T4 — Codename leak
*A codename encodes its origin (e.g. sequential ids matching FP numbers).*

**Control.** Codenames are `"SCHEMA-" + sha256(record)[:6]`, content-derived and
order-independent. Editing a record changes its codename, which also breaks the
seal loudly.
**Status:** controlled.

### T5 — Unreviewed material crossing (**occurred**)
*A record reaches the architecture team without qualified review.*

**Control now.** Crossing is gated on `review_status == approved`, which
requires a complete `ScholarlyReview` from a named, qualified, non-author,
non-AI reviewer. With zero approvals, `blind_view(only_approved=True)` returns
zero records, and the quality gate asserts exposure equals approvals.
**FAF-2026-01:** failed. Self-approved records crossed. Fatal deviation D3.
**Status:** controlled going forward; the historical failure is preserved.

### T6 — Premature unsealing
*Provenance revealed before hypotheses are preregistered.*

**Control.** `reveal()` refuses until a seal exists whose recorded
preregistration hash still matches the file on disk.
**Status:** controlled.

### T7 — Retroactive preregistration edit
*The preregistration is quietly amended after results are seen.*

**Control.** The seal stores the preregistration's SHA-256; `check_seal()`
reports a mismatch and returns a report rather than raising, so the failure is
published rather than crashing an analysis.
**FAF-2026-01:** the seal is currently `valid: false` — because the registry was
edited to strip false approvals. The mechanism fired on a real edit.
**Status:** controlled and demonstrated.

### T8 — Side-channel through the same operator
*One person holds both roles, so the blind is a formality.*

**Control.** This is the **weakest point of the current implementation, and it
is not controlled.** In this environment a single agent authored the textual
records, the schemas, the architectures and the analysis. The blind was
procedural, not organisational. No software can fix this; it requires two
parties.
**Status:** **UNCONTROLLED.** Recorded as a standing limitation. FAF-2026-02
sidesteps rather than solves it by running Track B only, where there is no
provenance to be blind to.

### T9 — Access not recorded
*Nobody can later establish who saw which layer when.*

**Control.** An access log over the information layers (see §3). Specified,
**not yet implemented**.
**Status:** open.

### T10 — Leak through the architecture itself
*A spec is named or shaped so as to reveal its origin (`rhsn_yantra_layer`).*

**Control.** Spec names in the study are source-neutral (`rhsn`,
`universal_transformer`, `rhsn_no_episode`). No spec name in the catalogue
references a tradition.
**Residual risk.** Not machine-checked. **Mitigation:** extend
`find_leak_tokens` over `ArchSpec.name` and `description` at validation time.
**Status:** partially controlled; check specified, not implemented.

### T11 — Prestige framing in the schema
*"Derived from a tradition with a two-thousand-year record of formal rigour."*

**Control.** Such text would trip the vocabulary scan on `tradition`, and the
schema has no free-text field for motivation — only definition, invariant,
prediction, bias, prior art and null conditions.
**Status:** controlled by construction.

### T12 — Prior art omitted so the operator looks novel
*The schema fails to mention that it is a Universal Transformer.*

**Control.** `related_modern_methods` is mandatory and non-empty: a principle
with no declared prior art is presumed to be undeclared prior art. Reinforced by
`docs/PRIOR_ART_MATRIX.md`.
**Status:** controlled.

## 3. Access log (specified, not implemented)

```
blind_access_log(
  timestamp, actor_id, actor_role,
  layer: observation | interpretation | abstraction | implementation,
  object_id,            # principle_id or codename
  action: read | write | reveal,
  study_id, justification
)
```
Append-only. `reveal()` writes an entry. Analysis embeds a summary in the
reproducibility package. **Blocking requirement for any study that claims a
genuine blind**, since without it "the architecture team never saw provenance"
is an assertion rather than a record.

## 4. Rule

> No architecture may enter a confirmatory study if its formal principle crossed
> the blind boundary before review approval.

Enforceable once the access log exists: the check is that no `reveal` or
observation-layer `read` by an architecture-role actor precedes the approval
timestamp of any principle its spec cites. Until then the rule is enforced by
the stronger blunt instrument of **zero approvals, therefore zero crossings**.

## 5. Summary

| Threat | Status |
|---|---|
| T1 vocabulary leak | controlled, tested |
| T2 field-presence leak | controlled, tested |
| T3 ordering leak | controlled |
| T4 codename leak | controlled |
| T5 unreviewed crossing | controlled now; **occurred** in FAF-2026-01 |
| T6 premature unsealing | controlled |
| T7 retroactive edit | controlled, demonstrated firing |
| T8 single operator holds both roles | **uncontrolled** |
| T9 access not recorded | open — specified, not built |
| T10 leak via spec naming | partial |
| T11 prestige framing | controlled by construction |
| T12 omitted prior art | controlled |

Two of twelve are not controlled. Both are stated rather than papered over, and
both are why FAF-2026-02 is specified as a Track B study that makes no textual
claim at all.
