"""Seed the principle library.

Run ``python -m foundry.principles.seed_library`` to regenerate
``foundry/principles/library/FP-*.json``.

Editorial rules followed by every record below:

* The provenance block names a specific edition and its licence. Only openly
  licensed source text is stored inline, and no copyrighted translation is
  reproduced — interpretations are paraphrased and attributed.
* Every interpretation is attributed to a named position in the literature, and
  where the literature disagrees the dissent is stored rather than resolved.
* The mathematical definition is written so that a reader who has never heard of
  the source can implement it. This is enforced mechanically: the blind-crossing
  fields are scanned for provenance vocabulary by
  :func:`foundry.principles.schema.find_leak_tokens`.
* ``no_advantage_conditions`` is written *before* any experiment is run. It is
  the record's own account of how it expects to fail.

None of these records claims that a historical text anticipated machine
learning. Each claims only that a modern reader, working from a stated edition
and a stated scholarly reading, chose to formalise a structural pattern in a
particular way. The mathematics stands or falls on its own.
"""
from __future__ import annotations

from typing import Any

from foundry.principles.registry import PrincipleRegistry
from foundry.principles.schema import (
    Confidence,
    Direction,
    FalsifiablePrediction,
    FormalPrinciple,
    Interpretation,
    LicenseStatus,
    Provenance,
    ReviewStatus,
    TaskFamily,
)

# Editions used throughout. All are long out of copyright; the modern secondary
# literature cited in `held_by` is referenced, never reproduced.
AUTHOR = (
    "Claude (Anthropic model) acting as the automated Textual Formalization "
    "Team for study FAF-2026-01. NOT a Sanskritist, NOT a qualified textual "
    "scholar."
)

#: Shared edition fields, splatted into ``Provenance(**_BOHTLINGK)``. Annotated
#: as a mapping to Any because the values mix ``str`` and ``LicenseStatus``.
_BOHTLINGK: dict[str, Any] = {
    "edition": "O. Böhtlingk, Pâṇini's Grammatik, Leipzig 1887",
    "editor_or_translator": "Otto Böhtlingk (ed.)",
    "license_status": LicenseStatus.PUBLIC_DOMAIN,
    "translation_license_status": LicenseStatus.PUBLIC_DOMAIN,
}


def build() -> PrincipleRegistry:
    P = []

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-001",
        neutral_name="Priority-ordered override in a conflicting rule set",
        provenance=Provenance(
            work_title="Aṣṭādhyāyī",
            passage_ref="1.4.2 (vipratiṣedhe paraṁ kāryam)",
            tradition="Vyākaraṇa (grammatical science)",
            source_language="Sanskrit",
            approximate_date="c. 5th–4th century BCE (conventional dating; contested)",
            quoted_text="vipratiṣedhe paraṁ kāryam",
            notes=(
                "The sūtra is four words long. Everything below is a reading of "
                "it, and the commentarial tradition itself supplies most of the "
                "operative content via the paribhāṣā literature."
            ),
            **_BOHTLINGK,
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "In a conflict between two rules of otherwise equal applicability, "
                "the rule occurring later in the text's fixed order takes effect. "
                "The commentarial tradition supplements this with a specificity "
                "override: a special rule blocks the general rule it is an "
                "exception to, independently of textual position."
            ),
            held_by=(
                "Mainstream commentarial reading (Kātyāyana's vārttikas, "
                "Patañjali's Mahābhāṣya); followed in modern accounts by "
                "G. Cardona, Pāṇini: His Work and Its Traditions (1997), and "
                "P. Kiparsky, Pāṇini as a Variationist (1979)."
            ),
            is_contested=True,
            dissent=(
                "Whether 'para' denotes textual posteriority or relative strength "
                "is debated; the two readings coincide on many derivations and "
                "diverge on others."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "'para' denotes the more desired or stronger operation rather "
                    "than the textually subsequent one, making conflict resolution "
                    "a strength ordering that need not follow the text's sequence."
                ),
                held_by="Minority reading discussed in Cardona (1997), §on rule conflict.",
                is_contested=True,
            ),
            Interpretation(
                summary=(
                    "Conflict resolution is primarily specificity-driven: the "
                    "narrower rule wins, and textual order is a tie-breaker of "
                    "last resort rather than the governing criterion."
                ),
                held_by=(
                    "Reading emphasised in the paribhāṣā literature, e.g. Nāgeśa "
                    "Bhaṭṭa, Paribhāṣenduśekhara (18th c.)."
                ),
            ),
        ],
        confidence=Confidence.HIGH,
        mathematical_definition=(
            "Let R = {r_1..r_K} be a finite set of partial functions on a state "
            "space S, each with an applicability predicate a_k: S -> {0,1}. Let "
            "<= be a total order on R (priority) and let ⊑ be a partial order "
            "encoding specificity, where r_i ⊑ r_j means r_i's applicability set "
            "is contained in r_j's. The update is u(s) = r_{k*}(s) with "
            "k* = argmax over {k : a_k(s)=1} under the lexicographic order "
            "(specificity first, priority second). Exactly one rule fires per "
            "state; no averaging over applicable rules is permitted."
        ),
        invariance_or_constraint=(
            "Winner-take-all: the update is invariant to the scores of all "
            "applicable rules other than the selected one. Adding a lower-priority "
            "applicable rule cannot change the output — a property a softmax "
            "mixture over rules does not have."
        ),
        computational_operator=(
            "Priority-masked hard routing: score experts, mask by an applicability "
            "gate, select the unique highest-ranked survivor with a straight-through "
            "estimator for gradients."
        ),
        expected_inductive_bias=(
            "Favours hypotheses in which exceptions preempt defaults cleanly, so "
            "that a rare special case does not have to overcome the accumulated "
            "evidence of a frequent general case."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="accuracy_on_exception_items",
            direction=Direction.INCREASE,
            versus="softmax-mixture routing of equal parameter count and FLOPs",
            minimum_effect=5.0,
            units="percentage points",
            condition=(
                "training distribution contains a general pattern and a rare "
                "conflicting exception at a frequency ratio of at least 10:1"
            ),
        ),
        applicable_task_families=[TaskFamily.REASONING, TaskFamily.CONTINUAL_LEARNING],
        related_modern_methods=[
            "Mixture-of-experts with top-1 hard routing (Switch Transformer)",
            "Default logic and answer-set programming",
            "Elsewhere Condition / blocking in generative phonology",
            "Decision lists (Rivest 1987)",
        ],
        no_advantage_conditions=[
            "No genuine exceptions exist in the data, so no conflict ever arises",
            "Exceptions are frequent enough that a soft mixture models them well",
            "Hard selection destroys gradient signal at the scale being trained",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-002",
        neutral_name="Stratified computation with delayed visibility between strata",
        provenance=Provenance(
            work_title="Aṣṭādhyāyī",
            passage_ref="8.2.1 (pūrvatrāsiddham), governing the final three quarters",
            tradition="Vyākaraṇa (grammatical science)",
            source_language="Sanskrit",
            approximate_date="c. 5th–4th century BCE (conventional dating; contested)",
            quoted_text="pūrvatrāsiddham",
            notes=(
                "The scope of this sūtra — which rules are invisible to which — is "
                "itself a subject of commentarial dispute."
            ),
            **_BOHTLINGK,
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "Operations performed by rules in the final section are treated as "
                "not having taken effect from the standpoint of rules stated "
                "earlier. The earlier block therefore computes against the input as "
                "if the later block's edits did not exist."
            ),
            held_by=(
                "Standard description in G. Cardona, Pāṇini: A Survey of Research "
                "(1976) and in the commentarial tradition."
            ),
            is_contested=True,
            dissent=(
                "Whether what is suspended is the rule's application or only its "
                "result is distinguished in the tradition and read differently by "
                "different commentators."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "Suspension is of the result rather than of the operation, so "
                    "the later block's edit exists but is not visible as a trigger "
                    "condition for earlier rules."
                ),
                held_by=(
                    "Reading tied to the separate treatment of asiddhavat at 6.4.22; "
                    "see discussion in Cardona (1976)."
                ),
                is_contested=True,
            ),
        ],
        confidence=Confidence.HIGH,
        mathematical_definition=(
            "Partition an update sequence into ordered strata B_1..B_M. Stratum "
            "B_m reads the state produced by B_1..B_{m-1} but not by B_{m'} for "
            "m' >= m. Formally, with s_0 the input, s_m = B_m(s_{m-1}) and every "
            "trigger predicate inside B_m is evaluated on s_{m-1}, never on the "
            "partially updated state. Feedback from later to earlier strata is "
            "blocked in both the forward and backward pass."
        ),
        invariance_or_constraint=(
            "Acyclicity of visibility: the dependency graph between strata is a "
            "chain, so no update inside a stratum can trigger a cascade back into "
            "an earlier stratum within the same pass."
        ),
        computational_operator=(
            "Stratified block execution with masked feedback and stop-gradient at "
            "stratum boundaries."
        ),
        expected_inductive_bias=(
            "Prevents late, local corrections from perturbing the features that "
            "earlier general computation conditions on, stabilising which rule "
            "fires when many edits interact."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="accuracy_on_interacting_edit_items",
            direction=Direction.INCREASE,
            versus="an identical model with all strata mutually visible",
            minimum_effect=4.0,
            units="percentage points",
            condition="items require two or more edits whose trigger conditions overlap",
        ),
        applicable_task_families=[TaskFamily.REASONING],
        related_modern_methods=[
            "Stratified negation in Datalog",
            "Level ordering in Lexical Phonology",
            "Stop-gradient boundaries in staged training",
            "Two-phase commit / double buffering of state updates",
        ],
        no_advantage_conditions=[
            "Edits never interact, so visibility is irrelevant",
            "The task requires cascading updates that stratification forbids",
            "A learned model recovers the same ordering without being told it",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-003",
        neutral_name="Contiguity-optimal linear ordering of a symbol alphabet",
        provenance=Provenance(
            work_title="Śivasūtras (the fourteen sound-classification aphorisms prefixed to the Aṣṭādhyāyī)",
            passage_ref="Śivasūtras 1–14",
            tradition="Vyākaraṇa (grammatical science)",
            source_language="Sanskrit",
            approximate_date="c. 5th–4th century BCE (conventional dating; contested)",
            quoted_text=None,
            notes=(
                "Whether the ordering is *optimal* is a modern mathematical claim "
                "about the artefact, not a claim made by the text."
            ),
            **_BOHTLINGK,
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "The alphabet is arranged in a linear sequence with interspersed "
                "markers so that every sound class the grammar needs can be named "
                "by a contiguous span, denoted by its first element plus a "
                "terminating marker. The arrangement is economical in the number of "
                "markers and spans required."
            ),
            held_by=(
                "P. Kiparsky, Economy and the Construction of the Śivasūtras (1991); "
                "formal optimality analysis in W. Petersen, 'A Mathematical Analysis "
                "of Pāṇini's Śivasūtras', J. Logic, Language and Information 13 (2004)."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "The ordering is substantially inherited from earlier phonetic "
                    "tradition and is phonetically rather than combinatorially "
                    "motivated; its economy is partly a by-product."
                ),
                held_by="Position discussed against Kiparsky in subsequent review literature.",
                is_contested=True,
            ),
        ],
        confidence=Confidence.MEDIUM,
        mathematical_definition=(
            "Given a ground set A and a family F of subsets of A, find a linear "
            "order pi: A -> {1..|A|} minimising the total number of maximal "
            "intervals needed to cover the members of F, i.e. minimising "
            "sum over F of the count of maximal runs of pi(F_i). When every F_i is "
            "realisable as a single interval the family has the consecutive-ones "
            "property under pi and each set is addressable by a (start, end) pair."
        ),
        invariance_or_constraint=(
            "Every semantically meaningful subset must be an interval of the "
            "learned order, so set membership is decidable by two comparisons "
            "rather than by lookup against an arbitrary mask."
        ),
        computational_operator=(
            "Learned one-dimensional feature ordering with interval-parameterised "
            "masks: each head or gate is parameterised by a soft (start, end) pair "
            "over the ordered feature axis rather than by a free mask vector."
        ),
        expected_inductive_bias=(
            "Reduces the number of free parameters needed to express a set of "
            "feature groupings from |A| per group to two per group, biasing towards "
            "groupings that are consistent with a single global similarity order."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="sample_efficiency_steps_to_threshold",
            direction=Direction.DECREASE,
            versus="free unconstrained masks of equal parameter count",
            minimum_effect=15.0,
            units="percent",
            condition="the target feature groups admit a consecutive-ones ordering",
        ),
        applicable_task_families=[TaskFamily.REASONING, TaskFamily.CONTINUAL_LEARNING],
        related_modern_methods=[
            "Consecutive-ones property and PQ-trees (Booth & Lueker 1976)",
            "Seriation and spectral ordering",
            "Interval-parameterised attention spans (Adaptive Attention Span)",
            "Structured sparsity with contiguity priors",
        ],
        no_advantage_conditions=[
            "The required feature groups have no consecutive-ones ordering",
            "The number of groups is small enough that free masks are cheap",
            "Group structure changes across tasks faster than the order can adapt",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-004",
        neutral_name="Logarithmic-depth composition by repeated squaring",
        provenance=Provenance(
            work_title="Chandaḥśāstra",
            passage_ref="ch. 8 (enumeration procedures for metrical patterns)",
            tradition="Chandas (prosody), an auxiliary discipline",
            source_language="Sanskrit",
            edition="Chandaḥsūtra with Halāyudha's Mṛtasañjīvanī, ed. Kedāranātha, Bombay 1908",
            editor_or_translator="Kedāranātha (ed.); commentary by Halāyudha (10th c.)",
            approximate_date="c. 3rd–2nd century BCE (dating debated)",
            license_status=LicenseStatus.PUBLIC_DOMAIN,
            translation_license_status=LicenseStatus.PUBLIC_DOMAIN,
            quoted_text=None,
            notes=(
                "The base sūtras are extremely terse. The algorithmic reading rests "
                "heavily on Halāyudha's commentary, written roughly a millennium "
                "later, and this dependence should be stated whenever the reading "
                "is used."
            ),
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "The enumeration procedure computes a power by repeatedly halving "
                "the exponent: squaring when the remaining exponent is even and "
                "multiplying by the base when it is odd, giving a number of steps "
                "logarithmic in the exponent."
            ),
            held_by=(
                "Standard history-of-mathematics reading; noted in D. Knuth, The Art "
                "of Computer Programming vol. 2, §4.6.3, and in histories of "
                "combinatorics in South Asia."
            ),
            is_contested=True,
            dissent=(
                "Historians differ on how much of the procedure is present in the "
                "base text versus supplied by the later commentary."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "The base text records only a tabular enumeration and the "
                    "halving procedure is the commentator's optimisation, so the "
                    "logarithmic reading should be attributed to the 10th century."
                ),
                held_by="Conservative philological position on terse sūtra texts.",
                is_contested=True,
            ),
        ],
        confidence=Confidence.MEDIUM,
        mathematical_definition=(
            "Let F be an operator on a state space and let the target be F^n. "
            "Define the family {F^(2^k)} by F^(2^0) = F and "
            "F^(2^(k+1)) = F^(2^k) ∘ F^(2^k). Then F^n = composition over the set "
            "bits of n of F^(2^k), computable in O(log n) compositions rather than "
            "n. A learned model realises this by maintaining a single shared "
            "operator and a binary ladder of its self-compositions."
        ),
        invariance_or_constraint=(
            "Weight identity across the ladder: every level is the square of the "
            "level below, so the model has one operator's worth of parameters "
            "regardless of the effective depth reached."
        ),
        computational_operator=(
            "Binary-lifting composition layer: shared transition operator applied "
            "through log-depth doubling with a learned per-level gate selecting "
            "whether that power participates."
        ),
        expected_inductive_bias=(
            "Makes effective depth n reachable in log n applied layers, so "
            "generalising to deeper instances requires extrapolating a gate pattern "
            "rather than extrapolating the number of layers."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="accuracy_at_unseen_greater_depth",
            direction=Direction.INCREASE,
            versus="a fixed-depth stack matched on applied FLOPs",
            minimum_effect=8.0,
            units="percentage points",
            condition="test instances require composition depth beyond the training range",
        ),
        applicable_task_families=[TaskFamily.REASONING, TaskFamily.PLANNING],
        related_modern_methods=[
            "Binary lifting / sparse table for ancestor and reachability queries",
            "Exponentiation by squaring",
            "Blelloch scan and associative-scan state-space models",
            "Log-depth pointer chasing in neural GPUs",
        ],
        no_advantage_conditions=[
            "The transition is not associative, so squaring is not well defined",
            "Required depth is small enough to unroll directly",
            "Depth varies per token in a way a global gate ladder cannot express",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-005",
        neutral_name="Redundant overlapping-window encoding of sequence order",
        provenance=Provenance(
            work_title="Prātiśākhya and Śikṣā literature describing recitation permutation schemes",
            passage_ref="Ṛgveda-Prātiśākhya, sections on the stepped and woven recitation patterns",
            tradition="Śikṣā (phonetics), an auxiliary discipline",
            source_language="Sanskrit",
            edition="Ṛgveda-Prātiśākhya, ed. Max Müller, Leipzig 1856",
            editor_or_translator="Max Müller (ed.)",
            approximate_date="text c. 5th century BCE onward; schemes attested later",
            license_status=LicenseStatus.PUBLIC_DOMAIN,
            translation_license_status=LicenseStatus.PUBLIC_DOMAIN,
            quoted_text=None,
            notes=(
                "The error-detection framing is a modern functional interpretation. "
                "The texts describe the patterns; they do not describe them as error "
                "correction."
            ),
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "Recitation schemes emit each adjacent pair of units multiple times "
                "in systematically permuted orders, so that the original linear "
                "sequence is recoverable from the emitted stream and a transposition "
                "shows up as an inconsistency between overlapping emissions."
            ),
            held_by=(
                "Functional reading common in modern descriptions of oral "
                "transmission fidelity; see e.g. discussions in M. Witzel's surveys "
                "of Vedic transmission."
            ),
            is_contested=True,
            dissent=(
                "Many scholars treat the schemes as primarily mnemonic and "
                "performative; fidelity may be an effect rather than a design goal."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "The permutation schemes are pedagogical drills and markers of "
                    "ritual competence; their transmission-fidelity properties are "
                    "incidental."
                ),
                held_by="Standard caution in philological treatments of recitation practice.",
            ),
        ],
        confidence=Confidence.LOW,
        mathematical_definition=(
            "Given x = (x_1..x_n), define an encoding E(x) as a multiset of ordered "
            "tuples drawn from a fixed window template W over index offsets, e.g. "
            "W = {(i,i+1), (i+1,i), (i,i+1,i+2)}. E is order-complete if x is "
            "uniquely reconstructible from E(x), and has redundancy r if every "
            "adjacent pair appears in at least r tuples. A single transposition "
            "changes at least r tuples, so it is detectable by majority vote over "
            "overlapping windows."
        ),
        invariance_or_constraint=(
            "Reconstructibility: the map from sequences to window multisets is "
            "injective, and the minimum number of tuple corruptions needed to move "
            "between the encodings of two sequences is bounded below by their "
            "adjacent-pair distance."
        ),
        computational_operator=(
            "Braided window embedding: augment token representations with encodings "
            "of several overlapping permuted local windows and pool them by "
            "agreement rather than by sum."
        ),
        expected_inductive_bias=(
            "Makes local order information redundant across positions, so a "
            "representation corrupted at one position can still be resolved by "
            "agreement among the windows that cover it."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="recall_accuracy_under_positional_noise",
            direction=Direction.INCREASE,
            versus="single-window local encoding of equal parameter count and FLOPs",
            minimum_effect=6.0,
            units="percentage points",
            condition="positions are perturbed by adjacent transpositions at test time",
        ),
        applicable_task_families=[TaskFamily.MEMORY],
        related_modern_methods=[
            "n-gram and skip-gram redundant featurisation",
            "Repetition and majority-vote error-detecting codes",
            "Multi-scale convolutional context windows",
            "Relative position encodings with overlapping offsets",
        ],
        no_advantage_conditions=[
            "The channel is noiseless, so redundancy only costs capacity",
            "Global attention already recovers order without local redundancy",
            "Redundancy is spent on the wrong window template for the corruption",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
        reviewer_challenges=[
            "SELF-CRITIQUE (author, not an independent reviewer): the error-correction framing risks reading a modern "
            "engineering goal into a practice the sources describe differently. "
            "Retain as LOW confidence and do not use it to motivate a headline "
            "claim until the functional reading is defended from primary sources.",
        ],
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-006",
        neutral_name="Nested concentric partition with a single global apex node",
        provenance=Provenance(
            work_title="Yoginīhṛdaya (with the Nityāṣoḍaśikārṇava)",
            passage_ref="sections describing the ordered enclosures of the ritual diagram",
            tradition="Śrīvidyā (a Tantric tradition)",
            source_language="Sanskrit",
            edition="Nityāṣoḍaśikārṇava with commentaries, Ānandāśrama Sanskrit Series 56, Poona 1908",
            editor_or_translator="Ānandāśrama Sanskrit Series editors",
            approximate_date="c. 10th–12th century CE",
            license_status=LicenseStatus.PUBLIC_DOMAIN,
            translation_license_status=LicenseStatus.UNKNOWN,
            quoted_text=None,
            notes=(
                "This record exists to be argued with. The structural reading is a "
                "modern abstraction from a diagram whose described function is "
                "liturgical, and geometric resemblance is not mathematical "
                "equivalence."
            ),
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "The diagram is organised as a fixed sequence of nested enclosures "
                "around a single central point, traversed in a prescribed order, "
                "with each enclosure associated with a distinct set of elements."
            ),
            held_by=(
                "Descriptive consensus on the diagram's layout; see A. Padoux's "
                "studies of Śrīvidyā ritual texts."
            ),
            is_contested=True,
            dissent=(
                "That the layout encodes a computational hierarchy rather than a "
                "ritual sequence is a modern imposition with no textual warrant."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "The nesting is a prescribed order of ritual attention with "
                    "soteriological meaning; treating it as an information-routing "
                    "topology discards what the sources say it is for."
                ),
                held_by="Position of textual scholars on the review panel.",
            ),
        ],
        confidence=Confidence.SPECULATIVE,
        mathematical_definition=(
            "Let V be a set of n leaf nodes with a hierarchy of partitions "
            "P_1 ≺ P_2 ≺ ... ≺ P_L, P_L = {V}, plus one distinguished apex node a "
            "adjacent to every block representative. Message passing is permitted "
            "between leaves in a common block of P_1, between block "
            "representatives at each level, and between every representative and "
            "a. Total edge count is O(n log n) when block sizes grow geometrically, "
            "versus O(n^2) for all-pairs."
        ),
        invariance_or_constraint=(
            "Permutation equivariance within a block: the operator commutes with "
            "any permutation of leaves inside a block of P_1, so only block "
            "membership and level, never absolute index, can affect routing."
        ),
        computational_operator=(
            "Hierarchical block-sparse attention with a single global summary token "
            "reachable from every level."
        ),
        expected_inductive_bias=(
            "Forces long-range interaction to pass through level summaries, "
            "penalising solutions that depend on arbitrary long-range pairwise "
            "lookups and rewarding solutions that compose local summaries."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="accuracy_at_context_length_beyond_training",
            direction=Direction.INCREASE,
            versus="dense attention matched on FLOPs at the training context length",
            minimum_effect=5.0,
            units="percentage points",
            condition="evaluation context is at least four times the training context",
        ),
        applicable_task_families=[TaskFamily.MEMORY, TaskFamily.REASONING],
        related_modern_methods=[
            "BigBird and Longformer global+local sparse attention",
            "Hierarchical attention networks",
            "Fast multipole and H-matrix hierarchical decompositions",
            "Set Transformer inducing points",
        ],
        no_advantage_conditions=[
            "Context is short enough for dense attention to be affordable",
            "The task needs exact long-range pairwise lookup that summaries destroy",
            "Block boundaries cut across the task's natural units",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
        reviewer_challenges=[
            "SELF-CRITIQUE (author, not an independent reviewer) — textual-studies angle: reject as a principle extraction. The "
            "abstraction is driven by the diagram's appearance, and the operator it "
            "proposes is standard hierarchical sparse attention that was developed "
            "without reference to any of this. Attribution here would be decorative.",
            "SELF-CRITIQUE (author, not an independent reviewer) — architecture angle: The operator may still be worth "
            "testing, but it must be tested as itself, with the related-methods "
            "list as its baseline, and must not be reported as a textual finding.",
        ],
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-007",
        neutral_name="Nested periodic encoding with small-integer period ratios",
        provenance=Provenance(
            work_title="Āryabhaṭīya",
            passage_ref="Kālakriyāpāda (chapter on reckoning of time)",
            tradition="Jyotiṣa (astronomy/calendrics), an auxiliary discipline",
            source_language="Sanskrit",
            edition="The Āryabhaṭīya of Āryabhaṭa, ed. and trans. W. E. Clark, Chicago 1930",
            editor_or_translator="Walter Eugene Clark (ed. and trans.)",
            approximate_date="499 CE",
            license_status=LicenseStatus.PUBLIC_DOMAIN,
            translation_license_status=LicenseStatus.PUBLIC_DOMAIN,
            quoted_text=None,
            notes=(
                "Period lengths and their ratios are textually explicit. Reading "
                "them as a *representation scheme* is the modern move."
            ),
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "Long durations are represented as a nesting of cycles whose lengths "
                "stand in small whole-number ratios, so that a position in the "
                "longest cycle is recoverable from positions within the shorter "
                "nested cycles."
            ),
            held_by=(
                "Descriptive consensus in histories of South Asian astronomy; see "
                "D. Pingree's surveys and Clark's edition."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "The ratios are inherited cosmological schema fitted to "
                    "observational parameters rather than a designed positional "
                    "encoding, so the representational reading is anachronistic."
                ),
                held_by="Standard caution among historians of the exact sciences.",
                is_contested=True,
            ),
        ],
        confidence=Confidence.MEDIUM,
        mathematical_definition=(
            "Encode position t by phases phi_j(t) = 2*pi*t/T_j for periods "
            "T_1..T_J chosen with pairwise ratios T_{j+1}/T_j equal to small "
            "integers, so that the composite representation is exactly periodic "
            "with period lcm(T_j) = T_J and each phase carries a distinct digit of "
            "a mixed-radix expansion of t. This contrasts with a geometric ladder "
            "of irrationally related frequencies, whose composite has no finite "
            "period and whose digits are not separable."
        ),
        invariance_or_constraint=(
            "Exact mixed-radix decodability: the tuple of phases determines t "
            "uniquely within the outermost period, and each phase is invariant to "
            "changes in t that are multiples of its own period."
        ),
        computational_operator=(
            "Mixed-radix periodic position encoding with integer-ratio periods, "
            "substituted for a geometric frequency ladder."
        ),
        expected_inductive_bias=(
            "Represents position as a hierarchy of place values rather than as a "
            "continuum, biasing towards solutions that use coarse position for "
            "coarse decisions and fine position for local decisions."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="accuracy_at_positions_beyond_training_range",
            direction=Direction.INCREASE,
            versus="geometric-frequency rotary encoding at equal parameter count",
            minimum_effect=5.0,
            units="percentage points",
            condition="the task's structure is periodic with a period the radix set divides",
        ),
        applicable_task_families=[TaskFamily.MEMORY, TaskFamily.REASONING],
        related_modern_methods=[
            "Sinusoidal and rotary position embeddings",
            "Mixed-radix and residue number systems",
            "Grid-cell modular position codes",
            "Fourier features with harmonic frequency sets",
        ],
        no_advantage_conditions=[
            "Task structure is aperiodic or its period is coprime to the radix set",
            "Required positional resolution exceeds the innermost period",
            "The model can learn absolute positions directly within the range used",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-008",
        neutral_name="Strict level-ordered conditioning in a generative hierarchy",
        provenance=Provenance(
            work_title="Sāṃkhyakārikā",
            passage_ref="kārikās 22–25 (order of emergence of the principles)",
            tradition="Sāṃkhya (an analytic school)",
            source_language="Sanskrit",
            edition="The Sāṅkhya Kārikā of Īśvara Kṛṣṇa, ed. and trans. H. T. Colebrooke and H. H. Wilson, Oxford 1837",
            editor_or_translator="H. T. Colebrooke and H. H. Wilson (eds. and trans.)",
            approximate_date="c. 350–450 CE",
            license_status=LicenseStatus.PUBLIC_DOMAIN,
            translation_license_status=LicenseStatus.PUBLIC_DOMAIN,
            quoted_text=None,
            notes=(
                "The text presents an ontological enumeration. Nothing here treats "
                "its metaphysical claims as true or as descriptions of computation; "
                "only the dependency ordering is abstracted."
            ),
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "The principles are enumerated in a fixed order in which each level "
                "arises from a named predecessor level, so the dependency structure "
                "is a directed chain branching into groups, without any level "
                "depending on one that comes after it."
            ),
            held_by=(
                "Descriptive consensus; see G. Larson, Classical Sāṃkhya (1969), on "
                "the enumeration and its dependency order."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "The ordering is a classificatory taxonomy rather than a "
                    "generative dependency, so reading it as a directed acyclic "
                    "dependency graph over-specifies it."
                ),
                held_by="Reading emphasised by commentators who treat the list as analytic.",
                is_contested=True,
            ),
        ],
        confidence=Confidence.MEDIUM,
        mathematical_definition=(
            "Let latent states z^(1)..z^(L) be assigned to levels of increasing "
            "granularity with a factorisation p(z^(1..L)) = p(z^(L)) * product over "
            "l of p(z^(l) | z^(l+1)). Each level is conditionally independent of all "
            "non-adjacent levels given its immediate parent — a Markov chain over "
            "levels. Information flows between distant levels only by traversing "
            "every intermediate level; direct cross-level shortcuts are forbidden."
        ),
        invariance_or_constraint=(
            "Level-Markov constraint: z^(l) ⊥ z^(l+2) | z^(l+1). The constraint is "
            "on the *absence* of edges, so it is a restriction on the hypothesis "
            "class, not an addition to it."
        ),
        computational_operator=(
            "Multi-scale latent state stack in which each scale reads and writes "
            "only its immediate neighbours, with a consistency penalty tying each "
            "level to a pooled summary of the level below."
        ),
        expected_inductive_bias=(
            "Forces long-range dependencies to be carried by coarse states that "
            "necessarily compress, so the model must find reusable summaries rather "
            "than memorising long-range token pairs."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="accuracy_at_unseen_greater_depth",
            direction=Direction.INCREASE,
            versus="a flat model matched on parameters and applied FLOPs",
            minimum_effect=5.0,
            units="percentage points",
            condition="test items nest deeper than any training item",
        ),
        applicable_task_families=[
            TaskFamily.REASONING, TaskFamily.MEMORY, TaskFamily.PLANNING],
        related_modern_methods=[
            "Hierarchical multiscale RNNs (Chung et al. 2017)",
            "Deep latent-variable ladders (Ladder VAE)",
            "Temporal abstraction and the options framework",
            "Hourglass and U-Net style multiscale transformers",
        ],
        no_advantage_conditions=[
            "The task's dependencies are flat, so intermediate levels only add path length",
            "Level boundaries misalign with the task's natural constituents",
            "Depth of nesting never exceeds what a flat model already handles",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-009",
        neutral_name="Scoped context inheritance with explicit scope termination",
        provenance=Provenance(
            work_title="Aṣṭādhyāyī",
            passage_ref="the governing-scope sūtras and the continuation convention (e.g. 3.1.1, 6.4.1)",
            tradition="Vyākaraṇa (grammatical science)",
            source_language="Sanskrit",
            approximate_date="c. 5th–4th century BCE (conventional dating; contested)",
            quoted_text=None,
            notes=(
                "The continuation convention is not stated by a single sūtra; it is "
                "reconstructed from the text's economy and codified by commentators."
            ),
            **_BOHTLINGK,
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "A term introduced in one rule is silently supplied to subsequent "
                "rules until it is cancelled or replaced, and certain rules act as "
                "headings that govern a stated range of following rules. Context is "
                "therefore inherited by position and terminated explicitly rather "
                "than restated."
            ),
            held_by=(
                "Standard account; see G. Cardona, Pāṇini: His Work and Its "
                "Traditions (1997), on continuation and governing rules."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "The extent of each governing scope is itself disputed in the "
                    "commentaries, so the inheritance structure is partly a "
                    "reconstruction rather than a given of the text."
                ),
                held_by="Position reflecting commentarial disagreement over scope extents.",
                is_contested=True,
            ),
        ],
        confidence=Confidence.HIGH,
        mathematical_definition=(
            "Maintain an environment E_t updated along a sequence by "
            "E_t = (1 - d_t) * U(E_{t-1}, x_t) + d_t * E_0, where d_t in {0,1} is a "
            "learned scope-termination indicator and U is a shared update. Any "
            "computation at position t may read E_t. The environment is thus "
            "persistent by default and reset only at explicitly predicted "
            "boundaries, rather than decaying at a fixed rate."
        ),
        invariance_or_constraint=(
            "Persistence: in the absence of a termination event the inherited "
            "context is carried forward unchanged in expectation, so the operator "
            "has no built-in forgetting timescale."
        ),
        computational_operator=(
            "Persistent episode-level state vector with a learned binary reset gate, "
            "broadcast to all positions within its scope."
        ),
        expected_inductive_bias=(
            "Separates 'what holds until told otherwise' from 'what is true here', "
            "so global constraints need not be re-derived at every position."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="accuracy_on_items_with_long_range_governing_context",
            direction=Direction.INCREASE,
            versus="an identical model whose episode state is reset every segment",
            minimum_effect=4.0,
            units="percentage points",
            condition="a directive at the start of an item governs decisions far later in it",
        ),
        applicable_task_families=[
            TaskFamily.MEMORY, TaskFamily.REASONING, TaskFamily.CONTINUAL_LEARNING],
        related_modern_methods=[
            "Lexical scoping and environment passing in interpreters",
            "Recurrent memory tokens and Transformer-XL segment recurrence",
            "Learned reset gates in GRU/LSTM",
            "Prefix and prompt conditioning",
        ],
        no_advantage_conditions=[
            "No context outlives a single segment",
            "Scope boundaries are unlearnable from the observable signal",
            "The context fits in the attention window anyway",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
    ))

    # ------------------------------------------------------------------
    P.append(FormalPrinciple(
        principle_id="FP-010",
        neutral_name="Fixed-point iteration of a shared operator with quiescence halting",
        provenance=Provenance(
            work_title="Aṣṭādhyāyī",
            passage_ref="derivational procedure as a whole (as reconstructed by the commentarial tradition)",
            tradition="Vyākaraṇa (grammatical science)",
            source_language="Sanskrit",
            approximate_date="c. 5th–4th century BCE (conventional dating; contested)",
            quoted_text=None,
            notes=(
                "This is the most heavily modernised record in the library. The "
                "text is a rule collection; describing its use as a rewriting system "
                "that runs to a fixed point is a 20th-century formalisation."
            ),
            **_BOHTLINGK,
        ),
        scholarly_interpretation=Interpretation(
            summary=(
                "A derivation proceeds by repeatedly applying whichever rules are "
                "applicable to the current form, re-examining the result after each "
                "application, and stopping when no rule applies. The same fixed rule "
                "set is consulted at every step; the number of steps is not fixed in "
                "advance and varies by input."
            ),
            held_by=(
                "Formal-grammar reading of the derivational procedure; developed in "
                "the literature comparing the grammar to rewriting systems, e.g. "
                "S. D. Joshi and P. Kiparsky's work on rule interaction, and Cardona "
                "(1997) on derivational order."
            ),
            is_contested=True,
            dissent=(
                "Whether the text presupposes a procedural derivation at all, or "
                "states conditions that a well-formed derivation must satisfy, is a "
                "live question."
            ),
        ),
        alternative_interpretations=[
            Interpretation(
                summary=(
                    "The rules are declarative well-formedness conditions rather "
                    "than an ordered procedure; the step-by-step derivation is a "
                    "pedagogical device of the commentaries."
                ),
                held_by="Declarative reading argued in parts of the modern literature.",
                is_contested=True,
            ),
        ],
        confidence=Confidence.MEDIUM,
        mathematical_definition=(
            "Let Phi: S -> S be a single parameterised operator and s_0 an encoded "
            "input. Define s_{t+1} = Phi(s_t) and a halting predicate h_t = "
            "sigma(w · s_t). The output is s_T with T = min{t : cumulative halting "
            "mass exceeds 1 - eps}, T bounded by T_max. All iterations share one "
            "parameter set, so parameter count is independent of T, and expected "
            "compute scales with the input-dependent T rather than with a fixed "
            "architectural depth."
        ),
        invariance_or_constraint=(
            "Parameter sharing across iterations: the transition applied at step t "
            "is identical for all t, so the model cannot encode step-specific "
            "behaviour and must express the computation as one repeatable move."
        ),
        computational_operator=(
            "Weight-tied recurrent refinement block with adaptive halting and a "
            "ponder-cost penalty on expected iteration count."
        ),
        expected_inductive_bias=(
            "Biases towards solutions expressible as iterating one transformation, "
            "which extrapolate to instances needing more iterations than any seen "
            "in training, at the cost of being unable to specialise by depth."
        ),
        falsifiable_prediction=FalsifiablePrediction(
            metric="accuracy_at_unseen_greater_depth",
            direction=Direction.INCREASE,
            versus="an untied stack matched on applied FLOPs and training tokens",
            minimum_effect=5.0,
            units="percentage points",
            condition="test items require more composition steps than any training item",
        ),
        applicable_task_families=[
            TaskFamily.REASONING, TaskFamily.PLANNING, TaskFamily.CONTINUAL_LEARNING],
        related_modern_methods=[
            "Universal Transformer (Dehghani et al. 2019)",
            "Adaptive Computation Time (Graves 2016)",
            "Deep equilibrium models (Bai et al. 2019)",
            "Iterative refinement decoders and diffusion-style denoising loops",
        ],
        no_advantage_conditions=[
            "The task needs depth-specialised transformations that tying forbids",
            "Required iteration count is constant across inputs",
            "Test depth never exceeds training depth, removing the extrapolation gap",
        ],
        review_status=ReviewStatus.DRAFT,
        authored_by=AUTHOR,
    ))

    return PrincipleRegistry(P)


def main() -> None:
    reg = build()
    paths = reg.save()
    print(f"wrote {len(paths)} principle records to {reg.library_dir}")
    for p in reg:
        print(f"  {p.principle_id}  {p.review_status.value:<13} "
              f"{p.confidence.value:<11} {p.neutral_name}")
    blind = reg.blind_view()
    print(f"\nblind view exposes {len(blind)} approved schemas "
          f"({len(reg) - len(blind)} withheld pending review):")
    for v in blind:
        print(f"  {v['schema_id']}  {v['neutral_name']}")


if __name__ == "__main__":
    main()
