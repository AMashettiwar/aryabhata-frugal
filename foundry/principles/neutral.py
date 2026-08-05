"""Track B: the source-neutral operator catalogue.

The same mathematics as Track A, stated without any textual claim. A Track B
entry names an operator, defines it, predicts what it should do, and lists the
prior art it resembles. It has no provenance, no tradition, no interpretation
and no reviewer requirement, because it asserts nothing about history.

This exists so the research programme survives the rejection of every textual
extraction. If a scholar rejects all ten Track A records tomorrow, Track B is
untouched and the experiments still mean what they meant — they were always
tests of operators, not of readings.

The relationship runs one way. A Track A record may *point at* a Track B
operator; a Track B operator never depends on a Track A record, and
``requires_textual_review`` is False for every entry by construction.
"""
from __future__ import annotations

__all__ = ["NEUTRAL_CATALOGUE", "NeutralOperator", "catalogue_hash", "get"]

from dataclasses import asdict, dataclass, field
from typing import Any

from foundry.provenance.hashing import hash_json


@dataclass(frozen=True)
class NeutralOperator:
    """A named computational operator, defined without reference to any source."""

    operator_id: str
    name: str
    definition: str
    invariant: str
    expected_inductive_bias: str
    falsifiable_prediction: str
    applicable_task_families: tuple[str, ...]
    closest_prior_art: tuple[str, ...]
    no_advantage_conditions: tuple[str, ...]
    #: Always False. Track B makes no historical claim, so nothing about it is
    #: gated on textual review.
    requires_textual_review: bool = field(default=False, init=False)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["applicable_task_families"] = list(self.applicable_task_families)
        d["closest_prior_art"] = list(self.closest_prior_art)
        d["no_advantage_conditions"] = list(self.no_advantage_conditions)
        return d


NEUTRAL_CATALOGUE: dict[str, NeutralOperator] = {
    op.operator_id: op for op in (
        NeutralOperator(
            operator_id="OP-RECURSIVE-REFINEMENT",
            name="Recursive refinement",
            definition=(
                "A single parameterised operator Phi applied T times to a state, "
                "s_{t+1} = Phi(s_t), with parameters shared across all "
                "applications so parameter count is independent of T."),
            invariant=(
                "Parameter identity across iterations: the transition at step t "
                "is identical for all t, so the model cannot encode step-specific "
                "behaviour."),
            expected_inductive_bias=(
                "Favours solutions expressible as iterating one transformation, "
                "which extrapolate to instances needing more iterations than any "
                "seen in training, at the cost of depth specialisation."),
            falsifiable_prediction=(
                "Accuracy on inputs requiring more composition steps than any "
                "training input exceeds an untied stack matched on applied FLOPs "
                "and training tokens by at least 5 percentage points."),
            applicable_task_families=("reasoning", "planning", "continual_learning"),
            closest_prior_art=(
                "Universal Transformer (Dehghani et al. 2019)",
                "Deep equilibrium models (Bai et al. 2019)",
                "Weight-tied ResNets / iterative refinement decoders"),
            no_advantage_conditions=(
                "The task needs depth-specialised transformations",
                "Required iteration count is constant across inputs",
                "Test depth never exceeds training depth"),
        ),
        NeutralOperator(
            operator_id="OP-QUIESCENCE-HALTING",
            name="Quiescence-based adaptive halting",
            definition=(
                "A halting probability p_t = sigma(w . s_t) accumulated across "
                "iterations; the output is the halting-weighted sum of per-step "
                "states, with any example still running at the step limit forced "
                "to halt and receiving its entire remaining probability mass."),
            invariant=(
                "Per-example halting weights sum to exactly one, so the readout "
                "is a convex combination of states rather than a scaled state."),
            expected_inductive_bias=(
                "Allocates iteration count per input, biasing towards solutions "
                "whose difficulty is inferable from the input itself."),
            falsifiable_prediction=(
                "Forcing the trained model to a single iteration degrades "
                "out-of-distribution depth accuracy substantially more than it "
                "degrades in-distribution accuracy."),
            applicable_task_families=("reasoning", "planning"),
            closest_prior_art=(
                "Adaptive Computation Time (Graves 2016)",
                "PonderNet (Banino et al. 2021)",
                "Early-exit and cascade inference"),
            no_advantage_conditions=(
                "All inputs need the same amount of computation",
                "The halting signal is not inferable from the state",
                "Dense batching makes adaptive depth free of compute saving"),
        ),
        NeutralOperator(
            operator_id="OP-MULTISCALE-LATENT-HIERARCHY",
            name="Multiscale latent hierarchy with level-Markov conditioning",
            definition=(
                "Latent states z^(1)..z^(L) at increasing granularity factorised "
                "as p(z^(L)) * prod_l p(z^(l) | z^(l+1)), so each level is "
                "conditionally independent of non-adjacent levels given its "
                "immediate parent. Cross-level shortcuts are forbidden."),
            invariant=(
                "z^(l) is independent of z^(l+2) given z^(l+1). The constraint is "
                "on absent edges, so it restricts the hypothesis class rather "
                "than extending it."),
            expected_inductive_bias=(
                "Forces long-range dependencies through coarse states that must "
                "compress, rewarding reusable summaries over memorised long-range "
                "token pairs."),
            falsifiable_prediction=(
                "Accuracy on items nesting deeper than any training item exceeds "
                "a flat model matched on parameters and applied FLOPs by at least "
                "5 percentage points."),
            applicable_task_families=("reasoning", "memory", "planning"),
            closest_prior_art=(
                "Hierarchical multiscale RNNs (Chung et al. 2017)",
                "Ladder VAE and deep latent-variable ladders",
                "Hourglass / U-Net multiscale transformers",
                "Options framework and temporal abstraction"),
            no_advantage_conditions=(
                "Task dependencies are flat, so levels only add path length",
                "Level boundaries misalign with the task's constituents",
                "Nesting depth never exceeds what a flat model handles"),
        ),
        NeutralOperator(
            operator_id="OP-SCOPED-PERSISTENT-STATE",
            name="Scoped persistent state with learned termination",
            definition=(
                "An environment E_t updated by E_t = (1 - d_t) U(E_{t-1}, x_t) + "
                "d_t E_0, where d_t in {0,1} is a learned scope-termination "
                "indicator. State persists by default and resets only at "
                "predicted boundaries, with no built-in decay timescale."),
            invariant=(
                "Persistence: absent a termination event the inherited context is "
                "carried forward unchanged in expectation."),
            expected_inductive_bias=(
                "Separates 'what holds until told otherwise' from 'what is true "
                "here', so global constraints need not be re-derived per position."),
            falsifiable_prediction=(
                "On items where a directive at the start governs a decision far "
                "later, accuracy exceeds an identical model whose state is reset "
                "every segment by at least 4 percentage points."),
            applicable_task_families=("memory", "reasoning", "continual_learning"),
            closest_prior_art=(
                "Recurrent memory tokens; Transformer-XL segment recurrence",
                "Learned reset gates in GRU/LSTM",
                "Lexical scoping and environment passing in interpreters"),
            no_advantage_conditions=(
                "No context outlives a single segment",
                "Scope boundaries are unlearnable from the observable signal",
                "The context already fits in the attention window"),
        ),
        NeutralOperator(
            operator_id="OP-PRIORITY-OVERRIDE-ROUTING",
            name="Priority-ordered override routing",
            definition=(
                "Given rules r_1..r_K with applicability predicates, a total "
                "priority order and a partial specificity order, exactly one rule "
                "fires per state: the highest-ranked applicable rule under "
                "lexicographic (specificity, priority) order. No averaging over "
                "applicable rules is permitted."),
            invariant=(
                "Winner-take-all: adding a lower-priority applicable rule cannot "
                "change the output, a property softmax mixtures lack."),
            expected_inductive_bias=(
                "Favours hypotheses where exceptions preempt defaults cleanly, so "
                "a rare special case need not outweigh a frequent general one."),
            falsifiable_prediction=(
                "On items governed by a rare exception to a frequent pattern, "
                "accuracy exceeds softmax-mixture routing of equal parameters and "
                "FLOPs by at least 5 percentage points."),
            applicable_task_families=("reasoning", "continual_learning"),
            closest_prior_art=(
                "Top-1 hard routing in mixture-of-experts (Switch Transformer)",
                "Decision lists (Rivest 1987)",
                "Default logic; answer-set programming",
                "Elsewhere Condition in generative phonology"),
            no_advantage_conditions=(
                "No genuine exceptions exist in the data",
                "Exceptions are frequent enough for a soft mixture",
                "Hard selection destroys gradient signal at this scale"),
        ),
        NeutralOperator(
            operator_id="OP-LOGARITHMIC-COMPOSITION",
            name="Logarithmic-depth composition by repeated squaring",
            definition=(
                "For a shared operator F, build the ladder F^(2^{k+1}) = "
                "F^(2^k) o F^(2^k) and compose the powers selected by the set "
                "bits of n, reaching effective depth n in O(log n) applications "
                "with one operator's worth of parameters."),
            invariant=(
                "Weight identity across the ladder: each level is the square of "
                "the level below."),
            expected_inductive_bias=(
                "Makes deep effective composition reachable by extrapolating a "
                "gate pattern rather than a layer count."),
            falsifiable_prediction=(
                "Accuracy at composition depths beyond the training range exceeds "
                "a fixed-depth stack matched on applied FLOPs by at least 8 "
                "percentage points."),
            applicable_task_families=("reasoning", "planning"),
            closest_prior_art=(
                "Binary lifting / sparse tables for ancestor queries",
                "Exponentiation by squaring",
                "Blelloch scan and associative-scan state-space models"),
            no_advantage_conditions=(
                "The transition is not associative",
                "Required depth is small enough to unroll",
                "Depth varies per token beyond a global gate ladder"),
        ),
        NeutralOperator(
            operator_id="OP-MIXED-RADIX-PERIODIC-CODE",
            name="Mixed-radix periodic position encoding",
            definition=(
                "Encode position t by phases 2*pi*t/T_j for periods T_1..T_J "
                "whose successive ratios are small integers, making the composite "
                "exactly periodic with period T_J and each phase a digit of a "
                "mixed-radix expansion of t."),
            invariant=(
                "Exact mixed-radix decodability: the phase tuple determines t "
                "uniquely within the outermost period."),
            expected_inductive_bias=(
                "Represents position as a hierarchy of place values, biasing "
                "coarse decisions to coarse phases and local ones to fine phases."),
            falsifiable_prediction=(
                "On tasks whose structure is periodic with a period the radix set "
                "divides, accuracy at positions beyond the training range exceeds "
                "geometric-frequency rotary encoding by at least 5 points."),
            applicable_task_families=("memory", "reasoning"),
            closest_prior_art=(
                "Sinusoidal and rotary position embeddings",
                "Mixed-radix and residue number systems",
                "Grid-cell modular position codes"),
            no_advantage_conditions=(
                "Task structure is aperiodic or coprime to the radix set",
                "Required resolution exceeds the innermost period",
                "Absolute positions are learnable within the range used"),
        ),
        NeutralOperator(
            operator_id="OP-STRATIFIED-VISIBILITY",
            name="Stratified computation with delayed visibility",
            definition=(
                "Partition updates into ordered strata B_1..B_M where B_m reads "
                "the state produced by earlier strata only; trigger predicates "
                "inside B_m evaluate on s_{m-1}, and feedback from later to "
                "earlier strata is blocked in forward and backward passes."),
            invariant=(
                "Acyclic visibility: the inter-stratum dependency graph is a "
                "chain, so no update cascades backwards within a pass."),
            expected_inductive_bias=(
                "Prevents late local corrections from perturbing the features "
                "earlier computation conditions on."),
            falsifiable_prediction=(
                "On items requiring two or more edits with overlapping trigger "
                "conditions, accuracy exceeds a mutually-visible model by at "
                "least 4 percentage points."),
            applicable_task_families=("reasoning",),
            closest_prior_art=(
                "Stratified negation in Datalog",
                "Level ordering in Lexical Phonology",
                "Double buffering of state updates; stop-gradient staging"),
            no_advantage_conditions=(
                "Edits never interact",
                "The task requires cascading updates stratification forbids",
                "A learned model recovers the ordering unaided"),
        ),
    )
}


def get(operator_id: str) -> NeutralOperator:
    if operator_id not in NEUTRAL_CATALOGUE:
        raise KeyError(f"unknown neutral operator {operator_id!r}; "
                       f"available: {sorted(NEUTRAL_CATALOGUE)}")
    return NEUTRAL_CATALOGUE[operator_id]


def catalogue_hash() -> str:
    """Hash of the whole catalogue, for inclusion in a study freeze."""
    return hash_json({k: v.to_dict()
                      for k, v in sorted(NEUTRAL_CATALOGUE.items())})
