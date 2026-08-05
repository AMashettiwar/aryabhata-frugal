"""The study's architecture catalogue, including budget-matched baselines.

:func:`build_study_specs` is the "baseline generator" of the architecture
studio. It takes the proposal, measures its parameter count and its measured
training FLOPs, and then *searches* baseline widths and depths so that the
comparison is matched rather than asserted. The search runs before training and
its full trace is returned, so the preregistration can record what was matched,
how closely, and on which axis.

Two matched transformers are produced, because one is not enough:

``transformer_param_matched``  same parameters, fewer FLOPs than the proposal
``transformer_flop_matched``   same measured training FLOPs, more parameters

A weight-tied model cannot be equal to an untied one on both axes at once. The
protocol's requirement that a gain not be explained by extra parameters *or*
extra compute is therefore tested against the pair: a real effect must beat both.
"""
from __future__ import annotations

__all__ = ["BASE_CONFIG", "rhsn_spec", "build_study_specs", "principle_sweep_specs"]

from typing import Any, Dict, List, Tuple

import torch

from foundry.archspec.compiler import compile_spec
from foundry.archspec.estimator import (
    MatchResult,
    count_parameters,
    match_budget,
    measure_flops,
)
from foundry.archspec.spec import (
    ArchRole,
    ArchSpec,
    ComponentSpec,
    LOGITS,
    SEQUENCE,
    ShapeSignature,
    TOKENS,
)

#: Shared across every architecture in the study. Chosen before any results were
#: seen, sized so that a full seeded sweep fits the declared compute budget.
BASE_CONFIG: Dict[str, Any] = {
    "d_model": 64,
    "n_heads": 4,
    "n_steps": 4,          # applied refinement steps for the proposal
    "segment_size": 8,
    "ff_mult": 4,
}

_RHSN_COMPONENTS = [
    ComponentSpec("embedding", "embed", TOKENS, SEQUENCE),
    ComponentSpec(
        "hierarchical_state_stack", "levels", SEQUENCE, SEQUENCE,
        config={"levels": ["token", "segment", "episode"]},
        principle_ids=("FP-008",), is_principle_carrier=True),
    ComponentSpec(
        "scoped_episode_state", "episode", SEQUENCE, SEQUENCE,
        config={"reset_gate": True},
        principle_ids=("FP-009",), is_principle_carrier=True),
    ComponentSpec(
        "recursive_refinement", "phi", SEQUENCE, SEQUENCE,
        config={"tied": True, "halting": "act"},
        principle_ids=("FP-010",), is_principle_carrier=True),
    ComponentSpec("classifier", "readout", SEQUENCE, LOGITS),
]


def rhsn_spec(name: str, role: ArchRole, *, description: str = "",
              controls_for: str | None = None,
              removes_principle: str | None = None,
              principle_ids: List[str] | None = None,
              **hparams: Any) -> ArchSpec:
    """Build an RHSN-family spec. All variants differ only in ``hparams``."""
    dims = {"d_model": BASE_CONFIG["d_model"], "n_heads": BASE_CONFIG["n_heads"],
            "n_steps": BASE_CONFIG["n_steps"],
            "segment_size": BASE_CONFIG["segment_size"],
            "ff_mult": BASE_CONFIG["ff_mult"]}
    for k in list(hparams):
        if isinstance(hparams[k], int) and not isinstance(hparams[k], bool):
            dims[k] = hparams.pop(k)
    default_principles = ["FP-008", "FP-009", "FP-010"]
    if principle_ids is None:
        principle_ids = default_principles if role is ArchRole.PROPOSAL else []
    components = _RHSN_COMPONENTS if role is ArchRole.PROPOSAL else []
    return ArchSpec(
        name=name, kind="rhsn", role=role, dims=dims, hparams=hparams,
        components=list(components), principle_ids=list(principle_ids),
        controls_for=controls_for, removes_principle=removes_principle,
        description=description)


def _baseline(name: str, kind: str, role: ArchRole, description: str,
              controls_for: str | None = None, **dims: Any) -> ArchSpec:
    d = {"d_model": BASE_CONFIG["d_model"], "ff_mult": BASE_CONFIG["ff_mult"]}
    hp: Dict[str, Any] = {}
    for k, v in dims.items():
        (d if isinstance(v, int) and not isinstance(v, bool) else hp)[k] = v
    return ArchSpec(name=name, kind=kind, role=role, dims=d, hparams=hp,
                    controls_for=controls_for, description=description)


# ----------------------------------------------------------------------
def _probe_batch(task: Any, batch_size: int = 32) -> torch.Tensor:
    g = torch.Generator().manual_seed(0)
    x = torch.randint(1, task.vocab_size, (batch_size, task.max_seq_len),
                      generator=g)
    x[:, 0] = task.cls_id
    return x


def _train_flops(model: Any, x: torch.Tensor) -> int:
    def step(m: Any) -> torch.Tensor:
        out = m(x)
        return out.logits.float().pow(2).mean()
    return measure_flops(model, step, include_backward=True)


def build_study_specs(task: Any, batch_size: int = 32
                      ) -> Tuple[Dict[str, ArchSpec], Dict[str, Any]]:
    """Build the full preregistered spec set for ``task``, with budgets matched.

    Returns ``(specs, report)``. The report records every budget search — its
    target, what it achieved, the relative error and the full evaluation trace —
    so a reader can check that the matching was honest and tight.
    """
    x = _probe_batch(task, batch_size)

    proposal = rhsn_spec(
        "rhsn", ArchRole.PROPOSAL,
        description=(
            "Recursive hierarchical state network: three state levels, one "
            "weight-tied refinement operator applied with adaptive halting, and "
            "a cross-level consistency objective."),
        n_levels=3, tie_weights=True, halting=True, consistency_weight=0.1,
        segment_mode="contiguous", episode_reset=True)

    ref = compile_spec(proposal, task)
    target_params = count_parameters(ref)
    target_flops = _train_flops(ref, x)

    heads = BASE_CONFIG["n_heads"]
    n_applied = BASE_CONFIG["n_steps"]
    matches: Dict[str, MatchResult] = {}

    def search(label: str, build_probe, measure, target: int) -> int:
        """Search a width for one baseline and record the trace."""
        res = match_budget(
            build_fn=lambda w: compile_spec(build_probe(w), task),
            measure_fn=measure, target=target, knob="d_model",
            lo=heads, hi=12 * BASE_CONFIG["d_model"], step=heads,
            prefer="not_less_than")
        matches[label] = res
        return res.value

    def tf_probe(width: int, **extra):
        return _baseline("probe", "transformer", ArchRole.BASELINE, "",
                         n_layers=n_applied, n_heads=heads, d_model=width, **extra)

    flops_of = lambda m: _train_flops(m, x)

    tf_param_w = search("transformer_param_matched", tf_probe,
                        count_parameters, target_params)
    tf_flop_w = search("transformer_flop_matched", tf_probe,
                       flops_of, target_flops)
    ssm_w = search(
        "ssm",
        lambda w: _baseline("probe", "ssm", ArchRole.BASELINE, "",
                            n_layers=n_applied, d_model=w, d_state=4,
                            expand=1, d_conv=4),
        count_parameters, target_params)
    mem_w = search(
        "memory_transformer",
        lambda w: _baseline("probe", "memory_transformer", ArchRole.BASELINE, "",
                            n_layers=n_applied, n_heads=heads, d_model=w,
                            n_memory=8),
        count_parameters, target_params)
    mix_w = search(
        "token_mixer",
        lambda w: _baseline("probe", "token_mixer", ArchRole.BASELINE, "",
                            n_layers=n_applied, d_model=w, token_mult=2),
        count_parameters, target_params)
    ut_w = search(
        "universal_transformer_param_matched",
        lambda w: rhsn_spec("probe", ArchRole.BASELINE, n_levels=1,
                            tie_weights=True, halting=True,
                            consistency_weight=0.0, d_model=w),
        count_parameters, target_params)

    specs: Dict[str, ArchSpec] = {"rhsn": proposal}

    # --- required baselines -------------------------------------------
    specs["transformer_param_matched"] = _baseline(
        "transformer_param_matched", "transformer", ArchRole.BASELINE,
        "Standard pre-LN transformer, width searched to match proposal parameters.",
        n_layers=n_applied, n_heads=heads, d_model=tf_param_w)
    specs["transformer_flop_matched"] = _baseline(
        "transformer_flop_matched", "transformer", ArchRole.COMPUTE_MATCHED_CONTROL,
        "Same measured training FLOPs as the proposal with no weight tying, no "
        "hierarchy and no halting: the equal-compute, no-principle control.",
        controls_for="rhsn",
        n_layers=n_applied, n_heads=heads, d_model=tf_flop_w)
    specs["ssm"] = _baseline(
        "ssm", "ssm", ArchRole.BASELINE,
        "Bidirectional selective state-space (Mamba-family) baseline, width "
        "searched to match proposal parameters.",
        n_layers=n_applied, d_model=ssm_w, d_state=4, expand=1, d_conv=4)
    specs["memory_transformer"] = _baseline(
        "memory_transformer", "memory_transformer", ArchRole.BASELINE,
        "Memory-augmented transformer with learned persistent slots, width "
        "searched to match proposal parameters.",
        n_layers=n_applied, n_heads=heads, d_model=mem_w, n_memory=8)
    specs["token_mixer"] = _baseline(
        "token_mixer", "token_mixer", ArchRole.BASELINE,
        "Parameter-matched neutral all-MLP architecture: no attention, no "
        "recurrence, no hierarchy.",
        n_layers=n_applied, d_model=mix_w, token_mult=2)

    # --- ablations: each removes exactly one principle ------------------
    specs["universal_transformer"] = rhsn_spec(
        "universal_transformer", ArchRole.ABLATION,
        description=(
            "Hierarchy removed: a single flat token level with the tied operator "
            "and halting retained. This configuration is exactly the Universal "
            "Transformer, so it serves simultaneously as the required recurrent-"
            "transformer baseline and as the FP-008 ablation."),
        controls_for="rhsn", removes_principle="FP-008",
        n_levels=1, tie_weights=True, halting=True, consistency_weight=0.0)
    specs["universal_transformer_param_matched"] = rhsn_spec(
        "universal_transformer_param_matched", ArchRole.BASELINE,
        description=(
            "The flat recurrent transformer widened until it has as many "
            "parameters as the proposal. Removing hierarchy also removes "
            "parameters, so the narrow ablation alone cannot separate 'hierarchy "
            "helps' from 'more parameters help'; this spec closes that gap."),
        n_levels=1, tie_weights=True, halting=True, consistency_weight=0.0,
        d_model=ut_w)
    specs["rhsn_no_recursion"] = rhsn_spec(
        "rhsn_no_recursion", ArchRole.ABLATION,
        description=(
            "Shared operator removed: Phi is untied across the four steps. "
            "Identical structure and identical FLOPs, more parameters."),
        controls_for="rhsn", removes_principle="FP-010",
        n_levels=3, tie_weights=False, halting=True, consistency_weight=0.1)
    specs["rhsn_no_halting"] = rhsn_spec(
        "rhsn_no_halting", ArchRole.ABLATION,
        description="Quiescence halting removed: a fixed four steps for every input.",
        controls_for="rhsn", removes_principle="FP-010",
        n_levels=3, tie_weights=True, halting=False, consistency_weight=0.1)
    specs["rhsn_no_episode"] = rhsn_spec(
        "rhsn_no_episode", ArchRole.ABLATION,
        description="Episode level removed: token and segment levels only.",
        controls_for="rhsn", removes_principle="FP-009",
        n_levels=2, tie_weights=True, halting=True, consistency_weight=0.1)
    specs["rhsn_no_reset"] = rhsn_spec(
        "rhsn_no_reset", ArchRole.ABLATION,
        description=(
            "Scope termination removed: the episode state is updated but never "
            "reset toward its initial value."),
        controls_for="rhsn", removes_principle="FP-009",
        n_levels=3, tie_weights=True, halting=True, consistency_weight=0.1,
        episode_reset=False)
    specs["rhsn_no_consistency"] = rhsn_spec(
        "rhsn_no_consistency", ArchRole.ABLATION,
        description="Cross-level consistency objective removed (weight set to zero).",
        controls_for="rhsn", removes_principle="FP-008",
        n_levels=3, tie_weights=True, halting=True, consistency_weight=0.0)

    # --- structural controls -------------------------------------------
    specs["rhsn_random_segments"] = rhsn_spec(
        "rhsn_random_segments", ArchRole.RANDOM_STRUCTURE_CONTROL,
        description=(
            "Structure randomised: a fixed random position-to-segment map "
            "replaces contiguous grouping. Identical parameters and FLOPs; the "
            "hierarchy no longer corresponds to anything in the input."),
        controls_for="rhsn",
        n_levels=3, tie_weights=True, halting=True, consistency_weight=0.1,
        segment_mode="random")
    specs["rhsn_strided_segments"] = rhsn_spec(
        "rhsn_strided_segments", ArchRole.LESION_CONTROL,
        description=(
            "Wrong but equally complex structure: neighbouring positions are "
            "assigned to different segments by interleaving."),
        controls_for="rhsn",
        n_levels=3, tie_weights=True, halting=True, consistency_weight=0.1,
        segment_mode="strided")

    report = {
        "target_params": target_params,
        "target_train_flops_per_step": target_flops,
        "probe_batch_size": batch_size,
        "matches": {k: v.to_dict() for k, v in matches.items()},
        "unmatched_within_tolerance": sorted(
            k for k, v in matches.items() if not v.within_tolerance),
    }
    for s in specs.values():
        s.validate()
    return specs, report


def principle_sweep_specs(values: List[int] | None = None) -> Dict[str, ArchSpec]:
    """Vary the strength of the recursion principle: number of applied steps.

    The principle predicts that out-of-distribution depth accuracy improves
    monotonically in ``n_steps`` up to the depth the task requires, and then
    flattens. A non-monotone or flat curve is evidence against the mechanism
    being what produces any observed gain.
    """
    values = values or [1, 2, 3, 4, 6, 8]
    out: Dict[str, ArchSpec] = {}
    for t in values:
        out[f"rhsn_T{t}"] = rhsn_spec(
            f"rhsn_T{t}", ArchRole.PROPOSAL,
            description=f"Proposal with {t} applied refinement steps.",
            n_steps=t, n_levels=3, tie_weights=True, halting=True,
            consistency_weight=0.1, segment_mode="contiguous",
            episode_reset=True)
    return out
