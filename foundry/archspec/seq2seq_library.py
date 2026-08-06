"""Architecture catalogue for the seq2seq study, budget-matched end to end.

Matching is measured over the **whole encoder-decoder**, not the encoder alone.
The decoder is identical for every architecture, so matching totals is
equivalent to matching encoders — but measuring the total is what guarantees
that, rather than assuming it.

Two matched transformers are built, because a weight-tied model cannot equal an
untied one on parameters and FLOPs at once:

``transformer_param_matched``  at least the proposal's parameters
``transformer_flop_matched``   at least the proposal's measured training FLOPs

Searches round in the baseline's favour (``prefer="not_less_than"``).
"""
from __future__ import annotations

__all__ = ["BASE", "build_seq2seq_specs", "compile_encoder_decoder"]

from typing import Any

import torch

import foundry.models  # noqa: F401  (registers kinds)
from foundry.archspec.compiler import compile_spec
from foundry.archspec.estimator import MatchResult, count_parameters, match_budget
from foundry.archspec.spec import ArchRole, ArchSpec
from foundry.models.decoder import EncoderDecoder, sequence_loss

BASE: dict[str, Any] = {
    "d_model": 64,
    "n_heads": 4,
    "n_steps": 4,        # applied refinement steps for the proposal
    "n_layers": 4,       # applied layers for stacked baselines
    "segment_size": 8,
    "ff_mult": 4,
    "decoder_layers": 2,
}


def compile_encoder_decoder(spec: ArchSpec, meta: Any,
                            decoder_layers: int = 2) -> EncoderDecoder:
    """Build the encoder from a spec and attach the shared decoder."""
    encoder = compile_spec(spec, meta)
    return EncoderDecoder(encoder, meta.vocab_size, spec.dims["d_model"],
                          meta.max_tgt_len, n_heads=spec.dims.get("n_heads", 4),
                          decoder_layers=decoder_layers)


def _rhsn(name: str, role: ArchRole, description: str, *,
          controls_for: str | None = None, removes: str | None = None,
          principles: list[str] | None = None, **hp: Any) -> ArchSpec:
    dims = {k: BASE[k] for k in ("d_model", "n_heads", "n_steps",
                                 "segment_size", "ff_mult")}
    for k in list(hp):
        if isinstance(hp[k], int) and not isinstance(hp[k], bool):
            dims[k] = hp.pop(k)
    return ArchSpec(name=name, kind="rhsn", role=role, dims=dims, hparams=hp,
                    principle_ids=list(principles or []),
                    controls_for=controls_for, removes_principle=removes,
                    description=description)


def _plain(name: str, kind: str, role: ArchRole, description: str,
           controls_for: str | None = None, **dims: Any) -> ArchSpec:
    d = {"d_model": BASE["d_model"], "ff_mult": BASE["ff_mult"]}
    hp: dict[str, Any] = {}
    for k, v in dims.items():
        (d if isinstance(v, int) and not isinstance(v, bool) else hp)[k] = v
    return ArchSpec(name=name, kind=kind, role=role, dims=d, hparams=hp,
                    controls_for=controls_for, description=description)


def build_seq2seq_specs(meta: Any, batch_size: int = 64
                        ) -> tuple[dict[str, ArchSpec], dict[str, Any]]:
    """Build the study's spec set with budgets matched over the full model."""
    g = torch.Generator().manual_seed(0)
    src = torch.randint(3, meta.vocab_size, (batch_size, meta.max_src_len),
                        generator=g)
    tgt_in = torch.randint(3, meta.vocab_size, (batch_size, meta.max_tgt_len),
                           generator=g)
    tgt_out = torch.randint(3, meta.vocab_size, (batch_size, meta.max_tgt_len),
                            generator=g)
    dec_layers = BASE["decoder_layers"]

    def step(m: torch.nn.Module) -> torch.Tensor:
        return sequence_loss(m(src, tgt_in), tgt_out)

    def total_params(m: EncoderDecoder) -> int:
        return count_parameters(m)

    def total_flops(m: EncoderDecoder) -> int:
        from foundry.archspec.estimator import measure_flops
        return measure_flops(m, step, True)

    proposal = _rhsn(
        "rhsn", ArchRole.PROPOSAL,
        "Three state levels, one weight-tied refinement operator with adaptive "
        "halting, cross-level consistency. Source-neutral operators "
        "OP-MULTISCALE-LATENT-HIERARCHY, OP-SCOPED-PERSISTENT-STATE, "
        "OP-RECURSIVE-REFINEMENT, OP-QUIESCENCE-HALTING.",
        principles=["OP-RECURSIVE-REFINEMENT", "OP-QUIESCENCE-HALTING",
                    "OP-MULTISCALE-LATENT-HIERARCHY", "OP-SCOPED-PERSISTENT-STATE"],
        n_levels=3, tie_weights=True, halting=True, consistency_weight=0.1,
        segment_mode="contiguous", episode_reset=True)

    ref = compile_encoder_decoder(proposal, meta, dec_layers)
    target_params, target_flops = total_params(ref), total_flops(ref)
    heads = BASE["n_heads"]
    matches: dict[str, MatchResult] = {}

    def search(label: str, make_spec, measure, target: int) -> int:
        res = match_budget(
            build_fn=lambda w: compile_encoder_decoder(make_spec(w), meta, dec_layers),
            measure_fn=measure, target=target, knob="d_model",
            lo=heads, hi=12 * BASE["d_model"], step=heads,
            prefer="not_less_than")
        matches[label] = res
        return res.value

    def tf(w: int) -> ArchSpec:
        return _plain("probe", "transformer", ArchRole.BASELINE, "",
                      n_layers=BASE["n_layers"], n_heads=heads, d_model=w)

    tf_p = search("transformer_param_matched", tf, total_params, target_params)
    tf_f = search("transformer_flop_matched", tf, total_flops, target_flops)
    ut_p = search("universal_transformer_param_matched",
                  lambda w: _rhsn("probe", ArchRole.BASELINE, "", n_levels=1,
                                  tie_weights=True, halting=True,
                                  consistency_weight=0.0, d_model=w),
                  total_params, target_params)
    ssm_w = search("ssm",
                   lambda w: _plain("probe", "ssm", ArchRole.BASELINE, "",
                                    n_layers=BASE["n_layers"], d_model=w,
                                    d_state=4, expand=1, d_conv=4),
                   total_params, target_params)
    mix_w = search("token_mixer",
                   lambda w: _plain("probe", "token_mixer", ArchRole.BASELINE, "",
                                    n_layers=BASE["n_layers"], d_model=w,
                                    token_mult=2),
                   total_params, target_params)

    specs: dict[str, ArchSpec] = {
        "rhsn": proposal,
        "transformer_param_matched": _plain(
            "transformer_param_matched", "transformer", ArchRole.BASELINE,
            "Standard transformer encoder, width searched to at least the "
            "proposal's total parameters.",
            n_layers=BASE["n_layers"], n_heads=heads, d_model=tf_p),
        "transformer_flop_matched": _plain(
            "transformer_flop_matched", "transformer",
            ArchRole.COMPUTE_MATCHED_CONTROL,
            "Same measured training FLOPs as the proposal, without weight "
            "tying, hierarchy or halting.", controls_for="rhsn",
            n_layers=BASE["n_layers"], n_heads=heads, d_model=tf_f),
        "universal_transformer_param_matched": _rhsn(
            "universal_transformer_param_matched", ArchRole.BASELINE,
            "The proposal with hierarchy removed and width restored to "
            "parameter parity: weight-tied flat recursion with halting. This "
            "is the primary comparator — the question is whether the level "
            "constraint earns its place on top of this.",
            n_levels=1, tie_weights=True, halting=True, consistency_weight=0.0,
            d_model=ut_p),
        "ssm": _plain(
            "ssm", "ssm", ArchRole.BASELINE,
            "Bidirectional selective state-space encoder, parameter-matched.",
            n_layers=BASE["n_layers"], d_model=ssm_w, d_state=4, expand=1,
            d_conv=4),
        "token_mixer": _plain(
            "token_mixer", "token_mixer", ArchRole.BASELINE,
            "Non-attention all-MLP encoder, parameter-matched. Its token-mixing "
            "MLP has one weight per position, so it requires fixed-width input; "
            "SCAN sources are padded to a constant width, so this is workable "
            "here but is a genuine architectural limitation.",
            n_layers=BASE["n_layers"], d_model=mix_w, token_mult=2),
    }

    report = {
        "target_params_total_model": target_params,
        "target_train_flops_per_step_total_model": target_flops,
        "probe_batch_size": batch_size,
        "decoder_layers": dec_layers,
        "matched_over": "encoder + shared decoder (whole model)",
        "matches": {k: v.to_dict() for k, v in matches.items()},
        "unmatched_within_tolerance": sorted(
            k for k, v in matches.items() if not v.within_tolerance),
    }
    for s in specs.values():
        s.validate()
    return specs, report
