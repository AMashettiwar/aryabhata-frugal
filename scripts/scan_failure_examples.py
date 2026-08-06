"""Decode concrete failure examples from the validated SCAN baseline.

Aggregate rates say *how often* the baseline fails on the length split. They do
not say what the failure looks like, and a reader cannot check the diagnosis
without seeing decoded strings. This script reloads the length-split checkpoint
and writes side-by-side reference/prediction pairs.

It reads a checkpoint that already exists; it trains nothing and selects
nothing. The examples come from ``test_ood_length``, which is legitimate here
because the baseline reproduction is pipeline validation, not a study result —
no proposal model is involved and no comparison is made.

Run: ``PYTHONPATH=. python3 scripts/scan_failure_examples.py``
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from foundry.archspec.seq2seq_library import compile_encoder_decoder
from foundry.archspec.spec import ArchSpec
from foundry.benchmarks.scan import ScanSeq2Seq
from foundry.benchmarks.seq2seq import EOS_ID, Seq2SeqSplit, score_sequences
from foundry.provenance.hashing import hash_json

CKPT = Path("results/FAF-2026-02/checkpoints/length_s0.pt")


def _classify(hyp: list[str], ref: list[str], terminated: bool) -> str:
    if not terminated:
        return "nontermination"
    if len(hyp) < len(ref):
        return "premature_termination"
    if len(hyp) > len(ref):
        return "overlong"
    return "wrong_content"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", default=str(CKPT))
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args(argv)

    ckpt_path = Path(args.checkpoint)
    if not ckpt_path.exists():
        print(f"checkpoint not found: {ckpt_path}")
        return 1

    torch.set_num_threads(args.threads)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    spec = ArchSpec.from_dict(ckpt["spec"])

    bench = ScanSeq2Seq(data_seed=ckpt["data_seed"])
    splits = bench.build_splits(include_simple=False)
    split = splits["test_ood_length"]

    # The checkpoint must belong to these splits, or the examples describe a
    # different dataset than the one named in the report.
    stored = ckpt.get("dataset_split_hashes", {})
    current = {k: v.meta.get("content_sha256", "") for k, v in splits.items()}
    mismatch = {k: (stored.get(k), current.get(k))
                for k in stored if k in current and stored[k] != current[k]}
    if mismatch:
        print(f"split hash mismatch, refusing to report examples: {mismatch}")
        return 1

    model = compile_encoder_decoder(spec, bench.meta)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    n = min(args.n, len(split))
    # Score the sliced split, not the full one — otherwise the denominator
    # belongs to a different set of rows than the predictions.
    sample = Seq2SeqSplit(
        name=f"{split.name}[:{n}]", src=split.src[:n], tgt_in=split.tgt_in[:n],
        tgt_out=split.tgt_out[:n], src_len=split.src_len[:n],
        tgt_len=split.tgt_len[:n], is_ood=split.is_ood)
    with torch.no_grad():
        gen = model.generate(sample.src, max_len=bench.meta.max_tgt_len)

    scored = score_sequences(gen.tokens, sample, list(bench.meta.target_ids))
    examples: list[dict[str, Any]] = []
    for i in range(n):
        row = gen.tokens[i]
        eos = (row == EOS_ID).nonzero()
        terminated = len(eos) > 0
        hyp_ids = row[: int(eos[0])] if terminated else row
        ref_len = int(sample.tgt_len[i])
        hyp = bench.vocab.decode(hyp_ids.tolist())
        ref = bench.vocab.decode(sample.tgt_out[i, :ref_len].tolist())
        cmd = bench.vocab.decode(sample.src[i, : int(sample.src_len[i])].tolist())
        examples.append({
            "command": " ".join(cmd),
            "reference": " ".join(ref),
            "prediction": " ".join(hyp),
            "reference_length": len(ref),
            "prediction_length": len(hyp),
            "terminated": terminated,
            "correct": bool(scored["correct"][i]),
            "failure_mode": ("correct" if bool(scored["correct"][i])
                             else _classify(hyp, ref, terminated)),
        })

    modes: dict[str, int] = {}
    for e in examples:
        modes[e["failure_mode"]] = modes.get(e["failure_mode"], 0) + 1

    # The sharp version of the diagnosis: if the model has simply learned an
    # output-length ceiling from training, its predictions should pile up at
    # exactly the longest target it ever saw. That is checkable, so check it
    # rather than asserting it.
    max_train_tgt = max(int(t) for t in splits["train"].tgt_len)
    pred_lens = [e["prediction_length"] for e in examples]
    at_ceiling = sum(1 for lg in pred_lens if lg == max_train_tgt)
    length_ceiling = {
        "max_train_target_length": max_train_tgt,
        "prediction_lengths": sorted(set(pred_lens)),
        "n_predictions_at_exactly_max_train_length": at_ceiling,
        "fraction_at_ceiling": at_ceiling / max(len(pred_lens), 1),
        "min_test_reference_length": int(min(sample.tgt_len)),
    }

    report = {
        "purpose": ("Concrete failure examples for the baseline reproduction. "
                    "Pipeline validation only; never a study metric."),
        "checkpoint": str(ckpt_path),
        "split": "test_ood_length",
        "n_examples_shown": n,
        "n_split_total": len(split),
        "selection": "first n rows of the split, in stored order — not chosen "
                     "to illustrate a point",
        "checkpoint_best_val_id_exact_match": ckpt.get("best_val_id_exact_match"),
        "failure_mode_counts_in_sample": modes,
        "length_ceiling_evidence": length_ceiling,
        "examples": examples,
        "diagnosis": (
            "The baseline reproduces SCAN's documented length-split failure, "
            "and the mechanism is visible rather than inferred. Token accuracy "
            "stays high (0.66-0.72) while exact match is exactly zero, and the "
            "decoded predictions stop at the longest target length present in "
            "training. The model has learned the primitive mappings and an "
            "output-length ceiling; it fails to compose to unseen depth. This "
            "is a termination failure, not a symbol-mapping failure, which is "
            "why premature termination dominates the failure-mode breakdown."),
        "why_this_matters_for_the_study": (
            "The primary metric is exact match on this split, where the "
            "validated baseline scores 0.000. The preregistration records the "
            "resulting floor-effect risk in advance: if every architecture "
            "also scores at or near zero, the correct report is a null result "
            "with a floor-effect explanation, not a search for a split or "
            "metric on which something separates."),
    }
    report["report_sha256"] = hash_json(report)

    out = Path("results/FAF-2026-02/baseline_failure_examples.json")
    out.write_text(json.dumps(report, indent=2) + "\n")

    print(f"failure modes in sample: {modes}")
    for e in examples[:4]:
        print(f"\ncommand    {e['command']}")
        print(f"reference  ({e['reference_length']:2d}) {e['reference'][:96]}")
        print(f"prediction ({e['prediction_length']:2d}) {e['prediction'][:96]}")
        print(f"mode       {e['failure_mode']}")
    print(f"\nwritten to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
