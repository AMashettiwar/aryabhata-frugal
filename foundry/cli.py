"""Command-line entry point.

    python -m foundry.cli principles list
    python -m foundry.cli principles blind
    python -m foundry.cli principles reveal SCHEMA-D74F38
    python -m foundry.cli principles seal docs/PREREGISTRATION.md
    python -m foundry.cli specs                       # the study's architectures
    python -m foundry.cli budget                      # measured params and FLOPs
    python -m foundry.cli run --stage main --shard 0 --n-shards 4
    python -m foundry.cli analyse
    python -m foundry.cli repro out/repro_package
"""
from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from pathlib import Path


def _principles(args: argparse.Namespace) -> int:
    from foundry.principles.registry import PrincipleRegistry, SealError

    reg = PrincipleRegistry.load()
    if args.action == "list":
        print(f"{'id':8} {'status':14} {'confidence':12} name")
        for p in reg:
            print(f"{p.principle_id:8} {p.review_status.value:14} "
                  f"{p.confidence.value:12} {p.neutral_name}")
        print(f"\n{len(reg)} records, {len(reg.approved())} approved")
    elif args.action == "blind":
        # What the Architecture Team sees. No provenance, by construction.
        print(json.dumps(reg.blind_view(), indent=2))
    elif args.action == "show":
        print(json.dumps(reg.get(args.arg).to_dict(), indent=2, ensure_ascii=False))
    elif args.action == "reveal":
        try:
            p = reg.reveal(args.arg)
        except SealError as exc:
            print(f"refused: {exc}", file=sys.stderr)
            return 2
        print(f"{args.arg} -> {p.principle_id}  {p.neutral_name}")
        print(f"  work      : {p.provenance.work_title}")
        print(f"  passage   : {p.provenance.passage_ref}")
        print(f"  tradition : {p.provenance.tradition}")
        print(f"  edition   : {p.provenance.edition}")
        print(f"  confidence: {p.confidence.value}")
        print(f"  reading   : {p.scholarly_interpretation.summary}")
        print(f"  held by   : {p.scholarly_interpretation.held_by}")
        for alt in p.alternative_interpretations:
            print(f"  alternative: {alt.summary}  [{alt.held_by}]")
    elif args.action == "seal":
        seal = reg.seal(args.arg or "docs/PREREGISTRATION.md")
        print(json.dumps(seal.to_dict(), indent=2))
    elif args.action == "check":
        report = reg.check_seal()
        print(json.dumps(report, indent=2))
        return 0 if report["valid"] else 1
    return 0


def _specs(args: argparse.Namespace) -> int:
    import foundry.models  # noqa: F401
    from foundry.archspec.library import build_study_specs
    from foundry.benchmarks.nested_reduction import NestedReduction

    specs, _report = build_study_specs(NestedReduction(max_seq_len=40).meta)
    if args.json:
        print(json.dumps({k: v.to_dict() for k, v in specs.items()}, indent=2))
        return 0
    print(f"{'name':38} {'role':26} {'principles':22} controls_for")
    for name, s in specs.items():
        print(f"{name:38} {s.role.value:26} "
              f"{','.join(s.principle_ids) or '-':22} {s.controls_for or '-'}")
    return 0


def _budget(args: argparse.Namespace) -> int:  # noqa: ARG001
    import torch

    import foundry.models  # noqa: F401
    from foundry.archspec.compiler import compile_spec
    from foundry.archspec.estimator import count_parameters, measure_flops
    from foundry.archspec.library import build_study_specs
    from foundry.benchmarks.nested_reduction import NestedReduction

    task = NestedReduction(max_seq_len=40).meta
    specs, report = build_study_specs(task)
    tp = report["target_params"]
    tf = report["target_train_flops_per_step"]
    x = torch.randint(2, task.vocab_size, (32, task.max_seq_len))
    x[:, 0] = task.cls_id
    print(f"proposal: {tp:,} params, {tf/1e9:.2f} GFLOP per training step\n")
    print(f"{'name':38} {'params':>10} {'x':>6} {'GFLOP/step':>11} {'x':>6}")
    for name, s in specs.items():
        m = compile_spec(s, task)
        p = count_parameters(m)
        f = measure_flops(m, lambda mm: mm(x).logits.float().pow(2).mean(), True)
        print(f"{name:38} {p:>10,} {p/tp:>6.2f} {f/1e9:>11.2f} {f/tf:>6.2f}")
    if report["unmatched_within_tolerance"]:
        print(f"\noutside 5% tolerance (all in the baseline's favour): "
              f"{report['unmatched_within_tolerance']}")
    return 0


def _run(args: argparse.Namespace) -> int:
    from foundry.experiments.study import main as study_main

    return study_main(["--stage", args.stage, "--shard", str(args.shard),
                       "--n-shards", str(args.n_shards),
                       "--threads", str(args.threads), "--out", str(args.out)])


def _analyse(args: argparse.Namespace) -> int:
    from foundry.experiments.analyse import main as analyse_main

    return analyse_main(["--results", str(args.results), "--out", str(args.out)])


def _repro(args: argparse.Namespace) -> int:
    from foundry.repro.package import export_package

    manifest = export_package(args.out)
    print(f"reproducibility package -> {args.out}")
    print(f"  commit {manifest.source_commit[:12]}"
          f"{' (dirty)' if manifest.source_dirty else ''}")
    print(f"  runs   {manifest.run_counts}")
    print(f"  failed {len(manifest.failed_runs)}")
    print(f"  seal   {'ok' if manifest.seal_report.get('valid') else 'BROKEN'}")
    print(f"  files  {len(manifest.file_hashes)}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="foundry", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("principles", help="registry, blind view, seal, reveal")
    p.add_argument("action",
                   choices=["list", "blind", "show", "reveal", "seal", "check"])
    p.add_argument("arg", nargs="?")
    p.set_defaults(fn=_principles)

    p = sub.add_parser("specs", help="the study's architecture set")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=_specs)

    p = sub.add_parser("budget", help="measured parameters and FLOPs per spec")
    p.set_defaults(fn=_budget)

    p = sub.add_parser("run", help="execute a study stage")
    p.add_argument("--stage", required=True,
                   choices=["tune", "main", "replicate", "sweep"])
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--n-shards", type=int, default=1)
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--out", type=Path, default=Path("results"))
    p.set_defaults(fn=_run)

    p = sub.add_parser("analyse", help="apply the preregistered analysis")
    p.add_argument("--results", type=Path, default=Path("results"))
    p.add_argument("--out", type=Path, default=Path("results/analysis.json"))
    p.set_defaults(fn=_analyse)

    p = sub.add_parser("repro", help="export a reproducibility package")
    p.add_argument("out", type=Path, nargs="?", default=Path("out/repro_package"))
    p.set_defaults(fn=_repro)

    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
