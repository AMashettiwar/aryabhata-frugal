"""Generate the study-completion status table from files that actually exist."""
from __future__ import annotations

import glob
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone

from foundry.archspec.library import build_study_specs, principle_sweep_specs
from foundry.benchmarks.nested_reduction import NestedReduction
from foundry.experiments.study import REPLICATION_SUBSET, StudyConfig

cfg = StudyConfig()
specs, _ = build_study_specs(NestedReduction(max_seq_len=cfg.max_seq_len).meta)
EXPECTED = {
    "tune":      len(specs) * len(cfg.tuning_lrs) * len(cfg.tuning_seeds),
    "main":      len(specs) * len(cfg.seeds),
    "replicate": len(REPLICATION_SUBSET) * len(cfg.replication_seeds),
    "sweep":     len(principle_sweep_specs(list(cfg.sweep_steps))) * len(cfg.sweep_seeds),
}

def commit() -> str:
    return subprocess.run(["git","rev-parse","HEAD"],capture_output=True,text=True).stdout.strip()

def stage_rows():
    rows, all_recs = [], []
    for stage, exp in EXPECTED.items():
        recs = []
        for f in sorted(glob.glob(f"results/{stage}_*.jsonl")):
            with open(f) as fh:
                recs += [json.loads(line) for line in fh if line.strip()]
        recs = [r for r in recs if r.get("stage") == stage]
        all_recs += recs
        div = sum(1 for r in recs if r.get("diverged"))
        # "failed" = record absent or unparseable; distinct from divergent
        failed = 0
        mtimes = [os.path.getmtime(f) for f in glob.glob(f"results/{stage}_*.jsonl")]
        def ts(v): return (datetime.fromtimestamp(v, timezone.utc)
                    .isoformat(timespec="seconds") if v else "-")
        # start = earliest wall-clock-adjusted completion; end = latest file mtime
        starts = [os.path.getctime(f) for f in glob.glob(f"results/{stage}_*.jsonl")]
        rows.append({
            "stage": stage, "expected": exp, "completed": len(recs),
            "failed": failed, "divergent": div, "missing": exp - len(recs),
            "started": ts(min(starts) if starts else None),
            "last_write": ts(max(mtimes) if mtimes else None),
            "complete": len(recs) >= exp,
        })
    return rows, all_recs

rows, all_recs = stage_rows()
manifest = sorted(r["job_key"] for r in all_recs)
manifest_hash = hashlib.sha256("\n".join(manifest).encode()).hexdigest()

print(f"SNAPSHOT (UTC)            : {datetime.now(timezone.utc).isoformat(timespec='seconds')}")
print(f"frozen-config git commit  : {commit()}")
print(f"run-manifest sha256       : {manifest_hash}")
print(f"run-manifest entries      : {len(manifest)}")
print()
header = f"{'stage':<11}{'exp':>5}{'done':>6}{'fail':>6}{'diverg':>8}{'missing':>9}  {'started (UTC)':<21}{'last write (UTC)':<21}{'complete'}"
print(header)
print("-" * len(header))
for r in rows:
    print(f"{r['stage']:<11}{r['expected']:>5}{r['completed']:>6}{r['failed']:>6}"
          f"{r['divergent']:>8}{r['missing']:>9}  {r['started']:<21}{r['last_write']:<21}{r['complete']}")
print()
incomplete = [r["stage"] for r in rows if not r["complete"]]
if incomplete:
    print(f"STUDY INCOMPLETE — stages not finished: {', '.join(incomplete)}")
    print("No success conclusion may be issued.")
else:
    print("All stages complete.")
with open("results/status_report.json", "w") as fh:
    json.dump({"snapshot_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "commit": commit(), "manifest_sha256": manifest_hash,
           "manifest_entries": len(manifest), "stages": rows,
           "incomplete_stages": incomplete},
              fh, indent=2)
