#!/usr/bin/env bash
# Run the study's stages in order for one shard, with a barrier between stages.
#
# Usage: scripts/run_stages.sh <shard> <n_shards> [stages...]
#
# The barrier matters scientifically, not just operationally: `main` selects
# each architecture's learning rate from the *complete* tuning stage, so a shard
# that raced ahead into `main` would be selecting from partial tuning data and
# would tune different architectures on different amounts of evidence.
#
# Each stage is resumable — `run_jobs` skips job keys already present in the
# output — so re-running this script after an interruption continues rather than
# duplicating or restarting.
set -uo pipefail

SHARD="${1:?shard index required}"
N_SHARDS="${2:?shard count required}"
shift 2
STAGES=("${@:-tune main replicate sweep}")
[ "$#" -eq 0 ] && STAGES=(tune main replicate sweep)

RESULTS="${RESULTS_DIR:-results}"
LOGS="${LOGS_DIR:-logs}"
mkdir -p "$RESULTS" "$LOGS"

# Expected job counts per stage, from StudyConfig. Used only for the barrier.
expected_for() {
  python3 - "$1" <<'PY'
import sys
from foundry.experiments.study import StudyConfig, make_jobs
cfg = StudyConfig()
stage = sys.argv[1]
if stage == "tune":
    n = len(make_jobs("tune", cfg))
else:
    # make_jobs for later stages needs a selection; count structurally instead.
    from foundry.experiments.study import REPLICATION_SUBSET
    from foundry.archspec.library import build_study_specs, principle_sweep_specs
    from foundry.benchmarks.nested_reduction import NestedReduction
    specs, _ = build_study_specs(NestedReduction(max_seq_len=cfg.max_seq_len).meta)
    if stage == "main":
        n = len(specs) * len(cfg.seeds)
    elif stage == "replicate":
        n = len(REPLICATION_SUBSET) * len(cfg.replication_seeds)
    else:
        n = len(principle_sweep_specs(list(cfg.sweep_steps))) * len(cfg.sweep_seeds)
print(n)
PY
}

count_stage() { cat "$RESULTS/$1"_*.jsonl 2>/dev/null | wc -l; }
workers_on() { ps -eo args | grep -c "[s]tudy --stage $1"; }

for STAGE in "${STAGES[@]}"; do
  EXPECTED="$(expected_for "$STAGE")"

  echo "[shard $SHARD] starting stage=$STAGE (expecting $EXPECTED runs total)"
  python3 -m foundry.experiments.study --stage "$STAGE" \
      --shard "$SHARD" --n-shards "$N_SHARDS" --threads 1 \
      2>&1 | tee -a "$LOGS/${STAGE}_${SHARD}.log"

  # Barrier: wait for every shard to finish this stage before the next one.
  # Bounded so a dead sibling shard cannot hang the pipeline forever.
  WAITED=0
  while [ "$(count_stage "$STAGE")" -lt "$EXPECTED" ]; do
    if [ "$(workers_on "$STAGE")" -eq 0 ]; then
      echo "[shard $SHARD] barrier: no workers left on $STAGE at" \
           "$(count_stage "$STAGE")/$EXPECTED — proceeding with what exists"
      break
    fi
    if [ "$WAITED" -ge 5400 ]; then
      echo "[shard $SHARD] barrier: timed out on $STAGE at" \
           "$(count_stage "$STAGE")/$EXPECTED — proceeding"
      break
    fi
    sleep 30
    WAITED=$((WAITED + 30))
  done
  echo "[shard $SHARD] stage=$STAGE settled at $(count_stage "$STAGE")/$EXPECTED"
done

echo "[shard $SHARD] all stages done"
