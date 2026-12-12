#!/usr/bin/env bash
# Train every IL method at seeds 0/1/2 in parallel (one CPU thread each).
# Usage: bash scripts/il_run_all.sh [runs_root] [extra il_train args...]
set -u
ROOT=${1:-runs/il}; shift || true
mkdir -p "$ROOT/_logs"
for method in bc dagger gail airl; do
  for seed in 0 1 2; do
    .venv/bin/python -m scripts.il_train --method "$method" --seed "$seed" --runs-root "$ROOT" "$@" \
      > "$ROOT/_logs/${method}_s${seed}.log" 2>&1 &
  done
done
wait
echo "all IL runs finished"
