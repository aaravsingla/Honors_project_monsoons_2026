#!/bin/bash
# Fixed-recipe visual GAIL (BUILD_LOG Part E): 3 seeds + a random-reward control, run in parallel.
cd "$(dirname "$0")/.."
mkdir -p runs/_logs
run() { name=$1; seed=$2; band=$3; shift 3
  .venv/bin/python -m scripts.train_gail --config configs/gail_ppo_fixed.yaml --run-name $name \
    --bc-checkpoint runs/bc_s$seed/checkpoint_best.pt --seed $seed --train-seed-start $band "$@" > runs/_logs/$name.log 2>&1; }
run gail_fixed_s42 42 20000 &
run gail_fixed_s43 43 22000 &
run gail_fixed_s44 44 24000 &
run gail_fixed_randomreward_s42 42 20000 --set reward_type=random &
wait
