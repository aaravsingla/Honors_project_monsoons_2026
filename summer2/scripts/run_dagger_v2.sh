#!/bin/bash
# Visual DAgger v2 (equal budget), its demos-only control, and BC + random-shift baseline. 3 seeds each.
cd "$(dirname "$0")/.." && source .venv/bin/activate
mkdir -p runs/visual_dagger_v2/_logs
for s in 42 43 44; do
  nohup python -u -m scripts.visual_dagger_v2 --seed $s --mode dagger  > runs/visual_dagger_v2/_logs/dagger_s$s.log 2>&1 &
  nohup python -u -m scripts.visual_dagger_v2 --seed $s --mode control > runs/visual_dagger_v2/_logs/control_s$s.log 2>&1 &
  nohup python -u -m scripts.train_bc --run-name bc_shift_s$s --seed $s --augment-shift > runs/visual_dagger_v2/_logs/bc_shift_s$s.log 2>&1 &
done
wait
