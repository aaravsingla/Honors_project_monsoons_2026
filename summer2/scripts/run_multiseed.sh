#!/usr/bin/env bash
# Multi-seed final training queue.
#
# Runs, strictly sequentially (each stage depends on the previous one for the
# matching seed, and they share one GPU):
#   1. Visual BC at seeds 42/43/44                    -> runs/bc_s{42,43,44}
#   2. BC-regularized PPO-GAIL at seeds 42/43/44,     -> runs/gail_final_s{42,43,44}
#      each warm-started from the BC checkpoint of the SAME seed, with disjoint
#      rollout scene bands so seeds differ in both initialisation and scenes.
#   3. A bc_coef=0.25 ablation at seed 42             -> runs/gail_ablate_bccoef025_s42
#      to test whether the heavy BC anchor (bc_coef=2.0) is what pinned the
#      discriminator at chance level (disc_loss == ln4 == 1.386 for every
#      iteration of every earlier run).
#
# Logs: runs/_logs/<stage>.log   Progress marker: runs/_logs/QUEUE_STATUS
set -u  # deliberately NOT -e: one failed stage should not kill the whole queue

cd "$(dirname "$0")/.." || exit 1
source .venv/bin/activate

LOGDIR="runs/_logs"
mkdir -p "$LOGDIR"
STATUS="$LOGDIR/QUEUE_STATUS"
: > "$STATUS"

note() {
  echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*" | tee -a "$STATUS"
}

note "QUEUE START"

# ---------- Stage 1: visual BC, three seeds ----------
for SEED in 42 43 44; do
  RUN="bc_s${SEED}"
  if [ -f "runs/${RUN}/checkpoint_best.pt" ]; then
    note "SKIP  ${RUN} (checkpoint already exists)"
    continue
  fi
  note "START ${RUN}"
  python -m scripts.train_bc \
    --config configs/bc.yaml \
    --epochs 40 \
    --seed "${SEED}" \
    --run-name "${RUN}" \
    > "${LOGDIR}/${RUN}.log" 2>&1
  if [ $? -eq 0 ]; then note "DONE  ${RUN}"; else note "FAIL  ${RUN} (see ${LOGDIR}/${RUN}.log)"; fi
done

# ---------- Stage 2: BC-regularized PPO-GAIL, three seeds ----------
# Rollout scene bands are disjoint and each has >1000 seeds of room
# (80 iters x 1024 steps / ~85 steps per episode ~= 960 episodes).
set -- "42:20000" "43:22000" "44:24000"
for PAIR in "$@"; do
  SEED="${PAIR%%:*}"
  BAND="${PAIR##*:}"
  RUN="gail_final_s${SEED}"
  BC_CKPT="runs/bc_s${SEED}/checkpoint_best.pt"
  if [ ! -f "${BC_CKPT}" ]; then
    note "SKIP  ${RUN} (missing ${BC_CKPT})"
    continue
  fi
  if [ -f "runs/${RUN}/checkpoint_best.pt" ]; then
    note "SKIP  ${RUN} (checkpoint already exists)"
    continue
  fi
  note "START ${RUN} (seed=${SEED}, rollout band=${BAND})"
  python -m scripts.train_gail \
    --config configs/gail_ppo_final.yaml \
    --seed "${SEED}" \
    --train-seed-start "${BAND}" \
    --bc-checkpoint "${BC_CKPT}" \
    --run-name "${RUN}" \
    > "${LOGDIR}/${RUN}.log" 2>&1
  if [ $? -eq 0 ]; then note "DONE  ${RUN}"; else note "FAIL  ${RUN} (see ${LOGDIR}/${RUN}.log)"; fi
done

# ---------- Stage 3: discriminator ablation ----------
RUN="gail_ablate_bccoef025_s42"
BC_CKPT="runs/bc_s42/checkpoint_best.pt"
if [ -f "${BC_CKPT}" ] && [ ! -f "runs/${RUN}/checkpoint_best.pt" ]; then
  note "START ${RUN} (bc_coef=0.25)"
  python -m scripts.train_gail \
    --config configs/gail_ppo_final.yaml \
    --seed 42 \
    --train-seed-start 26000 \
    --bc-coef 0.25 \
    --bc-checkpoint "${BC_CKPT}" \
    --run-name "${RUN}" \
    > "${LOGDIR}/${RUN}.log" 2>&1
  if [ $? -eq 0 ]; then note "DONE  ${RUN}"; else note "FAIL  ${RUN} (see ${LOGDIR}/${RUN}.log)"; fi
else
  note "SKIP  ${RUN}"
fi

note "QUEUE COMPLETE"
