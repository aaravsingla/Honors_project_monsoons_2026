#!/bin/bash
# usage: run.sh name method seed overrides...
cd "$(dirname "$0")/../.."
name=$1; method=$2; seed=$3; shift 3
.venv/bin/python scripts/ail_probe/il_probe.py --method $method --seed $seed \
  --runs-root runs/ail_probe --run-name $name \
  --override adversarial.iterations=${ITERS:-200} "$@" > scripts/ail_probe/logs/$name.log 2>&1
