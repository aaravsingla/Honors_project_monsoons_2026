#!/bin/bash
# usage: scripts/run.sh <runs-subdir> <run-name> <method> <seed> [--ndemos N] [--override k=v ...]
cd "$(dirname "$0")/.."
sub=$1; name=$2; method=$3; seed=$4; shift 4
mkdir -p runs/$sub logs/$sub
.venv/bin/python -m scripts.train_fixed --method $method --seed $seed --runs-root runs/$sub --run-name $name "$@" > logs/$sub/$name.log 2>&1
