"""BC / DAgger baselines with a demo subset: a thin wrapper around scripts/il_train.py (unchanged copy).

  python -m scripts.train_baseline --ndemos 10 -- --method bc --seed 0 --config configs/il_original.yaml \
      --runs-root runs/baselines --run-name bc_n10_s0
"""
import sys

import numpy as np

import scripts.il_train as T

i = sys.argv.index("--ndemos")
NDEMOS = int(sys.argv[i + 1])
sys.argv = [sys.argv[0]] + [a for a in sys.argv[i + 2:] if a != "--"]
_orig = T.load_demos


def _subset(path):
    obs, act, ep = _orig(path)
    if NDEMOS:
        keep = np.isin(ep, np.unique(ep)[:NDEMOS])
        return obs[keep], act[keep], ep[keep]
    return obs, act, ep


T.load_demos = _subset
T.main()
