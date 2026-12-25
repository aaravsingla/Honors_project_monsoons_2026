"""Visual DAgger v2: the stronger, equal-budget version proposed in VISUAL_GAIL_DIAGNOSIS §4.

Differences from scripts/visual_dagger.py (test 7, the fast version):
  * start from the 250-demo BC used in every locked-test benchmark (runs/bc_s{seed}), so the
    total budget (250 demos + 6 x 125 learner rollouts = 1000 expert-labelled episodes) equals
    BC-1000 (runs/visual_scaling/n1000_s{seed});
  * learner states are weighted equally with demos: every batch is half demo frames, half
    learner frames (test 7 had 70-80 % demos);
  * random-shift (DrQ) augmentation, pad 4;
  * a fixed number of gradient steps per round, and checkpoint selection by CLOSED-LOOP success
    on the 200 dev scenes (validation MSE did not track success in test 7). The previous
    round's policy is a candidate too, so selection can keep it;
  * 6 rounds instead of 3.

Control (--mode control): identical pipeline, steps, augmentation and closed-loop selection, but
no learner data (every batch is demos). DAgger minus control = the value of on-policy labels.

Scene seeds for learner rollouts: 50000 + 1000*(seed-42) + 125*(round-1) + i (disjoint from
demos, sweep 7000+, GAIL 20000-27999, test-7 DAgger 30000-32999, dev 40000+, test 60000+).
The locked test set is never touched here; see scripts/benchmark_dagger.py.

  python -m scripts.visual_dagger_v2 --seed 42 --mode dagger
  python -m scripts.visual_dagger_v2 --seed 42 --mode control
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.benchmark import load_bc_policy
from scripts.train_bc import choose_device
from scripts.train_gail import random_shift
from scripts.visual_dagger import rollout
from src.dataset import read_manifest
from src.env import NavEnv
from src.evaluate import evaluate_policy
from src.expert import VelocityObstacleExpert
from src.models import VisualBCPolicy
from src.utils import set_global_seed

DEMOS = Path("data/expert_train")
START = "runs/bc_s{seed}/checkpoint_best.pt"
OUT = Path("runs/visual_dagger_v2")


def load_frames(root: Path, files: list[str]) -> tuple[np.ndarray, np.ndarray]:
    obs, act = [], []
    for f in files:
        with np.load(root / f) as ep:
            obs.append(ep["observations"])
            act.append(ep["actions"].astype(np.float32))
    return np.concatenate(obs), np.concatenate(act)


def to_batch(obs: np.ndarray, act: np.ndarray, idx: np.ndarray, device) -> tuple[torch.Tensor, torch.Tensor]:
    x = torch.from_numpy(obs[idx]).to(device).float().permute(0, 3, 1, 2) / 255.0
    return x, torch.from_numpy(act[idx]).to(device)


def dev_success(model: VisualBCPolicy, path: Path, dev_seeds, density) -> float:
    torch.save({"state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
                "model_config": model.model_config}, path)
    _, s = evaluate_policy(load_bc_policy(path, torch.device("cpu")), num_obstacles=density, seeds=dev_seeds)
    return float(s["success_rate"])


def run(seed: int, mode: str, rounds: int, rollouts: int, steps: int, eval_every: int, lr: float, batch: int) -> None:
    t0 = time.time()
    torch.set_num_threads(2)
    set_global_seed(seed)
    rng = np.random.default_rng(seed)
    device = choose_device("auto")
    out = OUT / f"{mode}_s{seed}"
    out.mkdir(parents=True, exist_ok=True)
    dev_meta, dev_recs = read_manifest("data/expert_dev200")
    dev_seeds, density = [r.seed for r in dev_recs], int(dev_meta["num_obstacles"])
    _, demo_recs = read_manifest(DEMOS)
    demo_obs, demo_act = load_frames(DEMOS, [r.file for r in demo_recs])
    learn_obs = np.zeros((0, *demo_obs.shape[1:]), np.uint8)
    learn_act = np.zeros((0, 2), np.float32)

    ckpt = torch.load(START.format(seed=seed), map_location="cpu", weights_only=False)
    model = VisualBCPolicy(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.model_config = ckpt["model_config"]
    cur = out / "current.pt"
    best_sr = dev_success(model, cur, dev_seeds, density)
    best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    env, expert = NavEnv(), VelocityObstacleExpert()
    log = {"seed": seed, "mode": mode, "start": START.format(seed=seed), "start_dev_success": best_sr,
           "demo_frames": int(len(demo_obs)), "config": dict(rounds=rounds, rollouts=rollouts, steps=steps,
           eval_every=eval_every, lr=lr, batch=batch, augment="random_shift pad 4"), "rounds": []}
    print(f"[{mode} s{seed}] start dev success {best_sr:.3f}, {len(demo_obs)} demo frames", flush=True)

    for rnd in range(1, rounds + 1):
        entry = {"round": rnd}
        if mode == "dagger":  # collect with the current selected policy, expert labels every state
            policy = load_bc_policy(cur, torch.device("cpu"))
            outcomes = {"success": 0, "collision": 0, "timeout": 0}
            new_obs, new_act = [], []
            for i in range(rollouts):
                ep = rollout(policy, env, expert, 50000 + 1000 * (seed - 42) + rollouts * (rnd - 1) + i)
                outcomes[ep["outcome"]] += 1
                new_obs.append(ep["observations"])
                new_act.append(ep["actions"])
            learn_obs = np.concatenate([learn_obs, *new_obs])
            learn_act = np.concatenate([learn_act, *new_act])
            entry.update(rollout_outcomes=outcomes, labelled_frames=int(sum(len(a) for a in new_act)))
        entry["learner_frames_total"] = int(len(learn_obs))

        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-5)
        candidates = [(0, best_sr)]  # step 0 = keep the previous policy
        model.train()
        for step in range(1, steps + 1):
            if len(learn_obs):
                h = batch // 2
                xd, yd = to_batch(demo_obs, demo_act, rng.integers(0, len(demo_obs), h), device)
                xl, yl = to_batch(learn_obs, learn_act, rng.integers(0, len(learn_obs), batch - h), device)
                x, y = torch.cat([xd, xl]), torch.cat([yd, yl])
            else:
                x, y = to_batch(demo_obs, demo_act, rng.integers(0, len(demo_obs), batch), device)
            loss = nn.functional.mse_loss(model(random_shift(x)), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if step % eval_every == 0:
                model.eval()
                sr = dev_success(model, cur, dev_seeds, density)
                model.train()
                candidates.append((step, sr))
                if sr > best_sr:
                    best_sr, best_state = sr, {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(best_state)
        model.eval()
        torch.save({"state_dict": {k: v.cpu() for k, v in best_state.items()}, "model_config": model.model_config,
                    "round": rnd}, out / f"round{rnd}.pt")
        dev_success(model, cur, dev_seeds, density)  # cur = selected policy for the next round
        entry.update(candidates=candidates, selected_step=max(candidates, key=lambda c: c[1])[0],
                     dev_success=best_sr, minutes=(time.time() - t0) / 60)
        log["rounds"].append(entry)
        print(f"[{mode} s{seed}] round {rnd}: {entry.get('rollout_outcomes', '')} candidates "
              f"{[(s, round(r, 3)) for s, r in candidates]} -> dev {best_sr:.3f} ({entry['minutes']:.1f} min)", flush=True)
        (out / "log.json").write_text(json.dumps(log, indent=1) + "\n")
    torch.save({"state_dict": {k: v.cpu() for k, v in best_state.items()}, "model_config": model.model_config},
               out / "checkpoint_best.pt")
    # unselected final iterate is not kept separately: selection includes the previous policy each round


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--mode", choices=("dagger", "control"), default="dagger")
    p.add_argument("--rounds", type=int, default=6)
    p.add_argument("--rollouts", type=int, default=125)
    p.add_argument("--steps", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=300)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--batch", type=int, default=64)
    a = p.parse_args()
    run(a.seed, a.mode, a.rounds, a.rollouts, a.steps, a.eval_every, a.lr, a.batch)


if __name__ == "__main__":
    main()
