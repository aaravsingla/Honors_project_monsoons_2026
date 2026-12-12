"""BC diagnostic test 2: can BC overfit a tiny set, and does BC solve its own training scenes?

Part A (tiny sets). Train BC (the same architecture, loss and optimiser as the real runs)
on the first 1, 5 and 20 demonstrations only, with a fixed budget of gradient steps and
no validation split, then roll it out on exactly those scenes. A correct pipeline with
enough capacity should come close to 100 %.

Part B (full model, training scenes). Roll out the real BC checkpoints (lidar
runs/il/bc_s{0,1,2}, visual runs/bc_s{42,43,44}) on their own training scenes.

  python -m scripts.diagnose_overfit                 # writes runs/diagnostics/overfit.json
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.benchmark import load_bc_policy
from scripts.il_train import load_il_policy
from src.dataset import read_manifest
from src.evaluate import rollout_episode
from src.env import NavEnv
from src.il import MLPPolicy, evaluate, torch_policy
from src.models import VisualBCPolicy

OUT = Path("runs/diagnostics")
SIZES = (1, 5, 20)
LIDAR_STEPS, VISUAL_STEPS = 4000, 3000


def _fit(model, X, Y, steps, lr, batch, seed, weight_decay=0.0):
    torch.manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay) if weight_decay else torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    model.train()
    for _ in range(steps):
        idx = torch.randint(0, len(X), (min(batch, len(X)),), generator=g)
        loss = nn.functional.mse_loss(model(X[idx]), Y[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        total = sum(nn.functional.mse_loss(model(X[i:i + 512]), Y[i:i + 512], reduction="sum").item()
                    for i in range(0, len(X), 512))
    return total / Y.numel()  # same per-element MSE as training


def lidar_tiny() -> list[dict]:
    manifest = json.loads(Path("data/il/manifest.json").read_text())
    data = np.load("data/il/train.npz")
    seeds_all, n_obs = manifest["train"]["seeds"], manifest["task"]["num_obstacles_train"]
    rows = []
    for n in SIZES:
        mask = data["episode"] < n
        X, Y = torch.from_numpy(data["obs"][mask]), torch.from_numpy(data["act"][mask])
        for seed in (0, 1, 2):
            torch.manual_seed(seed)
            model = MLPPolicy(X.shape[1], 2, 256)
            mse = _fit(model, X, Y, LIDAR_STEPS, 1e-3, 256, seed)
            outs, rate = evaluate(torch_policy(model), seeds_all[:n], n_obs)
            rows.append({"task": "lidar", "demos": n, "pairs": int(mask.sum()), "seed": seed, "train_mse": mse,
                         "success": rate, "outcomes": [o.outcome for o in outs]})
            print(rows[-1]["task"], n, seed, f"mse={mse:.5f}", f"success={rate:.2f}", flush=True)
    return rows


def visual_tiny(device) -> list[dict]:
    meta, records = read_manifest("data/expert_train")
    rows = []
    for n in SIZES:
        obs, act = [], []
        for rec in records[:n]:
            ep = np.load(Path("data/expert_train") / rec.file)
            obs.append(ep["observations"]), act.append(ep["actions"])
        X = torch.from_numpy(np.concatenate(obs)).permute(0, 3, 1, 2).float().div(255.0).to(device)
        Y = torch.from_numpy(np.concatenate(act)).float().to(device)
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            model = VisualBCPolicy(image_channels=3, action_dim=2, action_scale=1.0, feature_dim=256).to(device)
            start = time.time()
            mse = _fit(model, X, Y, VISUAL_STEPS, 3e-4, 64, seed, weight_decay=1e-5)

            def policy(o, model=model):
                with torch.no_grad():
                    return model.act(torch.from_numpy(o.copy()).permute(2, 0, 1).float().div(255.0)[None].to(device))[0].cpu().numpy()

            env = NavEnv()
            outs = [rollout_episode(env, policy, seed=r.seed, num_obstacles=meta["num_obstacles"], episode=i).outcome
                    for i, r in enumerate(records[:n])]
            rate = outs.count("success") / n
            rows.append({"task": "visual", "demos": n, "pairs": len(X), "seed": seed, "train_mse": mse, "success": rate,
                         "outcomes": outs, "train_seconds": round(time.time() - start, 1)})
            print("visual", n, seed, f"mse={mse:.5f}", f"success={rate:.2f}", flush=True)
    return rows


def full_on_train(device) -> list[dict]:
    rows = []
    manifest = json.loads(Path("data/il/manifest.json").read_text())
    for seed in (0, 1, 2):
        outs, rate = evaluate(load_il_policy(Path(f"runs/il/bc_s{seed}/checkpoint_best.pt")), manifest["train"]["seeds"],
                              manifest["task"]["num_obstacles_train"])
        counts = {k: sum(o.outcome == k for o in outs) for k in ("success", "collision", "timeout")}
        rows.append({"task": "lidar", "checkpoint": f"runs/il/bc_s{seed}", "scenes": "200 training scenes", "success": rate, **counts})
        print(rows[-1], flush=True)
    meta, records = read_manifest("data/expert_train")
    for seed in (42, 43, 44):
        policy = load_bc_policy(Path(f"runs/bc_s{seed}/checkpoint_best.pt"), device)
        env = NavEnv()
        outs = [rollout_episode(env, policy, seed=r.seed, num_obstacles=meta["num_obstacles"], episode=i).outcome
                for i, r in enumerate(records)]
        counts = {k: outs.count(k) for k in ("success", "collision", "timeout")}
        rows.append({"task": "visual", "checkpoint": f"runs/bc_s{seed}", "scenes": "250 training scenes",
                     "success": counts["success"] / len(outs), **counts})
        print(rows[-1], flush=True)
    return rows


def main() -> None:
    torch.set_num_threads(4)
    device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    result = {"settings": {"lidar_steps": LIDAR_STEPS, "visual_steps": VISUAL_STEPS, "device": str(device)},
              "tiny": lidar_tiny() + visual_tiny(device), "full_model_on_training_scenes": full_on_train(device)}
    (OUT / "overfit.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
