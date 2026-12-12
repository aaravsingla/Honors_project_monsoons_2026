"""Fast visual DAgger (fine-tuned, 3 rounds x 250 learner rollouts).

Start: the best existing visual BC, runs/visual_scaling/n1000_s{seed} (1000 demos, margin
0.05, 64.5 % on dev). Chosen over the 250-demo BC to maximise final accuracy within a
1.5 h budget.
Each round:
  1. roll out the current policy (CPU) on 250 new scenes, seeds 30000 + 1000*(seed-42) +
     250*round + i (a new band, disjoint from demos 1000+, sweep 7000+, GAIL 20000-27999,
     dev 40000+ and test 60000+);
  2. the default VO expert (margin 0.05, the same teacher as the demos) labels every visited
     state;
  3. add the labelled episodes to the aggregate (demos + all earlier rollouts);
  4. fine-tune from the previous checkpoint for 10 epochs on the whole aggregate, with the
     bc.yaml settings (AdamW lr 3e-4, wd 1e-5, batch 64, grad clip 1.0, 20 % episode-level
     validation split, split_seed 2026, best-validation checkpoint), on MPS;
  5. evaluate on the 200 expert_dev200 scenes. The locked test set is never touched.
Note: DAgger fine-tunes; the BC baselines were trained from scratch.

  python -m scripts.visual_dagger run --seed 42      # one process per seed
  python -m scripts.visual_dagger summarise
  python -m scripts.visual_dagger control --seed 42  # fine-tune-only control (demos only)
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from scripts.benchmark import load_bc_policy
from scripts.train_bc import choose_device, mean_loss
from src.config import load_yaml
from src.dataset import EpisodeRecord, VisualEpisodeDataset, read_manifest, split_records_by_episode, write_manifest
from src.env import NavEnv
from src.evaluate import evaluate_policy
from src.expert import VelocityObstacleExpert
from src.models import VisualBCPolicy
from src.utils import set_global_seed

START = "runs/visual_scaling/n1000_s{seed}"
DEMOS = Path("data/expert_scaling1000")
ROUNDS, ROLLOUTS, EPOCHS = 3, 250, 10
RUNS = Path("runs/visual_dagger")
DATA = Path("data")
OUT = Path("runs/diagnostics/visual_dagger")
TIME_LIMIT_MIN = 60  # do not start a new round after this many minutes (1.5 h budget)


def rollout(policy, env: NavEnv, expert: VelocityObstacleExpert, seed: int):
    obs, _ = env.reset(seed=seed, num_obstacles=5)
    observations, labels, trajectory = [], [], [env.robot_pos.copy()]
    while True:
        observations.append(obs)
        labels.append(expert.act(env).copy())
        obs, _, term, trunc, info = env.step(env.clip_action(np.asarray(policy(obs), dtype=np.float32)))
        trajectory.append(env.robot_pos.copy())
        if term or trunc:
            return {"observations": np.stack(observations).astype(np.uint8), "actions": np.stack(labels).astype(np.float32),
                    "trajectory": np.stack(trajectory).astype(np.float32),
                    "obstacle_positions": np.asarray(env.obstacles, np.float32), "outcome": str(info["outcome"]),
                    "steps": int(info["steps"])}


def fine_tune(ckpt: Path, root: Path, records: list[EpisodeRecord], out_dir: Path, seed: int, device) -> dict:
    cfg = load_yaml("configs/bc.yaml")
    tr, data = cfg["training"], cfg["data"]
    set_global_seed(seed)
    train_recs, val_recs = split_records_by_episode(records, validation_fraction=float(data["validation_fraction"]),
                                                    seed=int(data["split_seed"]))
    train_ds, val_ds = VisualEpisodeDataset(root, train_recs), VisualEpisodeDataset(root, val_recs)
    train_loader = DataLoader(train_ds, batch_size=int(tr["batch_size"]), shuffle=True,
                              generator=torch.Generator().manual_seed(seed))
    val_loader = DataLoader(val_ds, batch_size=int(tr["batch_size"]))
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    model = VisualBCPolicy(**checkpoint["model_config"]).to(device)
    model.load_state_dict(checkpoint["state_dict"])
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr["learning_rate"]), weight_decay=float(tr["weight_decay"]))
    crit = nn.MSELoss()
    best, log = mean_loss(model, val_loader, crit, device), []
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({**checkpoint, "epoch": 0}, out_dir / "checkpoint_best.pt")  # epoch 0 = previous policy
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total = n = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = crit(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
            total += float(loss.item()) * len(x)
            n += len(x)
        val = mean_loss(model, val_loader, crit, device)
        log.append({"epoch": epoch, "train_mse": total / n, "validation_mse": val})
        print(f"  epoch {epoch} train {total / n:.5f} val {val:.5f}", flush=True)
        torch.save({"state_dict": model.state_dict(), "model_config": checkpoint["model_config"], "epoch": epoch},
                   out_dir / "checkpoint_last.pt")
        if val < best:
            best = val
            torch.save({"state_dict": model.state_dict(), "model_config": checkpoint["model_config"], "epoch": epoch},
                       out_dir / "checkpoint_best.pt")
    return {"train_frames": len(train_ds), "validation_frames": len(val_ds), "best_validation_mse": best,
            "best_epoch": int(torch.load(out_dir / "checkpoint_best.pt", weights_only=False)["epoch"]), "epochs": log}


def run(seed: int) -> None:
    t0 = time.time()
    torch.set_num_threads(3)
    device = choose_device("auto")
    dev_meta, dev_recs = read_manifest("data/expert_dev200")
    dev_seeds = [r.seed for r in dev_recs]
    root = DATA / f"visual_dagger_s{seed}"
    (root / "episodes").mkdir(parents=True, exist_ok=True)
    _, demo_recs = read_manifest(DEMOS)
    records = [EpisodeRecord(r.episode_id, r.seed, r.outcome, r.steps, f"../{DEMOS.name}/{r.file}") for r in demo_recs]
    demo_frames = sum(r.steps for r in demo_recs)
    env, expert = NavEnv(), VelocityObstacleExpert()
    ckpt = Path(START.format(seed=seed)) / "checkpoint_best.pt"
    result = {"seed": seed, "start": str(ckpt), "demo_episodes": len(demo_recs), "demo_frames": demo_frames, "rounds": []}
    out_path = OUT / f"seed{seed}.json"
    OUT.mkdir(parents=True, exist_ok=True)
    for rnd in range(1, ROUNDS + 1):
        minutes = (time.time() - t0) / 60
        if minutes > TIME_LIMIT_MIN:
            print(f"time limit: stopping before round {rnd} ({minutes:.0f} min)", flush=True)
            result["stopped_early"] = f"before round {rnd} at {minutes:.0f} min"
            break
        policy = load_bc_policy(ckpt, torch.device("cpu"))
        outcomes, frames = {"success": 0, "collision": 0, "timeout": 0}, 0
        for i in range(ROLLOUTS):
            scene = 30000 + 1000 * (seed - 42) + ROLLOUTS * (rnd - 1) + i
            ep = rollout(policy, env, expert, scene)
            fname = f"episodes/r{rnd}_{i:03d}.npz"
            np.savez_compressed(root / fname, **{k: ep[k] for k in ("observations", "actions", "trajectory", "obstacle_positions")})
            records.append(EpisodeRecord(len(records), scene, ep["outcome"], ep["steps"], fname))
            outcomes[ep["outcome"]] += 1
            frames += ep["steps"]
        t_roll = time.time()
        print(f"[s{seed}] round {rnd}: rollouts {outcomes}, {frames} labelled frames ({(t_roll - t0) / 60:.1f} min)", flush=True)
        write_manifest(root, records, {"start": str(ckpt), "round": rnd, "expert_safety_margin": 0.05})
        out_dir = RUNS / f"s{seed}_r{rnd}"
        ft = fine_tune(ckpt, root, records, out_dir, seed, device)
        ckpt = out_dir / "checkpoint_best.pt"
        _, dev = evaluate_policy(load_bc_policy(ckpt, torch.device("cpu")), num_obstacles=int(dev_meta["num_obstacles"]), seeds=dev_seeds)
        prev = result["rounds"][-1] if result["rounds"] else {"total_episodes": len(demo_recs), "total_frames": demo_frames}
        result["rounds"].append({
            "round": rnd, "rollout_outcomes": outcomes, "rollout_success_rate": outcomes["success"] / ROLLOUTS,
            "labelled_frames": frames, "total_episodes": prev["total_episodes"] + ROLLOUTS,
            "total_frames": prev["total_frames"] + frames, "fine_tune": ft,
            "dev_success": dev["success_rate"], "dev_collision": dev["collision_rate"], "dev_timeout": dev["timeout_rate"],
            "minutes": (time.time() - t0) / 60})
        print(f"[s{seed}] round {rnd}: dev success {dev['success_rate']:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        out_path.write_text(json.dumps(result, indent=1) + "\n")
    out_path.write_text(json.dumps(result, indent=1) + "\n")


def control(seed: int) -> None:
    """Fine-tune-only control: BC-1000 fine-tuned for the same 10 epochs on the 1000 demos only
    (no learner states), same recipe and selection. Evaluates the selected and the last epoch."""
    torch.set_num_threads(3)
    device = choose_device("auto")
    dev_meta, dev_recs = read_manifest("data/expert_dev200")
    _, demo_recs = read_manifest(DEMOS)
    ckpt = Path(START.format(seed=seed)) / "checkpoint_best.pt"
    out_dir = RUNS / f"control_s{seed}"
    ft = fine_tune(ckpt, DEMOS, demo_recs, out_dir, seed, device)
    result = {"seed": seed, "start": str(ckpt), "fine_tune": ft}
    for which in ("best", "last"):
        _, dev = evaluate_policy(load_bc_policy(out_dir / f"checkpoint_{which}.pt", torch.device("cpu")),
                                 num_obstacles=int(dev_meta["num_obstacles"]), seeds=[r.seed for r in dev_recs])
        result[which] = {"dev_success": dev["success_rate"], "dev_collision": dev["collision_rate"],
                         "dev_timeout": dev["timeout_rate"]}
        print(f"[s{seed}] control {which}: dev success {dev['success_rate']:.3f}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"control_seed{seed}.json").write_text(json.dumps(result, indent=1) + "\n")


def summarise() -> None:
    res = [json.loads((OUT / f"seed{s}.json").read_text()) for s in (42, 43, 44)]
    summary = {}
    for rnd in range(1, ROUNDS + 1):
        rows = [r["rounds"][rnd - 1] for r in res if len(r["rounds"]) >= rnd]
        if not rows:
            continue
        summary[rnd] = {k: {"mean": float(np.mean([x[k] for x in rows])), "std": float(np.std([x[k] for x in rows])),
                            "per_seed": [x[k] for x in rows]}
                        for k in ("dev_success", "dev_collision", "dev_timeout", "rollout_success_rate", "labelled_frames",
                                  "total_episodes", "total_frames", "minutes")}
        summary[rnd]["best_epochs"] = [x["fine_tune"]["best_epoch"] for x in rows]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    print(json.dumps(summary, indent=1))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=("run", "control", "summarise"))
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    {"run": lambda: run(a.seed), "control": lambda: control(a.seed), "summarise": summarise}[a.action]()


if __name__ == "__main__":
    main()
