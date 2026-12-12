"""BC diagnostic tests 3 (data scaling) and 4 (observation ceiling).

Test 3 (``--test scaling``): lidar BC trained on the first 25 / 50 / 100 / 200 / 400 / 800
demonstrations of data/il_scaling/train.npz (collected with ``il_collect --episodes 800``;
its first 200 demos are bit-identical to data/il/train.npz), 3 training seeds each, the
exact BC recipe of configs/il.yaml (100 epochs, 10 % episode-level validation split,
lowest-val-MSE checkpoint).

Test 4 (``--test ceiling``): BC with the same MLP and recipe but different observations of
the same 200 lidar demos (states re-created by replaying the saved actions, which test 1
showed is exact):
  lidar32     the standard 35-D lidar observation (reference)
  lidar128    128 rays instead of 32 (finer angular resolution, 131-D)
  privileged  exact geometry: goal vector and distance, then for every obstacle sorted by
              distance its relative position, radius and surface distance (3 + 4*8 = 35-D)
  expert_input  the expert's own input: absolute robot, goal and obstacles (x, y, r) in fixed
              index order (4 + 3*8 = 28-D); added after "privileged" scored below lidar, to
              check whether the sorted encoding (which jumps when two obstacles swap order) was the cause
and on the visual task: privileged BC (3 + 4*5 = 23-D) from the 250 visual demos vs the CNN
visual BC.

Evaluation never touches the locked test sets.
  lidar task: dev scenes (100, 410000+) + the 8-obstacle sweep scenes (100, 430000+) = 200
  visual task: data/expert_dev200 (200 scenes, 5 obstacles)

  python -m scripts.diagnose_scaling_ceiling --test scaling|ceiling
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from scripts.il_train import fit_policy
from src.dataset import read_manifest
from src.env import NavEnv
from src.il import torch_policy
from src.lidar import Lidar

OUT = Path("runs/diagnostics")
CFG = {"epochs": 100, "batch_size": 256, "learning_rate": 0.001}


def privileged(env: NavEnv) -> np.ndarray:
    W = env.config.world_size
    goal = (env.goal_pos - env.robot_pos) / W
    rel = env.obstacles[:, :2] - env.robot_pos
    dist = np.linalg.norm(rel, axis=1)
    order = np.argsort(dist - env.obstacles[:, 2])
    feats = [np.array([rel[i, 0] / W, rel[i, 1] / W, env.obstacles[i, 2], (dist[i] - env.obstacles[i, 2]) / W]) for i in order]
    return np.concatenate([goal, [np.linalg.norm(goal)], *feats]).astype(np.float32)


def expert_input(env: NavEnv) -> np.ndarray:
    """The expert's own input: absolute robot, goal and obstacle (x, y, r) in fixed index order."""
    W = env.config.world_size
    return np.concatenate([env.robot_pos / W, env.goal_pos / W, (env.obstacles / [W, W, 1.0]).ravel()]).astype(np.float32)


OBS = {"lidar32": Lidar(32).observe, "lidar128": Lidar(128).observe, "privileged": privileged, "expert_input": expert_input}


def scenes(task: str) -> list[tuple[int, int, bool]]:
    if task == "lidar":
        m = json.loads(Path("data/il/manifest.json").read_text())
        return [(s, 8, True) for s in m["dev"]["seeds"][:100]] + [(s, 8, True) for s in m["sweep"]["seeds"][:100]]
    meta, recs = read_manifest("data/expert_dev200")
    return [(r.seed, meta["num_obstacles"], False) for r in recs]


def rollout(act, obs_fn, scene_list) -> list[str]:
    env, out = NavEnv(render=False), []
    for seed, n, rnd in scene_list:
        env.reset(seed=seed, num_obstacles=n, random_endpoints=rnd)
        while True:
            _, _, term, trunc, info = env.step(env.clip_action(np.asarray(act(obs_fn(env)), dtype=np.float32)))
            if term or trunc:
                out.append(info["outcome"])
                break
    return out


def replay_obs(task: str, obs_fn) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Re-create every demo state by replaying the saved actions; return obs, act, episode."""
    env, O, A, E = NavEnv(render=False), [], [], []
    if task == "lidar":
        m = json.loads(Path("data/il/manifest.json").read_text())
        d = np.load("data/il/train.npz")
        eps = [(s, d["act"][d["episode"] == i], 8, True) for i, s in enumerate(m["train"]["seeds"])]
    else:
        meta, recs = read_manifest("data/expert_train")
        eps = [(r.seed, np.load(Path("data/expert_train") / r.file)["actions"], meta["num_obstacles"], False) for r in recs]
    for i, (seed, acts, n, rnd) in enumerate(eps):
        env.reset(seed=seed, num_obstacles=n, random_endpoints=rnd)
        for a in acts:
            O.append(obs_fn(env)), A.append(a), E.append(i)
            env.step(a)
    return np.array(O, np.float32), np.array(A, np.float32), np.array(E)


def train_eval(obs, act, ep, seed, obs_fn, scene_list) -> dict:
    rng = np.random.default_rng(seed)
    eps = np.unique(ep)
    val = np.isin(ep, rng.choice(eps, size=max(1, int(len(eps) * 0.1)), replace=False))
    model, val_mse = fit_policy(obs, act, CFG, 256, seed, val)
    outs = rollout(torch_policy(model), obs_fn, scene_list)
    return {"seed": seed, "val_mse": val_mse, "success": outs.count("success") / len(outs),
            "collision": outs.count("collision") / len(outs), "timeout": outs.count("timeout") / len(outs), "outcomes": outs}


def summary(rows: list[dict]) -> dict:
    s = [r["success"] for r in rows]
    return {"success_mean": float(np.mean(s)), "success_std": float(np.std(s)), "per_seed": s,
            "collision_mean": float(np.mean([r["collision"] for r in rows])),
            "timeout_mean": float(np.mean([r["timeout"] for r in rows]))}


def run_scaling() -> dict:
    d = np.load("data/il_scaling/train.npz")
    lidar_scenes = scenes("lidar")
    res = {}
    for n in (25, 50, 100, 200, 400, 800):
        mask = d["episode"] < n
        rows = [train_eval(d["obs"][mask], d["act"][mask], d["episode"][mask], seed, OBS["lidar32"], lidar_scenes) for seed in (0, 1, 2)]
        res[n] = {"pairs": int(mask.sum()), **summary(rows), "runs": rows}
        print("scaling", n, res[n]["per_seed"], flush=True)
    return res


def run_ceiling(names=("lidar32", "lidar128", "privileged"), visual=("privileged",), experts=True) -> dict:
    res = {}
    lidar_scenes, visual_scenes = scenes("lidar"), scenes("visual")
    for name in names:
        obs, act, ep = replay_obs("lidar", OBS[name])
        rows = [train_eval(obs, act, ep, seed, OBS[name], lidar_scenes) for seed in (0, 1, 2)]
        res[f"lidar_task/{name}"] = {"obs_dim": int(obs.shape[1]), **summary(rows), "runs": rows}
        print("ceiling lidar", name, res[f"lidar_task/{name}"]["per_seed"], flush=True)
    for name in visual:
        obs, act, ep = replay_obs("visual", OBS[name])
        rows = [train_eval(obs, act, ep, seed, OBS[name], visual_scenes) for seed in (42, 43, 44)]
        res[f"visual_task/{name}"] = {"obs_dim": int(obs.shape[1]), **summary(rows), "runs": rows}
        print("ceiling visual", name, res[f"visual_task/{name}"]["per_seed"], flush=True)
    if not experts:
        return res
    # experts on the same scenes, for reference
    from src.expert import VelocityObstacleExpert
    expert = VelocityObstacleExpert()
    for task, sl in (("lidar_task", lidar_scenes), ("visual_task", visual_scenes)):
        env, outs = NavEnv(render=False), []
        for seed, n, rnd in sl:
            env.reset(seed=seed, num_obstacles=n, random_endpoints=rnd)
            while True:
                _, _, term, trunc, info = env.step(env.clip_action(expert.act(env)))
                if term or trunc:
                    outs.append(info["outcome"])
                    break
        res[f"{task}/expert"] = {"success_mean": outs.count("success") / len(outs)}
    return res


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", choices=("scaling", "ceiling", "ceiling_expert_input"), required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    OUT.mkdir(parents=True, exist_ok=True)
    if args.test == "scaling":
        res = run_scaling()
    elif args.test == "ceiling":
        res = run_ceiling()
    else:
        res = run_ceiling(("expert_input",), ("expert_input",), experts=False)
    (OUT / f"{args.test}.json").write_text(json.dumps(res, indent=1, default=str) + "\n")
    print(json.dumps({k: {kk: v for kk, v in r.items() if kk != "runs"} for k, r in res.items()}, indent=1, default=str))


if __name__ == "__main__":
    main()
