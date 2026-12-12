"""Wall-clock timing of the full perception -> policy -> CBF control loop.

Each control step is timed component by component:

  render     env.step() incl. rendering the next 84x84 RGB frame
  policy     visual BC CNN forward pass (image -> nominal action)
  detector   obstacle detector forward pass + heatmap decoding
  tracker    data association + velocity estimation
  qp         CBF constraint construction + exact QP solve

on every available device (CPU with 1 thread, CPU with all threads, and MPS/CUDA
if present). Batch size is 1: this is the real-time, one-frame-at-a-time setting.
GPU timings include host<->device transfer and synchronisation (``.cpu()``).

  python -m scripts.time_cbf_loop --steps 600
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark import load_bc_policy
from src.cbf_filter import CBFSafetyFilter
from src.env import NavEnv
from src.perception import ObstaclePerception, ObstacleTracker


def time_device(device: str, threads: int | None, steps: int, args) -> dict:
    if threads is not None:
        torch.set_num_threads(threads)
    policy = load_bc_policy(args.policy, torch.device(device))
    perception = ObstaclePerception.from_checkpoint(args.perception, device=device)
    cbf, env = CBFSafetyFilter(), NavEnv()
    timings = {k: [] for k in ("render", "policy", "detector", "tracker", "qp", "total")}
    tracker = ObstacleTracker(dt=env.config.dt)
    observation, _ = env.reset(seed=60000, num_obstacles=5, obstacle_speed=0.25)
    scene, warmup = 60000, 20
    for step in range(steps + warmup):
        t0 = time.perf_counter()
        nominal = policy(observation)
        t1 = time.perf_counter()
        detections = perception(observation)
        t2 = time.perf_counter()
        obstacles, velocities = tracker.update(detections)
        t3 = time.perf_counter()
        action = cbf(nominal, env.robot_pos, obstacles, velocities).action
        t4 = time.perf_counter()
        observation, _, terminated, truncated, _ = env.step(action)
        t5 = time.perf_counter()
        if step >= warmup:
            for key, value in zip(("policy", "detector", "tracker", "qp", "render", "total"), (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t5 - t0)):
                timings[key].append(value * 1e3)
        if terminated or truncated:
            scene += 1
            tracker.reset()
            observation, _ = env.reset(seed=scene, num_obstacles=5, obstacle_speed=0.25)
    out = {k: {"mean_ms": float(np.mean(v)), "p95_ms": float(np.percentile(v, 95))} for k, v in timings.items()}
    out["control_rate_hz_mean"] = 1e3 / out["total"]["mean_ms"]
    out["control_rate_hz_p95"] = 1e3 / out["total"]["p95_ms"]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policy", type=Path, default=Path("runs/bc_s42/checkpoint_best.pt"))
    parser.add_argument("--perception", type=Path, default=Path("runs/perception/checkpoint.pt"))
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output", type=Path, default=Path("runs/cbf_benchmark/timing.json"))
    args = parser.parse_args()

    configs = [("cpu", 1, "cpu_1_thread"), ("cpu", torch.get_num_threads(), f"cpu_{torch.get_num_threads()}_threads")]
    if torch.cuda.is_available():
        configs.append(("cuda", None, "cuda"))
    if torch.backends.mps.is_available():
        configs.append(("mps", None, "mps"))
    import platform

    results = {"machine": platform.processor() or platform.machine(), "platform": platform.platform(), "steps": args.steps, "dt_control_s": NavEnv().config.dt, "devices": {}}
    for device, threads, label in configs:
        results["devices"][label] = time_device(device, threads, args.steps, args)
        r = results["devices"][label]
        print(f"{label:16s} total {r['total']['mean_ms']:.2f} ms (p95 {r['total']['p95_ms']:.2f}) -> {r['control_rate_hz_mean']:.0f} Hz | "
              + " ".join(f"{k} {r[k]['mean_ms']:.2f}" for k in ("render", "policy", "detector", "tracker", "qp")))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.output}. Control period of the simulated robot: {NavEnv().config.dt*1e3:.0f} ms.")


if __name__ == "__main__":
    main()
