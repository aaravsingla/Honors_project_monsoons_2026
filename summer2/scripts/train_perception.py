"""Train and evaluate the obstacle detector that feeds the CBF from pixels.

Outputs (in --output-dir, default runs/perception):
  checkpoint.pt          detector weights + chosen decode threshold
  training_log.csv       per-epoch train/val losses
  metrics.json           detection quality, error bounds and the CBF margins they imply
  detections.png         example predictions on held-out test images

Protocol (no test-set tuning):
  * train / val / test scenes come from disjoint seed bands 100000+ / 200000+ / 300000+
    (all disjoint from every band used elsewhere in the project).
  * the decode threshold and the error bounds (epsilon) are chosen on VAL only;
    TEST is used once to report how often those bounds actually hold.
  * the velocity-error bound is measured on dynamic rollouts (obstacle speeds 0.25
    and 0.5, robot driven by the VO expert) with the same val/test seed split.

Example:
  python -m scripts.train_perception --epochs 25
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.env import NavEnv
from src.expert import VelocityObstacleExpert
from src.perception import (
    ObstacleDetector,
    ObstacleTracker,
    decode,
    detection_loss,
    images_to_tensor,
    make_targets,
    match_detections,
    render_labelled_scene,
)
from src.run_io import write_json
from src.utils import ensure_directory, set_global_seed

SEED_BANDS = {"train": 100_000, "val": 200_000, "test": 300_000}


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_split(name: str, count: int) -> dict[str, np.ndarray | list]:
    env = NavEnv()
    images, obstacles = [], []
    targets = {"heatmap": [], "offset": [], "radius": [], "mask": []}
    for index in range(count):
        seed = SEED_BANDS[name] + index
        n_obstacles = int(np.random.default_rng(seed).integers(2, 11))  # 2..10 obstacles
        image, truth = render_labelled_scene(env, seed, n_obstacles)
        images.append(image)
        obstacles.append(truth)
        for key, value in make_targets(truth, env.config).items():
            targets[key].append(value)
    return {"images": np.stack(images), "obstacles": obstacles, **{k: np.stack(v) for k, v in targets.items()}}


def batches(split: dict, batch_size: int, rng: np.random.Generator | None, device: torch.device):
    order = np.arange(len(split["images"]))
    if rng is not None:
        rng.shuffle(order)
    for start in range(0, len(order), batch_size):
        idx = order[start : start + batch_size]
        images = images_to_tensor(split["images"][idx], device)
        targets = {k: torch.from_numpy(split[k][idx]).to(device) for k in ("heatmap", "offset", "radius", "mask")}
        yield images, targets, idx


@torch.no_grad()
def predict(model: ObstacleDetector, split: dict, device: torch.device, threshold: float) -> list[np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    for images, _, _ in batches(split, 256, None, device):
        predictions.extend(decode(model(images), NavEnv().config, threshold))
    return predictions


def detection_errors(predictions: list[np.ndarray], truths: list[np.ndarray]) -> dict[str, np.ndarray | int]:
    centre, radius, combined = [], [], []
    tp = fp = fn = 0
    for pred, truth in zip(predictions, truths):
        pairs = match_detections(pred, truth)
        tp += len(pairs)
        fp += len(pred) - len(pairs)
        fn += len(truth) - len(pairs)
        for i, j in pairs:
            c = float(np.linalg.norm(pred[i, :2] - truth[j, :2]))
            r = float(abs(pred[i, 2] - truth[j, 2]))
            centre.append(c)
            radius.append(r)
            combined.append(c + r)
    return {"centre": np.array(centre), "radius": np.array(radius), "combined": np.array(combined), "tp": tp, "fp": fp, "fn": fn}


def summarize(errors: dict) -> dict[str, float]:
    tp, fp, fn = errors["tp"], errors["fp"], errors["fn"]
    out = {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "true_positives": tp,
        "false_positives": fp,
        "missed_obstacles": fn,
    }
    for key in ("centre", "radius", "combined"):
        values = errors[key]
        out[f"{key}_error_mean"] = float(values.mean())
        out[f"{key}_error_q95"] = float(np.quantile(values, 0.95))
        out[f"{key}_error_q99"] = float(np.quantile(values, 0.99))
        out[f"{key}_error_max"] = float(values.max())
    return out


def velocity_errors(perception_model: ObstacleDetector, device: torch.device, threshold: float, seed_start: int, episodes: int) -> np.ndarray:
    """||v_hat - v|| for every matched obstacle on dynamic rollouts driven by the VO expert."""
    env, expert = NavEnv(), VelocityObstacleExpert()
    errors = []
    perception_model.eval()
    for index in range(episodes):
        speed = (0.25, 0.5)[index % 2]
        image, _ = env.reset(seed=seed_start + index, num_obstacles=5, obstacle_speed=speed)
        tracker = ObstacleTracker(dt=env.config.dt)
        while True:
            with torch.no_grad():
                detections = decode(perception_model(images_to_tensor(image, device)), env.config, threshold)[0]
            estimates, estimated_velocities = tracker.update(detections)
            for i, j in match_detections(estimates, env.obstacles):
                errors.append(float(np.linalg.norm(estimated_velocities[i] - env.obstacle_velocities[j])))
            image, _, terminated, truncated, _ = env.step(env.clip_action(expert.act(env)))
            if terminated or truncated:
                break
    return np.array(errors)


def plot_examples(split: dict, predictions: list[np.ndarray], path: Path) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(12, 6))
    for ax, index in zip(axes.flat, range(8)):
        ax.imshow(split["images"][index], extent=(0, 10, 0, 10))
        for x, y, r in split["obstacles"][index]:
            ax.add_patch(plt.Circle((x, y), r, fill=False, color="white", lw=1.5, ls="--"))
        for x, y, r in predictions[index]:
            ax.add_patch(plt.Circle((x, y), r, fill=False, color="yellow", lw=1.2))
            ax.plot(x, y, "y+", ms=6)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("Held-out test images: ground truth (white dashed) vs detector (yellow)")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/perception"))
    parser.add_argument("--train-size", type=int, default=20000)
    parser.add_argument("--val-size", type=int, default=2000)
    parser.add_argument("--test-size", type=int, default=2000)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--velocity-episodes", type=int, default=60)
    parser.add_argument("--quantile", type=float, default=0.99, help="error quantile used as the CBF bound")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    set_global_seed(args.seed)
    device = choose_device(args.device)
    output = ensure_directory(args.output_dir)
    print(f"Device: {device}. Generating data...")
    t0 = time.time()
    splits = {"train": build_split("train", args.train_size), "val": build_split("val", args.val_size), "test": build_split("test", args.test_size)}
    print(f"  data ready in {time.time() - t0:.0f}s")

    model = ObstacleDetector().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    rng = np.random.default_rng(args.seed)
    log_path = output / "training_log.csv"
    log_path.unlink(missing_ok=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss, count = 0.0, 0
        for images, targets, idx in batches(splits["train"], args.batch_size, rng, device):
            losses = detection_loss(model(images), targets)
            optimizer.zero_grad()
            losses["total"].backward()
            optimizer.step()
            train_loss += losses["total"].item() * len(idx)
            count += len(idx)
        scheduler.step()
        model.eval()
        with torch.no_grad():
            val_loss = sum(detection_loss(model(i), t)["total"].item() * len(x) for i, t, x in batches(splits["val"], 256, None, device)) / len(splits["val"]["images"])
        row = {"epoch": epoch, "train_loss": train_loss / count, "val_loss": val_loss}
        with log_path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if epoch == 1:
                writer.writeheader()
            writer.writerow(row)
        print(f"  epoch {epoch:2d} train {row['train_loss']:.4f} val {val_loss:.4f}")

    # ---- threshold on VAL (best F1), then error bounds on VAL
    best = None
    for threshold in (0.2, 0.3, 0.4, 0.5, 0.6):
        errs = detection_errors(predict(model, splits["val"], device, threshold), splits["val"]["obstacles"])
        s = summarize(errs)
        f1 = 2 * s["precision"] * s["recall"] / max(s["precision"] + s["recall"], 1e-9)
        if best is None or f1 > best[0]:
            best = (f1, threshold, errs, s)
    _, threshold, val_errors, val_summary = best
    eps_position = float(np.quantile(val_errors["combined"], args.quantile))

    test_predictions = predict(model, splits["test"], device, threshold)
    test_errors = detection_errors(test_predictions, splits["test"]["obstacles"])
    test_summary = summarize(test_errors)
    test_summary["fraction_within_eps_position"] = float(np.mean(test_errors["combined"] <= eps_position))

    print("Measuring velocity error on dynamic rollouts...")
    val_velocity = velocity_errors(model, device, threshold, SEED_BANDS["val"] + 50_000, args.velocity_episodes)
    test_velocity = velocity_errors(model, device, threshold, SEED_BANDS["test"] + 50_000, args.velocity_episodes)
    eps_velocity = float(np.quantile(val_velocity, args.quantile))
    dt = NavEnv().config.dt

    metrics = {
        "protocol": {
            "seed_bands": SEED_BANDS,
            "sizes": {"train": args.train_size, "val": args.val_size, "test": args.test_size},
            "obstacles_per_image": "uniform 2..10",
            "bound_quantile": args.quantile,
            "threshold_and_bounds_chosen_on": "val",
        },
        "decode_threshold": threshold,
        "val": val_summary,
        "test": test_summary,
        "velocity": {
            "val_mean": float(val_velocity.mean()),
            "val_q99": eps_velocity,
            "test_mean": float(test_velocity.mean()),
            "test_q95": float(np.quantile(test_velocity, 0.95)),
            "test_q99": float(np.quantile(test_velocity, 0.99)),
            "test_fraction_within_eps_velocity": float(np.mean(test_velocity <= eps_velocity)),
            "samples_val": int(len(val_velocity)),
            "samples_test": int(len(test_velocity)),
        },
        "eps_position": eps_position,
        "eps_velocity": eps_velocity,
        "cbf_margin_static": eps_position,
        "cbf_margin_dynamic": eps_position + eps_velocity * dt,
        "margin_rule": "margin = eps_position (+ eps_velocity * dt when obstacles move); see docs/CBF_SAFETY_FILTER.md",
    }
    write_json(output / "metrics.json", metrics)
    torch.save({"state_dict": model.state_dict(), "model_config": {}, "threshold": threshold, "metrics": metrics}, output / "checkpoint.pt")
    plot_examples(splits["test"], test_predictions, output / "detections.png")
    print(
        f"Done. test precision {test_summary['precision']:.3f} recall {test_summary['recall']:.3f} | "
        f"eps_pos {eps_position:.3f} eps_vel {eps_velocity:.3f} | margin static {metrics['cbf_margin_static']:.3f} "
        f"dynamic {metrics['cbf_margin_dynamic']:.3f}"
    )


if __name__ == "__main__":
    main()
