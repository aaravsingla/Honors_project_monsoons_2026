"""Train the visual Behavioural Cloning baseline from saved expert episodes.

model.head = regression (configs/bc.yaml): MSE on the expert velocity (the original baseline).
model.head = classifier (configs/bc_cls.yaml): cross-entropy over AbsoluteVelocityBins,
see src/action_head.py; validation also logs bin accuracy and the MSE of the decoded action.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.config import load_yaml
from src.dataset import VisualEpisodeDataset, read_manifest, split_records_by_episode
from src.action_head import soft_targets
from src.models import VisualBCPolicy
from src.run_io import append_csv_row, create_run_directory, write_json
from src.utils import set_global_seed


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def mean_loss(model: nn.Module, loader: DataLoader, criterion: nn.Module, device: torch.device) -> float:
    model.eval()
    total_loss = 0.0
    total_samples = 0
    with torch.no_grad():
        for images, actions in loader:
            images, actions = images.to(device), actions.to(device)
            total_loss += float(criterion(model(images), actions).item()) * len(images)
            total_samples += len(images)
    return total_loss / total_samples


def classifier_targets(model: VisualBCPolicy, actions: torch.Tensor, sigma: float = 0.0) -> torch.Tensor:
    """Hard bin index (sigma = 0) or Gaussian soft labels over the bins (sigma > 0)."""
    if sigma > 0:
        return soft_targets(torch.as_tensor(model.bins.centres, device=actions.device), actions, sigma)
    return torch.from_numpy(model.bins.encode(actions.cpu().numpy())).to(actions.device)


def classifier_validation(model: VisualBCPolicy, loader: DataLoader, device: torch.device, sigma: float = 0.0) -> dict[str, float]:
    """Validation cross-entropy (same targets as training), bin accuracy, and MSE of the decoded action."""
    model.eval()
    ce = accuracy = mse = 0.0
    total = 0
    with torch.no_grad():
        for images, actions in loader:
            images, actions = images.to(device), actions.to(device)
            targets = classifier_targets(model, actions, sigma)
            hard = classifier_targets(model, actions)
            logits = model.logits(images)
            ce += float(nn.functional.cross_entropy(logits, targets).item()) * len(images)
            accuracy += float((logits.argmax(-1) == hard).float().sum().item())
            mse += float(nn.functional.mse_loss(model.bins.decode(logits.argmax(-1)), actions).item()) * len(images)
            total += len(images)
    return {"validation_ce": ce / total, "validation_acc": accuracy / total, "validation_mse": mse / total}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/bc.yaml"))
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    parser.add_argument("--data-root", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--device", default=None, help="auto, cpu, mps, or cuda")
    parser.add_argument("--augment-shift", action="store_true",
                        help="DrQ random-shift augmentation (pad 4) on training images")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override the training seed (weight init and batch shuffling). The episode "
        "train/validation split is controlled separately by data.split_seed and is left "
        "unchanged, so multi-seed runs differ only in optimisation randomness.",
    )
    args = parser.parse_args()

    config = load_yaml(args.config)
    training = dict(config["training"])
    data_config = dict(config["data"])
    model_config = dict(config["model"])
    if args.data_root is not None:
        data_config["train_root"] = str(args.data_root)
    if args.epochs is not None:
        training["epochs"] = args.epochs
    if args.device is not None:
        training["device"] = args.device
    if args.seed is not None:
        training["seed"] = args.seed
    if args.augment_shift:
        training["augment_shift"] = True
    if int(training["epochs"]) <= 0:
        raise ValueError("epochs must be positive")

    set_global_seed(int(training["seed"]))
    device = choose_device(str(training["device"]))
    _, records = read_manifest(data_config["train_root"])
    train_records, validation_records = split_records_by_episode(
        records,
        validation_fraction=float(data_config["validation_fraction"]),
        seed=int(data_config["split_seed"]),
    )
    train_dataset = VisualEpisodeDataset(data_config["train_root"], train_records)
    validation_dataset = VisualEpisodeDataset(data_config["train_root"], validation_records)
    generator = torch.Generator().manual_seed(int(training["seed"]))
    train_loader = DataLoader(
        train_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=True,
        num_workers=int(training["num_workers"]),
        generator=generator,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=int(training["batch_size"]),
        shuffle=False,
        num_workers=int(training["num_workers"]),
    )

    run_dir = create_run_directory(args.runs_dir, args.run_name)
    write_json(
        run_dir / "config.json",
        {"data": data_config, "model": model_config, "training": training, "device": str(device)},
    )
    write_json(
        run_dir / "episode_split.json",
        {
            "train_episode_ids": [record.episode_id for record in train_records],
            "validation_episode_ids": [record.episode_id for record in validation_records],
        },
    )

    model = VisualBCPolicy(**model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(training["learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    criterion = nn.MSELoss()
    classifier = model.head_type == "classifier"
    sigma = float(training.get("label_sigma", 0.0))
    best_validation = float("inf")
    print(f"Device: {device} | train frames: {len(train_dataset)} | validation frames: {len(validation_dataset)}")

    for epoch in range(1, int(training["epochs"]) + 1):
        model.train()
        total_loss = 0.0
        total_samples = 0
        for images, actions in train_loader:
            images, actions = images.to(device), actions.to(device)
            if training.get("augment_shift", False):
                from scripts.train_gail import random_shift
                images = random_shift(images)
            if classifier:
                loss = nn.functional.cross_entropy(model.logits(images), classifier_targets(model, actions, sigma))
            else:
                loss = criterion(model(images), actions)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item()) * len(images)
            total_samples += len(images)
        train_loss = total_loss / total_samples
        if classifier:
            validation = classifier_validation(model, validation_loader, device, sigma)
            validation_loss = validation["validation_ce"]
            append_csv_row(run_dir / "metrics.csv", {"epoch": epoch, "train_ce": train_loss, **validation})
            print(f"Epoch {epoch:03d}/{training['epochs']} | train CE={train_loss:.4f} | val CE={validation_loss:.4f} "
                  f"acc={validation['validation_acc']:.3f} MSE={validation['validation_mse']:.6f}")
        else:
            validation_loss = mean_loss(model, validation_loader, criterion, device)
            append_csv_row(
                run_dir / "metrics.csv",
                {"epoch": epoch, "train_mse": train_loss, "validation_mse": validation_loss},
            )
            print(f"Epoch {epoch:03d}/{training['epochs']} | train MSE={train_loss:.6f} | val MSE={validation_loss:.6f}")
        checkpoint = {"state_dict": model.state_dict(), "model_config": model_config, "epoch": epoch}
        torch.save(checkpoint, run_dir / "checkpoint_last.pt")
        if validation_loss < best_validation:
            best_validation = validation_loss
            torch.save(checkpoint, run_dir / "checkpoint_best.pt")

    print(f"Training complete. Best validation {'CE' if classifier else 'MSE'}: {best_validation:.6f}")
    print(f"Best checkpoint: {run_dir / 'checkpoint_best.pt'}")


if __name__ == "__main__":
    main()
