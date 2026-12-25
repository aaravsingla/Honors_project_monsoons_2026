"""Train a visual GAIL policy with discriminator rewards and PPO updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from src.buffer import RolloutBuffer, compute_gae
from src.config import load_yaml
from src.dataset import VisualEpisodeDataset, read_manifest
from src.env import NavEnv
from src.evaluate import evaluate_policy
from src.models import GaussianActorCritic, StateActionDiscriminator
from src.run_io import append_csv_row, create_run_directory, write_json
from src.utils import set_global_seed


def choose_device(requested: str) -> torch.device:
    if requested != "auto": return torch.device(requested)
    if torch.cuda.is_available(): return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available(): return torch.device("mps")
    return torch.device("cpu")


def observation_tensor(observation: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(observation.copy()).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(device)


def random_shift(images: torch.Tensor, pad: int = 4) -> torch.Tensor:
    """DrQ-style augmentation: replicate-pad by ``pad`` px and crop back at a random offset."""
    n, _, h, w = images.shape
    padded = nn.functional.pad(images, (pad, pad, pad, pad), mode="replicate")
    ox = torch.randint(0, 2 * pad + 1, (n,), device=images.device)
    oy = torch.randint(0, 2 * pad + 1, (n,), device=images.device)
    rows = (oy[:, None] + torch.arange(h, device=images.device)[None, :])  # (n, h)
    cols = (ox[:, None] + torch.arange(w, device=images.device)[None, :])  # (n, w)
    idx = torch.arange(n, device=images.device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[idx, rows[:, :, None], cols[:, None, :]].permute(0, 3, 1, 2)


def collect_rollout(actor_critic, device, steps, seed_start, num_obstacles, episode_counter,
                    bootstrap_timeouts: bool = False, clip_disc_action: bool = False):
    env, buffer = NavEnv(), RolloutBuffer()
    observation, _ = env.reset(seed=seed_start + episode_counter, num_obstacles=num_obstacles)
    outcomes = {"success": 0, "collision": 0, "timeout": 0}
    while len(buffer) < steps:
        with torch.no_grad():
            action, raw_action, log_prob, value = actor_critic.sample(observation_tensor(observation, device))
        action_np, raw_np = action[0].cpu().numpy(), raw_action[0].cpu().numpy()
        next_observation, _, terminated, truncated, info = env.step(action_np)
        done = terminated or truncated
        # clip_disc_action: the discriminator sees the action the env executes (||a|| <= 1),
        # like the expert's, not the pre-clip tanh output (a free "fake" tell otherwise).
        stored_action = env.clip_action(action_np).astype(np.float32) if clip_disc_action else action_np
        buffer.add(observation, next_observation, stored_action, raw_np, log_prob.item(), value.item(), done,
                   terminal=terminated if bootstrap_timeouts else None)
        observation = next_observation
        if done:
            outcomes[str(info["outcome"])] += 1
            episode_counter += 1
            observation, _ = env.reset(seed=seed_start + episode_counter, num_obstacles=num_obstacles)
    return buffer, outcomes, episode_counter


def discriminator_update(discriminator, optimizer, expert_loader, expert_iterator, batch, updates, criterion, augment: bool = False):
    discriminator.train()
    policy_count = len(batch.actions)
    losses, expert_accuracies, policy_accuracies = [], [], []
    for _ in range(updates):
        try:
            expert_images, expert_actions = next(expert_iterator)
        except StopIteration:
            expert_iterator = iter(expert_loader)
            expert_images, expert_actions = next(expert_iterator)
        indices = torch.randint(0, policy_count, (len(expert_images),), device=batch.actions.device)
        expert_images, expert_actions = expert_images.to(batch.actions.device), expert_actions.to(batch.actions.device)
        policy_images = batch.observations[indices]
        if augment:
            expert_images, policy_images = random_shift(expert_images), random_shift(policy_images)
        expert_logits = discriminator(expert_images, expert_actions)
        policy_logits = discriminator(policy_images, batch.actions[indices])
        loss = criterion(expert_logits, torch.ones_like(expert_logits)) + criterion(policy_logits, torch.zeros_like(policy_logits))
        optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0); optimizer.step()
        losses.append(float(loss.item()))
        expert_accuracies.append(float((expert_logits.detach() > 0).float().mean().item()))
        policy_accuracies.append(float((policy_logits.detach() < 0).float().mean().item()))
    return float(np.mean(losses)), float(np.mean(expert_accuracies)), float(np.mean(policy_accuracies)), expert_iterator


def ppo_update(actor_critic, optimizer, batch, training, expert_loader, expert_iterator, value_only: bool = False):
    """``value_only``: critic warm-up iteration -- only the value loss is optimised."""
    actor_critic.train()
    advantages = (batch.advantages - batch.advantages.mean()) / (batch.advantages.std(unbiased=False) + 1e-8)
    size, minibatch = len(batch.actions), int(training["minibatch_size"])
    policy_losses, value_losses, entropies, kls, clip_fractions, bc_losses = [], [], [], [], [], []
    target_kl = training.get("target_kl", None)
    target_kl = float(target_kl) if target_kl is not None else None
    stopped_early = False
    for _ in range(int(training["ppo_epochs"])):
        if stopped_early:
            break
        for indices in torch.randperm(size, device=batch.actions.device).split(minibatch):
            new_log_probs, entropy, values = actor_critic.evaluate_raw_actions(batch.observations[indices], batch.raw_actions[indices])
            # KL early-stopping: skip further updates once the policy has drifted too far this iteration.
            minibatch_kl = float((batch.old_log_probs[indices] - new_log_probs).mean().item())
            if target_kl is not None and policy_losses and not value_only and abs(minibatch_kl) > 1.5 * target_kl:
                stopped_early = True
                break
            ratio = (new_log_probs - batch.old_log_probs[indices]).exp()
            unclipped = ratio * advantages[indices]
            clipped = ratio.clamp(1 - float(training["clip_ratio"]), 1 + float(training["clip_ratio"])) * advantages[indices]
            policy_loss = -torch.minimum(unclipped, clipped).mean()
            value_loss = nn.functional.mse_loss(values, batch.returns[indices])
            entropy_mean = entropy.mean()
            try:
                expert_images, expert_actions = next(expert_iterator)
            except StopIteration:
                expert_iterator = iter(expert_loader)
                expert_images, expert_actions = next(expert_iterator)
            expert_images, expert_actions = expert_images.to(batch.actions.device), expert_actions.to(batch.actions.device)
            bc_loss = nn.functional.mse_loss(actor_critic.deterministic_action(expert_images), expert_actions)
            loss = policy_loss + float(training["value_coef"]) * value_loss - float(training["entropy_coef"]) * entropy_mean + float(training.get("bc_coef", 0.0)) * bc_loss
            if value_only:
                loss = float(training["value_coef"]) * value_loss
            optimizer.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(actor_critic.parameters(), float(training["max_grad_norm"])); optimizer.step()
            policy_losses.append(float(policy_loss.item())); value_losses.append(float(value_loss.item())); entropies.append(float(entropy_mean.item())); bc_losses.append(float(bc_loss.item()))
            kls.append(float((batch.old_log_probs[indices] - new_log_probs).mean().item()))
            clip_fractions.append(float((ratio.sub(1).abs() > float(training["clip_ratio"])).float().mean().item()))
    if stopped_early:
        print(f"  [ppo] KL early-stop after {len(policy_losses)} minibatch updates (target_kl={target_kl})")
    values = tuple(float(np.mean(items)) for items in (policy_losses, value_losses, entropies, kls, clip_fractions, bc_losses))
    return (*values, expert_iterator)


def initialize_actor_from_bc(actor_critic: GaussianActorCritic, checkpoint_path: Path, device: torch.device, initial_log_std: float) -> None:
    """Copy compatible visual encoder/action-mean weights from a BC checkpoint."""
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    source = checkpoint["state_dict"]
    mapping = {
        "encoder.convolutions.0.weight": "encoder.convolutions.0.weight", "encoder.convolutions.0.bias": "encoder.convolutions.0.bias",
        "encoder.convolutions.2.weight": "encoder.convolutions.2.weight", "encoder.convolutions.2.bias": "encoder.convolutions.2.bias",
        "encoder.convolutions.4.weight": "encoder.convolutions.4.weight", "encoder.convolutions.4.bias": "encoder.convolutions.4.bias",
        "encoder.projection.0.weight": "encoder.projection.0.weight", "encoder.projection.0.bias": "encoder.projection.0.bias",
        "head.0.weight": "actor.0.weight", "head.0.bias": "actor.0.bias",
        "head.2.weight": "actor.2.weight", "head.2.bias": "actor.2.bias",
    }
    target = actor_critic.state_dict()
    for source_key, target_key in mapping.items():
        if source_key not in source or source[source_key].shape != target[target_key].shape:
            raise ValueError(f"BC checkpoint is incompatible at {source_key} -> {target_key}")
        target[target_key] = source[source_key]
    actor_critic.load_state_dict(target)
    actor_critic.log_std.data.fill_(initial_log_std)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/gail_ppo_final.yaml")); parser.add_argument("--run-name", required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs")); parser.add_argument("--iterations", type=int, default=None)
    parser.add_argument("--rollout-steps", type=int, default=None); parser.add_argument("--device", default=None)
    parser.add_argument("--bc-checkpoint", type=Path, default=None, help="Optional documented visual BC warm-start")
    parser.add_argument("--seed", type=int, default=None, help="Override the training seed for multi-seed runs")
    parser.add_argument("--train-seed-start", type=int, default=None, help="Override the rollout scene seed band")
    parser.add_argument("--bc-coef", type=float, default=None, help="Override the auxiliary BC coefficient (ablation)")
    parser.add_argument("--evaluation-interval", type=int, default=None, help="Override dev-set evaluation interval")
    parser.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                        help="Override any training key, e.g. reward_type=random (control) or discriminator_updates=32")
    args = parser.parse_args()
    config = load_yaml(args.config); data, model_config, training = dict(config["data"]), dict(config["model"]), dict(config["training"])
    for item in args.set:
        key, value = item.split("=", 1)
        try:
            training[key] = json.loads(value)
        except json.JSONDecodeError:
            training[key] = value
    if args.iterations is not None: training["iterations"] = args.iterations
    if args.rollout_steps is not None: training["rollout_steps"] = args.rollout_steps
    if args.device is not None: training["device"] = args.device
    if args.seed is not None: training["seed"] = args.seed
    if args.train_seed_start is not None: training["train_seed_start"] = args.train_seed_start
    if args.bc_coef is not None: training["bc_coef"] = args.bc_coef
    if args.evaluation_interval is not None: training["evaluation_interval"] = args.evaluation_interval
    if int(training["iterations"]) <= 0 or int(training["rollout_steps"]) <= 0: raise ValueError("iterations and rollout_steps must be positive")
    set_global_seed(int(training["seed"])); device = choose_device(str(training["device"]))
    _, expert_records = read_manifest(data["expert_root"])
    expert_dataset = VisualEpisodeDataset(data["expert_root"], expert_records)
    expert_loader = DataLoader(expert_dataset, batch_size=int(training["minibatch_size"]), shuffle=True, num_workers=0)
    expert_iterator = iter(expert_loader)
    # Model selection and in-training evaluation use a dedicated DEV set, never the
    # locked test set. This keeps the test manifest untouched until the final
    # benchmark, so checkpoint selection cannot leak test information.
    selection_root = data.get("dev_root", data.get("test_root"))
    if "dev_root" not in data:
        print("WARNING: config has no dev_root; falling back to test_root for selection. "
              "This leaks the test set into model selection. Add a dev_root.")
    test_metadata, test_records = read_manifest(selection_root)
    test_seeds = [record.seed for record in test_records]
    print(f"Selection/eval set: {selection_root} ({len(test_seeds)} seeds)")
    # Fix switches (all default to the original behaviour; see configs/gail_ppo_fixed.yaml):
    critic_detach = bool(training.get("critic_detach", False))
    critic_warmup = int(training.get("critic_warmup_iterations", 0))
    bootstrap_timeouts = bool(training.get("bootstrap_timeouts", False))
    clip_disc_action = bool(training.get("clip_disc_action", False))
    disc_augment = bool(training.get("disc_augment", False))
    actor_critic = GaussianActorCritic(**model_config, critic_detach=critic_detach).to(device)
    if args.bc_checkpoint is not None:
        initialize_actor_from_bc(actor_critic, args.bc_checkpoint, device, float(training["initial_log_std"]))
        print(f"Initialized actor encoder and mean head from BC checkpoint: {args.bc_checkpoint}")
    discriminator = StateActionDiscriminator(image_channels=model_config["image_channels"], action_dim=model_config["action_dim"], feature_dim=model_config["feature_dim"]).to(device)
    policy_optimizer = torch.optim.Adam(actor_critic.parameters(), lr=float(training["learning_rate"]))
    disc_optimizer = torch.optim.Adam(discriminator.parameters(), lr=float(training["discriminator_learning_rate"]))
    criterion = nn.BCEWithLogitsLoss()
    run_dir = create_run_directory(args.runs_dir, args.run_name)
    write_json(run_dir / "config.json", {"data": data, "model": model_config, "training": training, "device": str(device), "bc_warm_start": str(args.bc_checkpoint) if args.bc_checkpoint else None})
    best_success, episode_counter = -1.0, 0
    print(f"Device: {device} | expert frames: {len(expert_dataset)} | test episodes: {len(test_seeds)}")
    if args.bc_checkpoint is not None:
        actor_critic.eval()
        def initial_policy(obs):
            with torch.no_grad(): return actor_critic.deterministic_action(observation_tensor(obs, device))[0].cpu().numpy()
        _, initial_summary = evaluate_policy(initial_policy, seeds=test_seeds, num_obstacles=int(test_metadata["num_obstacles"]))
        print(f"BC-warm-start held-out success before GAIL updates: {initial_summary['success_rate']:.3f}")
        torch.save({"actor_critic": actor_critic.state_dict(), "discriminator": discriminator.state_dict(), "model_config": model_config, "iteration": 0}, run_dir / "checkpoint_initial.pt")
    for iteration in range(1, int(training["iterations"]) + 1):
        buffer, rollout_outcomes, episode_counter = collect_rollout(actor_critic, device, int(training["rollout_steps"]), int(training["train_seed_start"]), int(training["num_obstacles"]), episode_counter,
                                                                    bootstrap_timeouts=bootstrap_timeouts, clip_disc_action=clip_disc_action)
        batch = buffer.to_batch(device)
        disc_loss, disc_exp_acc, disc_pol_acc, expert_iterator = discriminator_update(discriminator, disc_optimizer, expert_loader, expert_iterator, batch, int(training["discriminator_updates"]), criterion, augment=disc_augment)
        discriminator.eval()
        with torch.no_grad():
            batch.rewards = nn.functional.softplus(discriminator(batch.observations, batch.actions)).clamp(max=10.0)
            if training.get("reward_type") == "random":  # control: same pipeline, pure-noise reward
                batch.rewards = torch.randn_like(batch.rewards)
            next_values = actor_critic.value(batch.next_observations)
        raw_reward_mean = float(batch.rewards.mean().item())
        if bool(training.get("normalize_rewards", False)):
            # Standardize the near-flat GAIL reward so relative state-action quality
            # drives the advantages and returns stay at a scale the critic can fit.
            batch.rewards = (batch.rewards - batch.rewards.mean()) / (batch.rewards.std(unbiased=False) + 1e-8)
        batch = compute_gae(batch, next_values, gamma=float(training["gamma"]), gae_lambda=float(training["gae_lambda"]))
        policy_loss, value_loss, entropy, approx_kl, clip_fraction, bc_aux_loss, expert_iterator = ppo_update(actor_critic, policy_optimizer, batch, training, expert_loader, expert_iterator,
                                                                                                       value_only=iteration <= critic_warmup)
        eval_summary = {"success_rate": None, "collision_rate": None, "timeout_rate": None}
        if iteration % int(training["evaluation_interval"]) == 0 or iteration == int(training["iterations"]):
            actor_critic.eval()
            def policy(obs):
                with torch.no_grad(): return actor_critic.deterministic_action(observation_tensor(obs, device))[0].cpu().numpy()
            _, eval_summary = evaluate_policy(policy, seeds=test_seeds, num_obstacles=int(test_metadata["num_obstacles"]))
            if float(eval_summary["success_rate"]) > best_success:
                best_success = float(eval_summary["success_rate"])
                torch.save({"actor_critic": actor_critic.state_dict(), "discriminator": discriminator.state_dict(), "model_config": model_config, "iteration": iteration}, run_dir / "checkpoint_best.pt")
        torch.save({"actor_critic": actor_critic.state_dict(), "discriminator": discriminator.state_dict(), "model_config": model_config, "iteration": iteration}, run_dir / "checkpoint_last.pt")
        row = {"iteration": iteration, "disc_loss": disc_loss, "disc_expert_accuracy": disc_exp_acc, "disc_policy_accuracy": disc_pol_acc, "policy_loss": policy_loss, "value_loss": value_loss, "bc_aux_loss": bc_aux_loss, "entropy": entropy, "approx_kl": approx_kl, "clip_fraction": clip_fraction, "mean_gail_reward": raw_reward_mean, "rollout_success": rollout_outcomes["success"], "rollout_collision": rollout_outcomes["collision"], "rollout_timeout": rollout_outcomes["timeout"], "eval_success_rate": eval_summary["success_rate"], "eval_collision_rate": eval_summary["collision_rate"], "eval_timeout_rate": eval_summary["timeout_rate"]}
        append_csv_row(run_dir / "metrics.csv", row)
        print(f"Iter {iteration:03d}/{training['iterations']} | D={disc_loss:.3f} PPO={policy_loss:.3f} R={row['mean_gail_reward']:.3f} | eval success={eval_summary['success_rate']}")
    print(f"Training complete. Best checkpoint: {run_dir / 'checkpoint_best.pt'}")


if __name__ == "__main__": main()
