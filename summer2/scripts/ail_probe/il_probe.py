"""Train one IL method on the lidar navigation task (Entry 2).

  python -m scripts.il_train --method bc     --seed 0
  python -m scripts.il_train --method dagger --seed 0
  python -m scripts.il_train --method gail   --seed 0
  python -m scripts.il_train --method airl   --seed 0
  python -m scripts.il_train --method bc_cls     --seed 0 --runs-root runs/il_cls   # classifier head
  python -m scripts.il_train --method dagger_cls --seed 0 --runs-root runs/il_cls

``bc_cls`` / ``dagger_cls`` are BC / DAgger with a classification head over the expert's
289 candidate velocities instead of MSE regression (src/action_head.py). The head is set
by the ``action_head`` config section (default: goal_relative; override e.g.
``--override action_head.mode=absolute``).

Each run writes runs/il/<method>_s<seed>/ (refuses to overwrite; use --run-name for a retry):
  config.json          full resolved config + method + seed
  metrics.csv          per-epoch / per-iteration training curves (incl. dev success)
  checkpoint_last.pt   final model (the "final iterate")
  checkpoint_best.pt   model with the best dev-set success (BC: lowest val MSE)

Model selection only ever uses the 100 dev scenes; the locked test scenes are never touched here.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import sys
sys.path.insert(0, ".")
import numpy as np
import torch
from torch import nn

from src.config import load_yaml
from src.env import NavEnv
from src.expert import VelocityObstacleExpert
from src.il import (
    AIRLDiscriminator,
    MLPActorCritic,
    MLPClassifierPolicy,
    MLPDiscriminator,
    MLPPolicy,
    evaluate,
    run_episode,
    torch_policy,
)
from src.action_head import soft_targets
from src.lidar import Lidar
from src.run_io import append_csv_row, create_run_directory, write_json
from src.utils import set_global_seed


# ------------------------------------------------------------------- data


def load_demos(path: Path):
    data = np.load(path)
    return data["obs"], data["act"], data["episode"]


def fit_policy(obs: np.ndarray, act: np.ndarray, cfg: dict, hidden: int, seed: int, val_mask: np.ndarray | None = None,
               log=None, head: dict | None = None) -> tuple[nn.Module, float]:
    """Supervised fit; returns the best-val (or last) model and its val loss.

    ``head=None``: MSE regression (MLPPolicy). ``head={"mode": ..., "n_angles": ...}``:
    cross-entropy over a discrete action codebook (MLPClassifierPolicy).
    """
    torch.manual_seed(seed)
    if head is not None:
        return _fit_classifier(obs, act, cfg, hidden, val_mask, log, head, np.random.default_rng(seed))
    model = MLPPolicy(obs.shape[1], act.shape[1], hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    train_idx = np.where(~val_mask)[0] if val_mask is not None else np.arange(len(obs))
    val_idx = np.where(val_mask)[0] if val_mask is not None else None
    X, Y = torch.from_numpy(obs), torch.from_numpy(act)
    rng = np.random.default_rng(seed)
    best, best_loss = copy.deepcopy(model), float("inf")
    for epoch in range(int(cfg["epochs"])):
        model.train()
        order = rng.permutation(train_idx)
        total = 0.0
        for start in range(0, len(order), int(cfg["batch_size"])):
            batch = order[start : start + int(cfg["batch_size"])]
            loss = nn.functional.mse_loss(model(X[batch]), Y[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        train_loss = total / len(train_idx)
        if val_idx is not None:
            model.eval()
            with torch.no_grad():
                val_loss = nn.functional.mse_loss(model(X[val_idx]), Y[val_idx]).item()
            if val_loss < best_loss:
                best, best_loss = copy.deepcopy(model), val_loss
            if log:
                log({"epoch": epoch + 1, "train_mse": train_loss, "val_mse": val_loss})
        else:
            best, best_loss = model, train_loss
    return best, best_loss


def _fit_classifier(obs, act, cfg, hidden, val_mask, log, head, rng) -> tuple[MLPClassifierPolicy, float]:
    """Cross-entropy on the expert's candidate; selection by validation cross-entropy.

    ``head["sigma"]`` = 0 (or absent): hard one-hot labels. > 0: Gaussian soft labels over
    nearby candidate velocities (src.action_head.soft_targets).
    """
    model = MLPClassifierPolicy(obs.shape[1], hidden, mode=str(head["mode"]), n_angles=int(head["n_angles"]))
    labels = torch.from_numpy(model.encode(obs, act))
    X, Y = torch.from_numpy(obs), torch.from_numpy(act)
    sigma = float(head.get("sigma", 0.0))
    if sigma > 0:
        codebook = model.codebook
        candidates = codebook.candidates(X) if model.mode == "goal_relative" else torch.from_numpy(codebook.centres)
        targets = soft_targets(candidates, Y, sigma)
    else:
        targets = labels
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["learning_rate"]))
    train_idx = np.where(~val_mask)[0] if val_mask is not None else np.arange(len(obs))
    val_idx = np.where(val_mask)[0] if val_mask is not None else None
    best, best_loss = copy.deepcopy(model), float("inf")
    for epoch in range(int(cfg["epochs"])):
        model.train()
        order = rng.permutation(train_idx)
        total = 0.0
        for start in range(0, len(order), int(cfg["batch_size"])):
            batch = order[start : start + int(cfg["batch_size"])]
            loss = nn.functional.cross_entropy(model.logits(X[batch]), targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        train_loss = total / len(train_idx)
        if val_idx is not None:
            model.eval()
            with torch.no_grad():
                logits = model.logits(X[val_idx])
                val_loss = nn.functional.cross_entropy(logits, targets[val_idx]).item()
                val_acc = (logits.argmax(-1) == labels[val_idx]).float().mean().item()
                val_mse = nn.functional.mse_loss(model(X[val_idx]), Y[val_idx]).item()
            if val_loss < best_loss:
                best, best_loss = copy.deepcopy(model), val_loss
            if log:
                log({"epoch": epoch + 1, "train_ce": train_loss, "val_ce": val_loss, "val_acc": val_acc, "val_mse": val_mse})
        else:
            best, best_loss = model, train_loss
    return best, best_loss


def _head(args, cfg) -> dict | None:
    return dict(cfg["action_head"]) if args.method.endswith("_cls") else None


def _save_policy(model: nn.Module, obs_dim: int, path: Path) -> None:
    if isinstance(model, MLPClassifierPolicy):
        extra = {"kind": "classifier", "mode": model.mode, "n_angles": model.n_angles, "hidden": model.hidden}
    else:
        extra = {"kind": "policy"}
    torch.save({**extra, "state_dict": model.state_dict(), "obs_dim": obs_dim}, path)


# ------------------------------------------------------------------- BC / DAgger


def train_bc(args, cfg, run_dir, demos, dev):
    obs, act, episode = demos
    rng = np.random.default_rng(args.seed)
    episodes = np.unique(episode)
    val_eps = rng.choice(episodes, size=max(1, int(len(episodes) * float(cfg["bc"]["val_fraction"]))), replace=False)
    val_mask = np.isin(episode, val_eps)
    head = _head(args, cfg)
    model, val_loss = fit_policy(obs, act, cfg["bc"], cfg["common"]["hidden"], args.seed, val_mask,
                                 log=lambda row: append_csv_row(run_dir / "metrics.csv", row), head=head)
    _, dev_success = evaluate(torch_policy(model), dev["seeds"], dev["num_obstacles"])
    _save_policy(model, obs.shape[1], run_dir / "checkpoint_best.pt")
    _save_policy(model, obs.shape[1], run_dir / "checkpoint_last.pt")
    if head is not None:
        return {"best_val_ce": val_loss, "dev_success": dev_success, "head": head,
                "selection": "lowest validation cross-entropy (best == last)"}
    return {"best_val_mse": val_loss, "dev_success": dev_success, "selection": "lowest validation MSE (best == last)"}


def train_dagger(args, cfg, run_dir, demos, dev):
    obs, act, _ = demos
    dcfg, hidden = cfg["dagger"], cfg["common"]["hidden"]
    env, lidar, expert = NavEnv(render=False), Lidar(), VelocityObstacleExpert()
    data_obs, data_act = [obs], [act]
    head = _head(args, cfg)
    model, _ = fit_policy(obs, act, dcfg, hidden, args.seed, head=head)  # iteration 0 == BC on expert data
    _, dev_success = evaluate(torch_policy(model), dev["seeds"], dev["num_obstacles"])
    append_csv_row(run_dir / "metrics.csv", {"iteration": 0, "dataset_size": len(obs), "rollout_success": float("nan"), "dev_success": dev_success})
    best, best_dev, best_iter = copy.deepcopy(model), dev_success, 0
    seed_base = 450_000 + args.seed * 10_000
    for iteration in range(1, int(dcfg["iterations"]) + 1):
        visited: list = []
        outcomes = []
        policy = torch_policy(model)
        for j in range(int(dcfg["episodes_per_iteration"])):
            scene = seed_base + iteration * 100 + j
            outcomes.append(run_episode(env, lidar, policy, scene, cfg["common"]["num_obstacles"], record=visited, expert=expert).outcome)
        data_obs.append(np.array([o for o, _ in visited], dtype=np.float32))
        data_act.append(np.array([env.clip_action(a) for _, a in visited], dtype=np.float32))
        all_obs, all_act = np.concatenate(data_obs), np.concatenate(data_act)
        model, _ = fit_policy(all_obs, all_act, dcfg, hidden, args.seed + iteration, head=head)
        _, dev_success = evaluate(torch_policy(model), dev["seeds"], dev["num_obstacles"])
        rollout_success = float(np.mean([o == "success" for o in outcomes]))
        append_csv_row(run_dir / "metrics.csv", {"iteration": iteration, "dataset_size": len(all_obs),
                                                 "rollout_success": rollout_success, "dev_success": dev_success})
        print(f"  dagger iter {iteration:2d} | data {len(all_obs):6d} | learner rollouts {rollout_success:.2f} | dev {dev_success:.2f}", flush=True)
        if dev_success > best_dev:
            best, best_dev, best_iter = copy.deepcopy(model), dev_success, iteration
    _save_policy(model, obs.shape[1], run_dir / "checkpoint_last.pt")
    _save_policy(best, obs.shape[1], run_dir / "checkpoint_best.pt")
    return {"best_dev_success": best_dev, "best_iteration": best_iter, "final_dev_success": dev_success}


# ------------------------------------------------------------------- GAIL / AIRL


class VecEnv:
    """N independent lidar environments with automatic reset on episode end."""

    def __init__(self, n: int, num_obstacles: int, seed_base: int) -> None:
        self.envs = [NavEnv(render=False) for _ in range(n)]
        self.lidar = Lidar()
        self.num_obstacles = num_obstacles
        self.next_seed = seed_base
        self.outcomes: list[str] = []
        for env in self.envs:
            self._reset(env)

    def _reset(self, env: NavEnv) -> None:
        env.reset(seed=self.next_seed, num_obstacles=self.num_obstacles, random_endpoints=True)
        self.next_seed += 1

    def observe(self) -> np.ndarray:
        return np.stack([self.lidar.observe(env) for env in self.envs])

    def step(self, actions: np.ndarray):
        next_obs, terminated, truncated = [], [], []
        for env, action in zip(self.envs, actions):
            _, _, term, trunc, info = env.step(env.clip_action(action.astype(np.float32)))
            next_obs.append(self.lidar.observe(env))  # true next state, before any reset
            terminated.append(term)
            truncated.append(trunc)
            if term or trunc:
                self.outcomes.append(str(info["outcome"]))
                self._reset(env)
        return np.stack(next_obs), np.array(terminated, dtype=np.float32), np.array(truncated, dtype=np.float32)


def train_adversarial(args, cfg, run_dir, demos, dev):
    """PPO + discriminator rewards (GAIL) or PPO + AIRL rewards.

    Config switches (both recorded in config.json; history in docs/BUILD_LOG.md Part B):
      absorbing   (bool)  DAC-style absorbing state (Kostrikov et al., 2019). After any
                          termination the episode continues in an absorbing state whose
                          reward the discriminator learns, so ending an episode early is
                          no longer a hidden way to escape negative rewards.
      reward_type (str)   "logit" = log D - log(1-D) (sign-neutral, default) or
                          "positive" = -log(1-D) (always >= 0, survival-biased).
    """
    acfg, hidden = cfg["adversarial"], cfg["common"]["hidden"]
    absorbing = bool(acfg.get("absorbing", False))
    reward_type = str(acfg.get("reward_type", "logit"))
    bc_coef = float(acfg.get("bc_coef", 0.0))
    norm_reward = bool(acfg.get("normalize_reward", True))
    airl_logpi = bool(acfg.get("airl_logpi_in_reward", True))
    fixed_std = bool(acfg.get("fixed_std", False))
    ignore_term = bool(acfg.get("ignore_termination", False))
    expert_obs, expert_act, expert_episode = demos
    obs_dim = expert_obs.shape[1]
    E_bc_obs, E_bc_act = torch.from_numpy(expert_obs), torch.from_numpy(expert_act)
    ends = np.append(expert_episode[1:] != expert_episode[:-1], True)
    expert_next = np.roll(expert_obs, -1, axis=0)
    d_dim = obs_dim + (1 if absorbing else 0)

    def aug(o: np.ndarray, flag: float) -> np.ndarray:
        return np.concatenate([o, np.full((len(o), 1), flag, dtype=np.float32)], 1) if absorbing else o

    ABS = np.zeros((1, d_dim), dtype=np.float32)
    if absorbing:
        ABS[0, -1] = 1.0
        # expert: terminal transitions lead into the absorbing state; plus one absorbing
        # self-transition per expert episode
        e_next = np.where(ends[:, None], ABS, aug(expert_next, 0.0))
        n_eps = int(ends.sum())
        e_obs = np.concatenate([aug(expert_obs, 0.0), np.repeat(ABS, n_eps, 0)])
        e_act = np.concatenate([expert_act, np.zeros((n_eps, 2), np.float32)])
        e_next = np.concatenate([e_next, np.repeat(ABS, n_eps, 0)])
        e_done = np.zeros(len(e_obs), np.float32)
        e_isabs = np.concatenate([np.zeros(len(expert_obs)), np.ones(n_eps)]).astype(np.float32)
    else:
        e_obs, e_act, e_next = expert_obs, expert_act, expert_next
        e_done, e_isabs = ends.astype(np.float32), np.zeros(len(expert_obs), np.float32)
    E_obs, E_act, E_next, E_done, E_abs = map(lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                                              (e_obs, e_act, e_next, e_done, e_isabs))

    torch.manual_seed(args.seed)
    agent = MLPActorCritic(obs_dim, 2, hidden, float(acfg["initial_log_std"]))
    warmup = int(acfg.get("critic_warmup_iterations", 0))
    if bool(acfg.get("bc_warm_start", False)):
        # Initialise the actor mean with a BC policy trained on the same demos (same
        # architecture: tanh(mlp(obs))). No BC loss is used afterwards.
        bc_model, _ = fit_policy(expert_obs, expert_act, cfg["bc"], hidden, args.seed)
        agent.actor.load_state_dict(bc_model.net.state_dict())
        _, bc_dev = evaluate(torch_policy(bc_model), dev["seeds"], dev["num_obstacles"])
        agent.train()
        print(f"  BC warm start: dev success {bc_dev:.2f}", flush=True)
        append_csv_row(run_dir / "warm_start.csv", {"bc_dev_success": bc_dev})
    disc = AIRLDiscriminator(d_dim, hidden, float(acfg["gamma"])) if args.method == "airl" else MLPDiscriminator(d_dim, 2, hidden)
    if fixed_std:
        agent.log_std.requires_grad_(False)
    opt = torch.optim.Adam([q for q in agent.parameters() if q.requires_grad], lr=float(acfg["learning_rate"]))
    dopt = torch.optim.Adam(disc.parameters(), lr=float(acfg["discriminator_learning_rate"]))
    venv = VecEnv(int(acfg["num_envs"]), cfg["common"]["num_obstacles"], 500_000 + args.seed * 100_000)
    gamma, lam = float(acfg["gamma"]), float(acfg["gae_lambda"])
    best_state, best_dev, best_iter = None, -1.0, -1
    obs = venv.observe()
    start = time.time()

    def disc_logits(o, a, n, d, is_abs):
        if args.method == "airl":
            with torch.no_grad():
                log_pi = agent.log_prob_of_actions(o[:, :obs_dim], a) * (1.0 - is_abs)  # log pi := 0 in the absorbing state
            return disc(o, n, d, log_pi)
        return disc(o, a)

    def to_reward(logits):
        if reward_type == "random":
            return torch.randn_like(logits)
        return nn.functional.softplus(logits) if reward_type == "positive" else logits

    for iteration in range(1, int(acfg["iterations"]) + 1):
        # ---------------- rollout
        T, N = int(acfg["steps_per_env"]), int(acfg["num_envs"])
        buf = {k: [] for k in ("obs", "act", "raw", "logp", "val", "next", "term", "trunc")}
        venv.outcomes = []
        for _ in range(T):
            with torch.no_grad():
                a, raw, logp, v = agent.sample(torch.from_numpy(obs))
            next_obs, term, trunc = venv.step(a.numpy())
            for k, x in zip(buf, (obs, a.numpy(), raw.numpy(), logp.numpy(), v.numpy(), next_obs, term, trunc)):
                buf[k].append(x)
            obs = venv.observe()  # after auto-reset
        B = {k: torch.from_numpy(np.stack(v).astype(np.float32)) for k, v in buf.items()}  # (T, N, ...)
        flat = lambda x: x.reshape(T * N, *x.shape[2:])  # noqa: E731
        term_flat = flat(B["term"]).numpy()
        p_obs = aug(flat(B["obs"]).numpy(), 0.0)
        p_act = flat(B["act"]).numpy()
        if absorbing:
            p_next = np.where(term_flat[:, None] > 0, ABS, aug(flat(B["next"]).numpy(), 0.0))
            p_done = np.zeros(len(p_obs), np.float32)
            n_term = int(term_flat.sum())
            D_obs = np.concatenate([p_obs, np.repeat(ABS, n_term, 0)])
            D_act = np.concatenate([p_act, np.zeros((n_term, 2), np.float32)])
            D_next = np.concatenate([p_next, np.repeat(ABS, n_term, 0)])
            D_done = np.zeros(len(D_obs), np.float32)
            D_abs = np.concatenate([np.zeros(len(p_obs)), np.ones(n_term)]).astype(np.float32)
        else:
            p_next, p_done = flat(B["next"]).numpy(), term_flat.astype(np.float32)
            D_obs, D_act, D_next, D_done, D_abs = p_obs, p_act, p_next, p_done, np.zeros(len(p_obs), np.float32)
        D_obs, D_act, D_next, D_done, D_abs = map(lambda x: torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)),
                                                  (D_obs, D_act, D_next, D_done, D_abs))

        # ---------------- discriminator (expert = 1, policy = 0), zero-centred gradient penalty on expert
        d_losses, acc_e, acc_p = [], [], []
        for _ in range(int(acfg["discriminator_updates"])):
            for idx in torch.randperm(len(D_obs)).split(int(acfg["minibatch_size"])):
                e = torch.randint(0, len(E_obs), (len(idx),))
                eo = E_obs[e].clone().requires_grad_(True)
                le = disc_logits(eo, E_act[e], E_next[e], E_done[e], E_abs[e])
                lp = disc_logits(D_obs[idx], D_act[idx], D_next[idx], D_done[idx], D_abs[idx])
                loss = nn.functional.binary_cross_entropy_with_logits(le, torch.ones_like(le)) + \
                    nn.functional.binary_cross_entropy_with_logits(lp, torch.zeros_like(lp))
                grad = torch.autograd.grad(le.sum(), eo, create_graph=True)[0]
                loss = loss + float(acfg["gradient_penalty"]) * grad.pow(2).sum(-1).mean()
                dopt.zero_grad()
                loss.backward()
                dopt.step()
                d_losses.append(loss.item())
                acc_e.append((le > 0).float().mean().item())
                acc_p.append((lp < 0).float().mean().item())

        # ---------------- rewards (scaled, not centred)
        n_pol = T * N
        with torch.no_grad():
            if args.method == "airl" and not airl_logpi:
                r_all = to_reward(disc.f(D_obs[:n_pol], D_next[:n_pol], D_done[:n_pol]))
            else:
                r_all = to_reward(disc_logits(D_obs[:n_pol], D_act[:n_pol], D_next[:n_pol], D_done[:n_pol], D_abs[:n_pol]))
            raw_reward_mean = r_all.mean().item()
            scale = (r_all.std() + 1e-8) if norm_reward else torch.tensor(1.0)
            rewards = (r_all / scale).reshape(T, N)
            v_abs = 0.0
            if absorbing:
                abs_t = torch.from_numpy(ABS)
                r_abs = to_reward(disc_logits(abs_t, torch.zeros(1, 2), abs_t, torch.zeros(1), torch.ones(1))).item() / scale.item()
                v_abs = r_abs / (1.0 - gamma)  # value of staying in the absorbing state forever
            next_values = agent.value(B["next"].reshape(T * N, -1)).reshape(T, N)
        # GAE: terminal -> bootstrap with V_abs (0 without absorbing); timeout / rollout end -> bootstrap V(next)
        adv = torch.zeros(T, N)
        running = torch.zeros(N)
        for t in reversed(range(T)):
            term, trunc = B["term"][t], B["trunc"][t]
            bootstrap = next_values[t] if ignore_term else term * v_abs + (1 - term) * next_values[t]
            delta = rewards[t] + gamma * bootstrap - B["val"][t]
            cut = torch.clamp(term + trunc, max=1.0) if t < T - 1 else torch.ones(N)
            running = delta + gamma * lam * (1 - cut) * running
            adv[t] = running
        returns = adv + B["val"]

        # ---------------- PPO
        R_obs, R_raw, R_logp, R_adv, R_ret = flat(B["obs"]), flat(B["raw"]), flat(B["logp"]), adv.reshape(-1), returns.reshape(-1)
        R_adv = (R_adv - R_adv.mean()) / (R_adv.std() + 1e-8)
        kls, stop = [], False
        for _ in range(int(acfg["ppo_epochs"])):
            for idx in torch.randperm(T * N).split(int(acfg["minibatch_size"])):
                logp, entropy, value = agent.evaluate(R_obs[idx], R_raw[idx])
                kl = (R_logp[idx] - logp).mean()
                if iteration > warmup and kl.item() > 1.5 * float(acfg["target_kl"]):
                    stop = True
                    break
                ratio = (logp - R_logp[idx]).exp()
                clip = float(acfg["clip_ratio"])
                pg = -torch.min(ratio * R_adv[idx], ratio.clamp(1 - clip, 1 + clip) * R_adv[idx]).mean()
                value_loss = nn.functional.mse_loss(value, R_ret[idx])
                if iteration <= warmup:  # critic warm-up: fit V to the warm-started policy before moving it
                    loss = float(acfg["value_coef"]) * value_loss
                else:
                    loss = pg + float(acfg["value_coef"]) * value_loss - float(acfg["entropy_coef"]) * entropy.mean()
                    if bc_coef > 0:
                        be = torch.randint(0, len(E_bc_obs), (len(idx),))
                        loss = loss + bc_coef * nn.functional.mse_loss(agent.deterministic(E_bc_obs[be]), E_bc_act[be])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), float(acfg["max_grad_norm"]))
                opt.step()
                kls.append(kl.item())
            if stop:
                break

        # ---------------- logging / selection
        outcomes = venv.outcomes
        row = {
            "iteration": iteration, "env_steps": iteration * T * N, "disc_loss": float(np.mean(d_losses)),
            "disc_acc_expert": float(np.mean(acc_e)), "disc_acc_policy": float(np.mean(acc_p)),
            "raw_reward_mean": raw_reward_mean, "v_absorbing": v_abs, "approx_kl": float(np.mean(kls)) if kls else 0.0,
            "ppo_minibatches": len(kls), "log_std": float(agent.log_std.mean().item()),
            "rollout_episodes": len(outcomes),
            "rollout_success": float(np.mean([o == "success" for o in outcomes])) if outcomes else float("nan"),
            "rollout_collision": float(np.mean([o == "collision" for o in outcomes])) if outcomes else float("nan"),
            "rollout_timeout": float(np.mean([o == "timeout" for o in outcomes])) if outcomes else float("nan"),
            "dev_success": float("nan"),
        }
        if iteration % int(acfg["evaluation_interval"]) == 0 or iteration == int(acfg["iterations"]):
            _, row["dev_success"] = evaluate(torch_policy(agent), dev["seeds"], dev["num_obstacles"])
            agent.train()
            if row["dev_success"] > best_dev:
                best_state, best_dev, best_iter = copy.deepcopy(agent.state_dict()), row["dev_success"], iteration
            print(f"  {args.method} it {iteration:3d} | D loss {row['disc_loss']:.3f} acc E/P {row['disc_acc_expert']:.2f}/{row['disc_acc_policy']:.2f} "
                  f"| V_abs {v_abs:+.1f} | rollouts S/C/T {row['rollout_success']:.2f}/{row['rollout_collision']:.2f}/{row['rollout_timeout']:.2f} "
                  f"| dev {row['dev_success']:.2f} | {time.time()-start:.0f}s", flush=True)
        append_csv_row(run_dir / "metrics.csv", row)

    meta = {"kind": "actor_critic", "obs_dim": obs_dim, "hidden": hidden}
    torch.save({**meta, "state_dict": agent.state_dict()}, run_dir / "checkpoint_last.pt")
    torch.save({**meta, "state_dict": best_state}, run_dir / "checkpoint_best.pt")
    if args.method == "airl":
        torch.save({"state_dict": disc.state_dict(), "obs_dim": d_dim, "hidden": hidden, "absorbing": absorbing}, run_dir / "reward_model.pt")
    return {"best_dev_success": best_dev, "best_iteration": best_iter, "final_dev_success": row["dev_success"],
            "absorbing": absorbing, "reward_type": reward_type,
            "bc_warm_start": bool(acfg.get("bc_warm_start", False)), "critic_warmup_iterations": warmup}


def load_il_policy(path: Path):
    """Load any IL checkpoint as a numpy obs -> action function."""
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if ckpt["kind"] == "policy":
        model = MLPPolicy(ckpt["obs_dim"])
    elif ckpt["kind"] == "classifier":
        model = MLPClassifierPolicy(ckpt["obs_dim"], ckpt["hidden"], mode=ckpt["mode"], n_angles=ckpt["n_angles"])
    else:
        model = MLPActorCritic(ckpt["obs_dim"], 2, ckpt.get("hidden", 256))
    model.load_state_dict(ckpt["state_dict"])
    return torch_policy(model)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--method", choices=("bc", "dagger", "gail", "airl", "bc_cls", "dagger_cls"), required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--config", type=Path, default=Path("configs/il.yaml"))
    parser.add_argument("--data", type=Path, default=Path("data/il"))
    parser.add_argument("--runs-root", type=Path, default=Path("runs/il"))
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--override", nargs="*", default=[], help="section.key=value, e.g. adversarial.iterations=50")
    args = parser.parse_args()

    torch.set_num_threads(1)
    set_global_seed(args.seed)
    cfg = load_yaml(args.config)
    cfg.setdefault("action_head", {"mode": "goal_relative", "n_angles": 360, "sigma": 0.0})  # used by *_cls only
    for item in args.override:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        if name in cfg[section] and isinstance(cfg[section][name], bool):
            cfg[section][name] = value.lower() in ("1", "true", "yes")
        elif name in cfg[section]:
            cfg[section][name] = type(cfg[section][name])(value)
        else:
            cfg[section][name] = value.lower() in ("true", "false") and value.lower() == "true" if value.lower() in ("true", "false") \
                else (float(value) if value.replace(".", "", 1).lstrip("-").isdigit() else value)
    manifest = json.loads((args.data / "manifest.json").read_text())
    dev = {"seeds": manifest["dev"]["seeds"][: int(cfg["common"]["dev_scenes"])], "num_obstacles": manifest["dev"]["num_obstacles"]}
    run_dir = create_run_directory(args.runs_root, args.run_name or f"{args.method}_s{args.seed}")
    write_json(run_dir / "config.json", {"method": args.method, "seed": args.seed, "config": cfg, "overrides": args.override})
    demos = load_demos(args.data / "train.npz")
    import os
    if os.environ.get("NDEMOS"):
        keep = np.isin(demos[2], np.unique(demos[2])[: int(os.environ["NDEMOS"])])
        demos = tuple(x[keep] for x in demos)
        print("using", int(os.environ["NDEMOS"]), "demos,", int(keep.sum()), "pairs", flush=True)
    start = time.time()
    trainer = {"bc": train_bc, "dagger": train_dagger, "gail": train_adversarial, "airl": train_adversarial,
               "bc_cls": train_bc, "dagger_cls": train_dagger}[args.method]
    summary = trainer(args, cfg, run_dir, demos, dev)
    summary["wall_clock_s"] = round(time.time() - start, 1)
    write_json(run_dir / "summary.json", summary)
    print(f"{run_dir}: {summary}")


if __name__ == "__main__":
    main()
