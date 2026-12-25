"""Fixed GAIL / AIRL trainer (see ../README.md and summer2/docs/GAIL_AIRL_DIAGNOSIS.md).

Same task, data, PPO core and BC warm start as summer2/scripts/il_train.py, plus the fixes
identified in the diagnosis. Every fix is a config switch (configs/fixed.yaml):

  bc_coef            BC (MSE) loss on expert pairs added to the PPO loss (Jena et al. 2020)
  bc_anneal          multiply bc_coef by this factor every iteration (1.0 = constant)
  termination        "ignore": terminal steps bootstrap V(s') like timeouts, so ending an
                     episode is neither rewarded nor punished (removes termination bias);
                     "standard": terminal -> 0 bootstrap (original behaviour)
  disc_obs_norm      standardise discriminator inputs with expert statistics (Orsini et al.)
  disc_hidden/layers discriminator MLP size (original: 256 x 2)
  disc_spectral      spectral normalisation on every discriminator layer
  gradient_penalty   zero-centred GP on expert inputs (original: 10; wrt obs AND action here)
  disc_clip_action   feed the discriminator the action the env executes (||a|| <= 1)

Usage (from this folder):
  python -m scripts.train_fixed --method gail --seed 0 --run-name gail_s0
  python -m scripts.train_fixed --method airl --seed 0 --ndemos 10 --override adversarial.bc_coef=0.5
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

from scripts.il_train import VecEnv, fit_policy, load_demos
from src.config import load_yaml
from src.il import MLPActorCritic, evaluate, mlp, torch_policy
from src.run_io import append_csv_row, create_run_directory, write_json
from src.utils import set_global_seed


# ------------------------------------------------------------------- discriminators


class Normaliser(nn.Module):
    def __init__(self, mean: np.ndarray, std: np.ndarray) -> None:
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
        self.register_buffer("std", torch.as_tensor(np.maximum(std, 1e-3), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class GAILDisc(nn.Module):
    def __init__(self, obs_dim: int, norm: Normaliser, hidden: int, layers: int, spectral: bool) -> None:
        super().__init__()
        self.norm = norm
        self.net = mlp(obs_dim + 2, 1, hidden, layers, spectral)

    def forward(self, obs, act, *_):
        return self.net(torch.cat([self.norm(obs), act], -1)).squeeze(-1)


class AIRLDisc(nn.Module):
    """logit = g(s) + gamma (1-done) h(s') - h(s) - log pi(a|s)."""

    def __init__(self, obs_dim: int, norm: Normaliser, hidden: int, layers: int, spectral: bool, gamma: float) -> None:
        super().__init__()
        self.norm = norm
        self.g = mlp(obs_dim, 1, hidden, layers, spectral)
        self.h = mlp(obs_dim, 1, hidden, layers, spectral)
        self.gamma = gamma

    def f(self, obs, next_obs, done):
        o, n = self.norm(obs), self.norm(next_obs)
        return self.g(o).squeeze(-1) + self.gamma * (1 - done) * self.h(n).squeeze(-1) - self.h(o).squeeze(-1)

    def forward(self, obs, act, next_obs, done, log_pi):
        return self.f(obs, next_obs, done) - log_pi


def clip_norm(a: torch.Tensor) -> torch.Tensor:
    return a / a.norm(dim=-1, keepdim=True).clamp(min=1.0)


# ------------------------------------------------------------------- vec env with per-step outcome


class OutcomeVecEnv(VecEnv):
    def step(self, actions):
        next_obs, term, trunc, outs = [], [], [], []
        for env, action in zip(self.envs, actions):
            _, _, t, tr, info = env.step(env.clip_action(action.astype(np.float32)))
            next_obs.append(self.lidar.observe(env))
            term.append(t)
            trunc.append(tr)
            outs.append(str(info["outcome"]) if (t or tr) else "")
            if t or tr:
                self.outcomes.append(outs[-1])
                self._reset(env)
        return np.stack(next_obs), np.array(term, np.float32), np.array(trunc, np.float32), outs


# ------------------------------------------------------------------- training


def train(args, cfg, run_dir, demos, dev):
    acfg, hidden = cfg["adversarial"], cfg["common"]["hidden"]
    E_obs_np, E_act_np, E_ep = demos
    obs_dim = E_obs_np.shape[1]
    ends = np.append(E_ep[1:] != E_ep[:-1], True)
    E_obs, E_act = torch.from_numpy(E_obs_np), torch.from_numpy(E_act_np)
    E_next = torch.from_numpy(np.roll(E_obs_np, -1, axis=0))
    E_done = torch.from_numpy(ends.astype(np.float32))

    torch.manual_seed(args.seed)
    gamma, lam = float(acfg["gamma"]), float(acfg["gae_lambda"])
    agent = MLPActorCritic(obs_dim, 2, hidden, float(acfg["initial_log_std"]))
    bc_model, _ = fit_policy(E_obs_np, E_act_np, cfg["bc"], hidden, args.seed)
    agent.actor.load_state_dict(bc_model.net.state_dict())
    _, bc_dev = evaluate(torch_policy(bc_model), dev["seeds"], dev["num_obstacles"])
    agent.train()
    torch.save({"kind": "policy", "state_dict": bc_model.state_dict(), "obs_dim": obs_dim}, run_dir / "bc_warmstart.pt")
    print(f"  BC warm start: dev {bc_dev:.2f}", flush=True)

    norm = Normaliser(E_obs_np.mean(0), E_obs_np.std(0)) if acfg["disc_obs_norm"] else Normaliser(np.zeros(obs_dim), np.ones(obs_dim))
    dh, dl, sn = int(acfg["disc_hidden"]), int(acfg["disc_layers"]), bool(acfg["disc_spectral"])
    disc = AIRLDisc(obs_dim, norm, dh, dl, sn, gamma) if args.method == "airl" else GAILDisc(obs_dim, norm, dh, dl, sn)
    opt = torch.optim.Adam(agent.parameters(), lr=float(acfg["learning_rate"]))
    dopt = torch.optim.Adam(disc.parameters(), lr=float(acfg["discriminator_learning_rate"]))
    venv = OutcomeVecEnv(int(acfg["num_envs"]), cfg["common"]["num_obstacles"], 500_000 + args.seed * 100_000)
    ignore_term = acfg["termination"] == "ignore"
    clip_act = bool(acfg["disc_clip_action"])
    gp = float(acfg["gradient_penalty"])
    bc_coef = float(acfg["bc_coef"])
    warmup = int(acfg["critic_warmup_iterations"])
    best_state, best_dev, best_iter = None, -1.0, -1  # iteration 0 (= BC) is never selected
    obs = venv.observe()
    start = time.time()
    T, N = int(acfg["steps_per_env"]), int(acfg["num_envs"])

    def logits(o, a, n, d):
        if args.method == "airl":
            with torch.no_grad():
                log_pi = agent.log_prob_of_actions(o, a)
            return disc(o, a, n, d, log_pi)
        return disc(o, clip_norm(a) if clip_act else a)

    row = {}
    for it in range(1, int(acfg["iterations"]) + 1):
        buf = {k: [] for k in ("obs", "act", "raw", "logp", "val", "next", "term", "trunc")}
        outs_all = []
        venv.outcomes = []
        for _ in range(T):
            with torch.no_grad():
                a, raw, logp, v = agent.sample(torch.from_numpy(obs))
            nxt, term, trunc, outs = venv.step(a.numpy())
            for k, x in zip(buf, (obs, a.numpy(), raw.numpy(), logp.numpy(), v.numpy(), nxt, term, trunc)):
                buf[k].append(x)
            outs_all.append(outs)
            obs = venv.observe()
        B = {k: torch.from_numpy(np.stack(v).astype(np.float32)) for k, v in buf.items()}
        flat = lambda x: x.reshape(T * N, *x.shape[2:])  # noqa: E731
        P_obs, P_act, P_next, P_done = flat(B["obs"]), flat(B["act"]), flat(B["next"]), flat(B["term"])

        # pre-crash mask (<= 5 steps before a collision within the rollout), for the crash-gap diagnostic
        pre_crash = np.zeros((T, N), bool)
        for n in range(N):
            count = 0
            for t in reversed(range(T)):
                if outs_all[t][n] == "collision":
                    count = 5
                elif outs_all[t][n]:
                    count = 0
                if count > 0:
                    pre_crash[t, n] = True
                    count -= 1

        # ---------------- discriminator
        d_losses, acc_e, acc_p = [], [], []
        for _ in range(int(acfg["discriminator_updates"])):
            for idx in torch.randperm(T * N).split(int(acfg["minibatch_size"])):
                e = torch.randint(0, len(E_obs), (len(idx),))
                eo = E_obs[e].clone().requires_grad_(gp > 0)
                ea = E_act[e].clone().requires_grad_(gp > 0 and args.method == "gail")
                le = logits(eo, ea, E_next[e], E_done[e])
                lp = logits(P_obs[idx], P_act[idx], P_next[idx], P_done[idx])
                loss = nn.functional.binary_cross_entropy_with_logits(le, torch.ones_like(le)) + \
                    nn.functional.binary_cross_entropy_with_logits(lp, torch.zeros_like(lp))
                if gp > 0:
                    inputs = [eo, ea] if args.method == "gail" else [eo]
                    grads = torch.autograd.grad(le.sum(), inputs, create_graph=True)
                    loss = loss + gp * sum(g.pow(2).sum(-1) for g in grads).mean()
                dopt.zero_grad()
                loss.backward()
                dopt.step()
                d_losses.append(loss.item())
                acc_e.append((le > 0).float().mean().item())
                acc_p.append((lp < 0).float().mean().item())

        # ---------------- rewards
        with torch.no_grad():
            r = logits(P_obs, P_act, P_next, P_done)
            raw_mean = r.mean().item()
            pc = torch.from_numpy(pre_crash.reshape(-1))
            crash_gap = (r[pc].mean() - r[~pc].mean()).item() if pc.any() else float("nan")
            rewards = (r / (r.std() + 1e-8)).reshape(T, N)
            next_values = agent.value(P_next).reshape(T, N)
        adv = torch.zeros(T, N)
        running = torch.zeros(N)
        for t in reversed(range(T)):
            term, trunc = B["term"][t], B["trunc"][t]
            bootstrap = next_values[t] if ignore_term else (1 - term) * next_values[t]
            delta = rewards[t] + gamma * bootstrap - B["val"][t]
            cut = torch.clamp(term + trunc, max=1.0) if t < T - 1 else torch.ones(N)
            running = delta + gamma * lam * (1 - cut) * running
            adv[t] = running
        returns = adv + B["val"]

        # ---------------- PPO (+ BC loss)
        R_raw, R_logp = flat(B["raw"]), flat(B["logp"])
        R_adv, R_ret = adv.reshape(-1), returns.reshape(-1)
        R_adv = (R_adv - R_adv.mean()) / (R_adv.std() + 1e-8)
        coef = bc_coef * float(acfg["bc_anneal"]) ** max(0, it - warmup)
        kls, stop = [], False
        for _ in range(int(acfg["ppo_epochs"])):
            for idx in torch.randperm(T * N).split(int(acfg["minibatch_size"])):
                logp, entropy, value = agent.evaluate(P_obs[idx], R_raw[idx])
                kl = (R_logp[idx] - logp).mean()
                if it > warmup and kl.item() > 1.5 * float(acfg["target_kl"]):
                    stop = True
                    break
                ratio = (logp - R_logp[idx]).exp()
                c = float(acfg["clip_ratio"])
                pg = -torch.min(ratio * R_adv[idx], ratio.clamp(1 - c, 1 + c) * R_adv[idx]).mean()
                vloss = nn.functional.mse_loss(value, R_ret[idx])
                if it <= warmup:
                    loss = float(acfg["value_coef"]) * vloss
                else:
                    loss = pg + float(acfg["value_coef"]) * vloss - float(acfg["entropy_coef"]) * entropy.mean()
                    if coef > 0:
                        be = torch.randint(0, len(E_obs), (len(idx),))
                        loss = loss + coef * nn.functional.mse_loss(agent.deterministic(E_obs[be]), E_act[be])
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), float(acfg["max_grad_norm"]))
                opt.step()
                kls.append(kl.item())
            if stop:
                break

        outcomes = venv.outcomes
        row = {"iteration": it, "env_steps": it * T * N, "disc_loss": float(np.mean(d_losses)),
               "disc_acc_expert": float(np.mean(acc_e)), "disc_acc_policy": float(np.mean(acc_p)),
               "raw_reward_mean": raw_mean, "crash_gap": crash_gap, "bc_coef": coef,
               "approx_kl": float(np.mean(kls)) if kls else 0.0, "log_std": float(agent.log_std.mean().item()),
               "rollout_success": float(np.mean([o == "success" for o in outcomes])) if outcomes else float("nan"),
               "rollout_collision": float(np.mean([o == "collision" for o in outcomes])) if outcomes else float("nan"),
               "rollout_timeout": float(np.mean([o == "timeout" for o in outcomes])) if outcomes else float("nan"),
               "dev_success": float("nan")}
        if it % int(acfg["evaluation_interval"]) == 0 or it == int(acfg["iterations"]):
            _, row["dev_success"] = evaluate(torch_policy(agent), dev["seeds"], dev["num_obstacles"])
            agent.train()
            if row["dev_success"] > best_dev:
                best_state, best_dev, best_iter = copy.deepcopy(agent.state_dict()), row["dev_success"], it
            print(f"  {args.method} it {it:3d} | D acc E/P {row['disc_acc_expert']:.2f}/{row['disc_acc_policy']:.2f} "
                  f"| crash-gap {crash_gap:+.2f} | rollouts S/C/T {row['rollout_success']:.2f}/{row['rollout_collision']:.2f}/"
                  f"{row['rollout_timeout']:.2f} | dev {row['dev_success']:.2f} | {time.time() - start:.0f}s", flush=True)
        append_csv_row(run_dir / "metrics.csv", row)

    meta = {"kind": "actor_critic", "obs_dim": obs_dim, "hidden": hidden}
    torch.save({**meta, "state_dict": agent.state_dict()}, run_dir / "checkpoint_last.pt")
    torch.save({**meta, "state_dict": best_state}, run_dir / "checkpoint_best.pt")
    torch.save({"state_dict": disc.state_dict()}, run_dir / "discriminator.pt")
    return {"bc_warmstart_dev": bc_dev, "best_dev_success": best_dev, "best_iteration": best_iter,
            "final_dev_success": row["dev_success"]}


def parse_value(v: str):
    if v.lower() in ("true", "false"):
        return v.lower() == "true"
    try:
        return int(v)
    except ValueError:
        try:
            return float(v)
        except ValueError:
            return v


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=("gail", "airl"), required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ndemos", type=int, default=0, help="use only the first N expert episodes (0 = all 200)")
    p.add_argument("--config", type=Path, default=Path("configs/fixed.yaml"))
    p.add_argument("--data", type=Path, default=Path("data/il"))
    p.add_argument("--runs-root", type=Path, default=Path("runs"))
    p.add_argument("--run-name", required=True)
    p.add_argument("--override", nargs="*", default=[])
    args = p.parse_args()

    torch.set_num_threads(1)
    set_global_seed(args.seed)
    cfg = load_yaml(args.config)
    for item in args.override:
        key, value = item.split("=", 1)
        section, name = key.split(".")
        cfg[section][name] = parse_value(value)
    manifest = json.loads((args.data / "manifest.json").read_text())
    dev = {"seeds": manifest["dev"]["seeds"][: int(cfg["common"]["dev_scenes"])], "num_obstacles": manifest["dev"]["num_obstacles"]}
    demos = load_demos(args.data / "train.npz")
    if args.ndemos:
        keep = np.isin(demos[2], np.unique(demos[2])[: args.ndemos])
        demos = tuple(x[keep] for x in demos)
    run_dir = create_run_directory(args.runs_root, args.run_name)
    write_json(run_dir / "config.json", {"method": args.method, "seed": args.seed, "ndemos": args.ndemos or 200,
                                         "pairs": int(len(demos[0])), "config": cfg, "overrides": args.override})
    start = time.time()
    summary = train(args, cfg, run_dir, demos, dev)
    summary["wall_clock_s"] = round(time.time() - start, 1)
    write_json(run_dir / "summary.json", summary)
    print(f"{run_dir}: {summary}")


if __name__ == "__main__":
    main()
