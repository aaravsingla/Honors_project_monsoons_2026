"""Offline discriminator diagnostic: is there a learnable expert-vs-BC signal, and does GP=10 kill it?"""
import sys, numpy as np, torch, json
from torch import nn
sys.path.insert(0, ".")
from scripts.il_train import load_demos, fit_policy
from src.config import load_yaml
from src.il import MLPDiscriminator, MLPActorCritic
from src.env import NavEnv
from src.lidar import Lidar
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
cfg = load_yaml("configs/il.yaml")
obs, act, ep = load_demos("data/il/train.npz")
print("expert action norm: mean %.3f  frac>0.999 %.3f  max %.3f" % (np.linalg.norm(act,axis=1).mean(), (np.linalg.norm(act,axis=1)>0.999).mean(), np.linalg.norm(act,axis=1).max()))
print("obs per-dim std (min/median/max): %.3f %.3f %.3f" % (obs.std(0).min(), np.median(obs.std(0)), obs.std(0).max()))
bc, _ = fit_policy(obs, act, cfg["bc"], 256, 0)
agent = MLPActorCritic(35, 2, 256, -1.5); agent.actor.load_state_dict(bc.net.state_dict())
# roll out stochastic BC-init policy (as GAIL starts), record (s, a, steps_to_collision)
env, lidar = NavEnv(render=False), Lidar()
P_obs, P_act, P_ttc, outcomes = [], [], [], []
for s in range(300):
    env.reset(seed=500_000 + s, num_obstacles=8, random_endpoints=True)
    o_ep, a_ep = [], []
    while True:
        o = lidar.observe(env)
        with torch.no_grad(): a, *_ = agent.sample(torch.from_numpy(o)[None])
        a = a[0].numpy(); o_ep.append(o); a_ep.append(a)
        _, _, term, trunc, info = env.step(env.clip_action(a.astype(np.float32)))
        if term or trunc: break
    out = info["outcome"]; outcomes.append(out); n = len(o_ep)
    ttc = (n - np.arange(n)) if out == "collision" else np.full(n, 10_000)
    P_obs += o_ep; P_act += a_ep; P_ttc += list(ttc)
P_obs, P_act, P_ttc = map(lambda x: np.array(x, np.float32), (P_obs, P_act, P_ttc))
print("BC-init stochastic rollouts: success %.2f, %d transitions" % (np.mean([o=="success" for o in outcomes]), len(P_obs)))
pn = np.linalg.norm(P_act, axis=1)
print("policy action norm: mean %.3f  frac>1 (env clips these) %.3f" % (pn.mean(), (pn > 1).mean()))

def train_disc(gp, use_act=True, steps=4000, obs_norm=False):
    torch.manual_seed(0)
    mu, sd = (obs.mean(0), obs.std(0) + 1e-3) if obs_norm else (0, 1)
    E = torch.tensor((obs - mu) / sd, dtype=torch.float32); EA = torch.tensor(act)
    Pn = torch.tensor((P_obs - mu) / sd, dtype=torch.float32); PA = torch.tensor(P_act)
    if not use_act: EA = EA * 0; PA = PA * 0
    # 80/20 split by index
    ie, ip = np.random.permutation(len(E)), np.random.permutation(len(Pn))
    te, he = ie[: int(.8*len(E))], ie[int(.8*len(E)):]; tp, hp = ip[: int(.8*len(Pn))], ip[int(.8*len(Pn)):]
    D = MLPDiscriminator(35, 2, 256); opt = torch.optim.Adam(D.parameters(), 3e-4)
    for _ in range(steps):
        e = torch.from_numpy(np.random.choice(te, 256)); p = torch.from_numpy(np.random.choice(tp, 256))
        eo = E[e].clone().requires_grad_(True); le = D(eo, EA[e]); lp = D(Pn[p], PA[p])
        loss = nn.functional.binary_cross_entropy_with_logits(le, torch.ones_like(le)) + nn.functional.binary_cross_entropy_with_logits(lp, torch.zeros_like(lp))
        if gp: loss = loss + gp * torch.autograd.grad(le.sum(), eo, create_graph=True)[0].pow(2).sum(-1).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    with torch.no_grad():
        le, lp = D(E[he], EA[he]), D(Pn[hp], PA[hp])
        acc = 0.5 * ((le > 0).float().mean() + (lp < 0).float().mean()).item()
        r = D(Pn, PA).numpy()  # logit reward on policy states
    near = P_ttc <= 5; far = P_ttc > 30
    return acc, float(r[near].mean() - r[far].mean()), float(r.std())

print("\nheld-out D accuracy | reward(<=5 steps before crash) - reward(safe states) | reward std")
for name, kw in [("GP=10 (as used)", dict(gp=10)), ("GP=1", dict(gp=1)), ("GP=0.1", dict(gp=0.1)), ("GP=0", dict(gp=0)),
                 ("GP=10 + obs-norm", dict(gp=10, obs_norm=True)), ("GP=0, state-only", dict(gp=0, use_act=False)), ("GP=10, state-only", dict(gp=10, use_act=False))]:
    acc, gap, sd = train_disc(**kw)
    print(f"  {name:20s} acc {acc:.3f} | crash-gap {gap:+.2f} | std {sd:.2f}")
