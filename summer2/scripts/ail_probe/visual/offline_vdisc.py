"""Offline visual discriminator test: expert frames vs BC-init stochastic rollouts."""
import sys; sys.path.insert(0, ".")
import numpy as np, torch
from torch import nn
from pathlib import Path
from src.dataset import VisualEpisodeDataset, read_manifest
from src.env import NavEnv
from src.models import GaussianActorCritic, StateActionDiscriminator
from scripts.train_gail import initialize_actor_from_bc, observation_tensor
torch.set_num_threads(4); torch.manual_seed(0); np.random.seed(0)
dev = torch.device("cpu")
_, recs = read_manifest("data/expert_train"); ds = VisualEpisodeDataset("data/expert_train", recs)
idx = np.random.permutation(len(ds))[:8000]
EI = torch.stack([ds[i][0] for i in idx]); EA = torch.stack([torch.as_tensor(ds[i][1]) for i in idx]).float()
ac = GaussianActorCritic(image_channels=3, action_dim=2, action_scale=1.0, feature_dim=256)
initialize_actor_from_bc(ac, Path("runs/bc_s42/checkpoint_best.pt"), dev, -2.0); ac.eval()
env = NavEnv(); PI, PA, TTC, outs = [], [], [], []
for s in range(70):
    o, _ = env.reset(seed=35000 + s, num_obstacles=5); ep = []
    while True:
        with torch.no_grad(): a, *_ = ac.sample(observation_tensor(o, dev))
        a = a[0].numpy(); ep.append((observation_tensor(o, dev)[0], torch.from_numpy(a.copy())))
        o, _, term, trunc, info = env.step(a)
        if term or trunc: break
    outs.append(info["outcome"]); n = len(ep)
    TTC += list(n - np.arange(n)) if info["outcome"] == "collision" else [10**4] * n
    PI += [e[0] for e in ep]; PA += [e[1] for e in ep]
PI, PA, TTC = torch.stack(PI), torch.stack(PA).float(), np.array(TTC)
print(f"BC-init stochastic rollouts: success {np.mean([o=='success' for o in outs]):.2f}, {len(PI)} frames; expert frames {len(EI)}")
print(f"action norms: expert mean {EA.norm(dim=1).mean():.3f} max {EA.norm(dim=1).max():.3f} | policy mean {PA.norm(dim=1).mean():.3f}, frac>1 {(PA.norm(dim=1)>1).float().mean():.3f}")

def shift(x, pad=4):
    n = x.shape[0]; x = nn.functional.pad(x, (pad,)*4, mode="replicate")
    ox, oy = np.random.randint(0, 2*pad+1, n), np.random.randint(0, 2*pad+1, n)
    return torch.stack([x[i, :, oy[i]:oy[i]+84, ox[i]:ox[i]+84] for i in range(n)])

def run(steps, aug=False, state_only=False, action_only=False, gp=0.0, lr=1e-4):
    torch.manual_seed(0)
    te, he = np.arange(0, 6400), np.arange(6400, len(EI)); cut = int(.8 * len(PI)); tp, hp = np.arange(cut), np.arange(cut, len(PI))
    D = StateActionDiscriminator(image_channels=3, action_dim=2, feature_dim=256); opt = torch.optim.Adam(D.parameters(), lr)
    def f(img, act):
        if state_only: act = act * 0
        if action_only: img = img * 0
        return D(img, act)
    for _ in range(steps):
        e, p = np.random.choice(te, 128), np.random.choice(tp, 128)
        ei, pi = EI[e], PI[p]
        if aug: ei, pi = shift(ei), shift(pi)
        if gp: ei = ei.clone().requires_grad_(True)
        le, lp = f(ei, EA[e]), f(pi, PA[p])
        loss = nn.functional.binary_cross_entropy_with_logits(le, torch.ones_like(le)) + nn.functional.binary_cross_entropy_with_logits(lp, torch.zeros_like(lp))
        if gp: loss = loss + gp * torch.autograd.grad(le.sum(), ei, create_graph=True)[0].pow(2).flatten(1).sum(1).mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(D.parameters(), 1.0); opt.step()
    D.eval()
    with torch.no_grad():
        le = torch.cat([f(EI[he[i:i+512]], EA[he[i:i+512]]) for i in range(0, len(he), 512)])
        lp = torch.cat([f(PI[hp[i:i+512]], PA[hp[i:i+512]]) for i in range(0, len(hp), 512)])
        r = torch.cat([f(PI[i:i+512], PA[i:i+512]) for i in range(0, len(PI), 512)]).numpy()
    acc = 0.5 * ((le > 0).float().mean() + (lp < 0).float().mean()).item()
    near, far = TTC <= 5, TTC > 30
    return acc, r[near].mean() - r[far].mean(), r.std()

print("variant | held-out balanced acc | crash gap (logit) | logit std")
for name, kw in [("as trained: 160 steps", dict(steps=160)), ("1500 steps", dict(steps=1500)),
                 ("1500 + random shift", dict(steps=1500, aug=True)), ("1500 state-only", dict(steps=1500, state_only=True)),
                 ("1500 action-only", dict(steps=1500, action_only=True)), ("1500 + shift + GP10", dict(steps=1500, aug=True, gp=10.0))]:
    acc, gap, sd = run(**kw); print(f"  {name:24s} acc {acc:.3f} | gap {gap:+.2f} | std {sd:.2f}", flush=True)
