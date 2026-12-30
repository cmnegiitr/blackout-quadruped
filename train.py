"""PPO, written out in full. Three actors with the same body, sensors, faults, rewards and number of steps:
  none    acts only on its command and what it senses at this instant (feed-forward)
  reflex  the same, and it also sees its own previous command: 20 ms of memory (feed-forward)
  memory  the same as reflex, plus a recurrent GRU layer that carries a hidden state forward
The critic (used only in training) sees the true state for all three."""
import argparse, json, os, time
import numpy as np, torch, torch.nn as nn
from env import Walkers, NOBS


class Actor(nn.Module):
    def __init__(self, kind, h=128):
        super().__init__()
        self.kind, self.h = kind, h
        self.enc = nn.Linear(NOBS, h)
        self.mid = nn.GRUCell(h, h) if kind == "memory" else nn.Sequential(nn.Linear(h, 256), nn.ELU(), nn.Linear(256, h), nn.ELU())
        self.out = nn.Linear(h, 12)
        nn.init.orthogonal_(self.out.weight, 0.01); nn.init.zeros_(self.out.bias)
        self.logstd = nn.Parameter(torch.full((12,), -0.5))

    def forward(self, x, s):
        if self.kind == "none":
            x = torch.cat([x[..., :30], torch.zeros_like(x[..., 30:42]), x[..., 42:]], -1)
        z = nn.functional.elu(self.enc(x))
        if self.kind == "memory":
            s = self.mid(z, s); return self.out(s), s
        return self.out(self.mid(z)), s


def main():
    p = argparse.ArgumentParser()
    p.add_argument("kind", choices=["none", "reflex", "memory"]); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--steps", type=float, default=4.096e6); p.add_argument("--envs", type=int, default=128)
    p.add_argument("--threads", type=int, default=1); p.add_argument("--minutes", type=float, default=1e9)
    a = p.parse_args()
    torch.manual_seed(a.seed); torch.set_num_threads(a.threads)
    out = f"runs/{a.kind}_{a.seed}"; os.makedirs(out, exist_ok=True)
    N, T = a.envs, 40
    env = Walkers(N, a.seed, threads=a.threads)
    obs, priv = env.observe()
    actor = Actor(a.kind)
    critic = nn.Sequential(nn.Linear(priv.shape[1], 192), nn.ELU(), nn.Linear(192, 128), nn.ELU(), nn.Linear(128, 1))
    opt = torch.optim.Adam([dict(params=actor.parameters(), lr=5e-4), dict(params=critic.parameters(), lr=1e-3)])
    lr, h, gam, lam = 5e-4, torch.zeros(N, actor.h), 0.99, 0.95
    start, total, log, it = time.time(), 0, [], 0
    eplen, falls, ends, track = [], 0, 0, []
    while total < a.steps and time.time() - start < a.minutes * 60:
        O, P, A, L, R, D, V, M = [], [], [], [], [], [], [], []
        h0 = h.clone()
        with torch.no_grad():
            for _ in range(T):
                o, pv = torch.from_numpy(obs), torch.from_numpy(priv)
                mu, h = actor(o, h)
                dist = torch.distributions.Normal(mu, actor.logstd.exp())
                act = dist.sample()
                O.append(o); P.append(pv); A.append(act); L.append(dist.log_prob(act).sum(1)); V.append(critic(pv)[:, 0]); M.append(mu)
                tt = env.t.copy()
                (_, last_priv), rew, fell, timeout = env.step(act.numpy().astype(float))
                rew = torch.from_numpy(rew)
                if timeout.any():
                    rew = rew + gam * critic(torch.from_numpy(last_priv))[:, 0] * torch.from_numpy(timeout)
                done = torch.from_numpy(fell | timeout)
                falls += fell.sum(); ends += int(done.sum()); track.append(np.abs(env.cmd[:, 0] - env.vel[:, 0]).mean())
                R.append(rew); D.append(done.float()); h = h * (~done).float()[:, None]
                obs, priv = env.observe()
            v = critic(torch.from_numpy(priv))[:, 0]
        O, P, A, L, R, D, V, M = map(torch.stack, (O, P, A, L, R, D, V, M))
        adv, g = torch.zeros_like(R), torch.zeros(N)
        for t in reversed(range(T)):
            nv = v if t == T - 1 else V[t + 1]
            g = R[t] + gam * nv * (1 - D[t]) - V[t] + gam * lam * (1 - D[t]) * g
            adv[t] = g
        ret = adv + V; adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        std_old = actor.logstd.exp().detach().clone()
        for _ in range(4):
            for idx in torch.randperm(N).chunk(4):
                s, mus = h0[idx], []
                if a.kind == "memory":
                    z = nn.functional.elu(actor.enc(O[:, idx]))
                    for t in range(T):
                        s = actor.mid(z[t], s); mus.append(s); s = s * (1 - D[t, idx])[:, None]
                    mu = actor.out(torch.stack(mus))
                else:
                    mu, _ = actor(O[:, idx], None)
                std = actor.logstd.exp()
                dist = torch.distributions.Normal(mu, std)
                lp = dist.log_prob(A[:, idx]).sum(2)
                ratio = (lp - L[:, idx]).exp()
                pg = -torch.min(ratio * adv[:, idx], ratio.clamp(0.8, 1.2) * adv[:, idx]).mean()
                vl = (critic(P[:, idx])[:, :, 0] - ret[:, idx]).pow(2).mean()
                loss = pg + vl - 0.004 * dist.entropy().sum(2).mean()
                with torch.no_grad():
                    kl = (torch.log(std / std_old) + (std_old ** 2 + (M[:, idx] - mu) ** 2) / (2 * std ** 2) - 0.5).sum(2).mean().item()
                lr = max(lr / 1.3, 6e-5) if kl > 0.02 else min(lr * 1.3, 1e-3) if kl < 0.005 else lr
                opt.param_groups[0]["lr"] = lr
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_([*actor.parameters(), *critic.parameters()], 1.0); opt.step()
        with torch.no_grad(): actor.logstd.clamp_(-2.3, 0.0)
        total += N * T; it += 1
        if it % 40 == 0:
            row = dict(steps=total, sps=int(total / (time.time() - start)), rew=round(float(R.mean()), 4), fall_pct=round(float(100 * falls / max(ends, 1)), 1),
                       fall_every_s=round(40 * T * N * 0.02 / max(int(falls), 1), 1), vx_err=round(float(np.mean(track)), 3), std=round(float(std.detach().mean()), 2), lr=round(lr, 5))
            falls = ends = 0; track = []; log.append(row); print(row, flush=True)
            torch.save(actor.state_dict(), f"{out}/actor.pt"); json.dump(log, open(f"{out}/log.json", "w"))
            if it % 200 == 0: torch.save(actor.state_dict(), f"{out}/actor_{total}.pt")
    torch.save(actor.state_dict(), f"{out}/actor.pt")


if __name__ == "__main__":
    main()
