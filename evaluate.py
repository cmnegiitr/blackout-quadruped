"""Same robots, same faults, same moments: how often does each brain stay on its feet?

    python evaluate.py            writes results.json

"lit" repeats the shoves with every sensor working, as a control. Each trial: walk at 0.6 m/s for 3 s, then the chosen sensors go dead for a set time. In the "shove"
trials a sideways push lands 0.3 s after the blackout starts. The sensors come back and the robot has 3 s
to steady itself. A trial counts as survived if the robot never falls."""
import argparse, json
import numpy as np, torch
from env import DT, Walkers
from train import Actor

LENGTHS = [0, 0.5, 1, 2, 3, 4, 6, 8, 10]


def load(kind, seed, path=None):
    a = Actor(kind); a.load_state_dict(torch.load(path or f"runs/{kind}_{seed}/actor.pt")); return a.eval()


@torch.no_grad()
def trial(actor, n, length, fault="both", push=0.0, vx=0.6, seed=99, wipe=False, cut_at=3.0, after=3.0):
    env = Walkers(n, seed, train=False)
    env.cmd[:] = (vx, 0, 0)
    env.state[:, 8:20] += np.random.default_rng(seed).uniform(-.05, .05, (n, 12))
    obs, _ = env.observe()
    h, fallen = torch.zeros(n, actor.h), np.zeros(n, bool)
    r = np.random.default_rng(seed + 1)
    start = (cut_at / DT + r.integers(0, 25, n)).astype(int)     # cut at different points of the stride
    side = r.choice([-1, 1], n)
    end = int((cut_at + 0.5 + length + after) / DT)
    speed = []
    for t in range(end):
        cut = t == start
        k = int(length / DT)
        if fault in ("both", "imu"): env.dead[cut, 0] = k
        if fault in ("both", "joints"): env.dead[cut, 1] = k
        if wipe: h[torch.from_numpy(cut)] = 0
        if push: 
            p = t == start + int(0.3 / DT); env.state[p, 21] += side[p] * push
        if cut.any() : obs, _ = env.observe()
        mu, h = actor(torch.from_numpy(obs), h)
        (_, _), _, fell, _ = env.step(mu.numpy().astype(float))
        fallen |= fell
        obs, _ = env.observe()
        dark = (t > start) & (t <= start + k) & ~fallen
        if dark.any(): speed.append(np.abs(env.vel[dark, 0] - vx).mean())
        bad = ~np.isfinite(env.state).all(1); env.state[bad] = 0; env.state[bad, 4] = 1; env.state[bad, 3] = .3
    return 100 * float(1 - fallen.mean()), float(np.mean(speed)) if speed else 0.0


KINDS = ("reflex", "memory")
SHOVES = [0, 0.4, 0.8, 1.2, 1.6, 2.0, 2.4]

if __name__ == "__main__":
    p = argparse.ArgumentParser(); p.add_argument("--seeds", type=int, nargs="+", default=[0]); p.add_argument("--n", type=int, default=200)
    a = p.parse_args(); torch.set_num_threads(1)
    res = dict(n=a.n, seeds=a.seeds, shoves=SHOVES)
    path = lambda k, s: f"runs/{k}_{s}/actor.pt"
    tests = dict(dark=lambda k, s: [trial(load(k, s, path(k, s)), a.n, 4, "both", v) for v in SHOVES],
                 lit=lambda k, s: [trial(load(k, s, path(k, s)), a.n, 4, "off", v) for v in SHOVES])
    for name, run in tests.items():
        res[name] = {}
        for k in KINDS:
            rows = [run(k, s) for s in a.seeds]
            res[name][k] = dict(survived=[[round(x[0], 1) for x in r] for r in rows], speed_error=[[round(x[1], 2) for x in r] for r in rows])
            print(f"{name:6s}{k:8s}", res[name][k], flush=True)
    json.dump(res, open("results.json", "w"))
