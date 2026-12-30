"""Many Go1 robots walking at once on the CPU, with sensors that can fail."""
import copy
import mujoco
import numpy as np
from mujoco import rollout

HOME = np.array([0.0, 0.85, -1.7] * 4)
SCALE = 0.35
DECIM, DT = 5, 0.02
NOBS, NPRIV = 47, 47 + 3 + 1 + 4 + 45 - 12
IMU, JOINTS = slice(0, 6), slice(6, 30)


def quat_inv_rot(q, v):
    w, u = q[:, :1], -q[:, 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


class Walkers:
    def __init__(self, n, seed=0, train=True, xml="blackout.xml", threads=2, randomise=True):
        self.n, self.train, self.rng = n, train, np.random.default_rng(seed)
        base = mujoco.MjModel.from_xml_path(xml)
        self.models = []
        for _ in range(n):
            m = copy.copy(base)
            if randomise:
                for i in range(m.ngeom):
                    if m.geom(i).name in ("FR", "FL", "RR", "RL"):
                        m.geom_friction[i, 0] = 0
                mu = self.rng.uniform(0.45, 1.1)
                for f in ("FR", "FL", "RR", "RL"):
                    m.geom_friction[m.geom(f).id, 0] = mu
                m.body_mass[1] *= self.rng.uniform(0.85, 1.25)
            self.models.append(m)
        self.m = base
        self.pool = rollout.Rollout(nthread=threads)
        self.datas = [mujoco.MjData(base) for _ in range(threads)]
        self.ns = mujoco.mj_stateSize(base, mujoco.mjtState.mjSTATE_FULLPHYSICS)
        self.state = np.zeros((n, self.ns))
        self.t = np.zeros(n, int)
        self.act = np.zeros((n, 12)); self.prev = np.zeros((n, 12))
        self.cmd = np.zeros((n, 3))
        self.air = np.zeros((n, 4))
        self.dead = np.zeros((n, 2), int)           # control steps each sensor group stays dead
        self.max_t = 600
        self.gains = self.rng.uniform(0.0, 1.0, n)
        self.reset(np.ones(n, bool))
        self.t = self.rng.integers(0, self.max_t, n) if train else self.t
        self.sens = np.zeros((n, base.nsensordata))
        self.sens[:, [2, 8, 14, 20]] = 0.02

    @property
    def qpos(self): return self.state[:, 1:20]
    @property
    def qvel(self): return self.state[:, 20:38]

    def reset(self, who):
        k = int(who.sum())
        if not k: return
        r = self.rng
        s = np.zeros((k, self.ns))
        s[:, 3] = 0.31
        yaw = r.uniform(-np.pi, np.pi, k) if self.train else np.zeros(k)
        s[:, 4], s[:, 7] = np.cos(yaw / 2), np.sin(yaw / 2)
        s[:, 8:20] = HOME + r.uniform(-0.12, 0.12, (k, 12))
        if self.train:
            s[:, 20:26] = r.uniform(-0.3, 0.3, (k, 6))
        self.state[who] = s
        for a in (self.act, self.prev, self.air, self.dead): a[who] = 0
        self.t[who] = 0
        self.new_command(who)

    def new_command(self, who):
        k = int(who.sum())
        c = np.stack([self.rng.uniform(-0.2, 1.0, k), np.zeros(k), self.rng.uniform(-0.8, 0.8, k)], 1)
        c[self.rng.random(k) < 0.3, 2] = 0
        c[self.rng.random(k) < 0.08] = 0
        self.cmd[who] = c

    def observe(self):
        q = self.qpos
        self.grav = quat_inv_rot(q[:, 3:7], np.tile([0.0, 0, -1], (self.n, 1)))
        self.gyro = self.qvel[:, 3:6]
        self.vel = quat_inv_rot(q[:, 3:7], self.qvel[:, :3])
        clean = np.concatenate([self.grav, self.gyro * 0.25, q[:, 7:] - HOME, self.qvel[:, 6:] * 0.05], 1)
        noisy = clean.copy()
        if self.train:
            r = self.rng
            noisy += np.concatenate([r.uniform(-.04, .04, (self.n, 3)), r.uniform(-.04, .04, (self.n, 3)),
                                     r.uniform(-.02, .02, (self.n, 12)), r.uniform(-.05, .05, (self.n, 12))], 1)
        ok = (self.dead <= 0).astype(float)
        noisy[:, IMU] *= ok[:, :1]; noisy[:, JOINTS] *= ok[:, 1:]
        obs = np.concatenate([noisy, self.act, self.cmd, ok], 1).astype(np.float32)
        self.contact = self.sens.reshape(self.n, 4, 6)[:, :, 2] < 0.026
        priv = np.concatenate([obs, self.vel, q[:, 2:3], self.contact, clean, self.air], 1).astype(np.float32)
        return obs, priv

    def step(self, action):
        r = self.rng
        a = np.clip(action, -4, 4)
        self.prev, self.act = self.act, a
        ctrl = np.clip(HOME + SCALE * a, self.m.actuator_ctrlrange[:, 0], self.m.actuator_ctrlrange[:, 1])
        states, sens = self.pool.rollout(self.models, self.datas, self.state, np.repeat(ctrl[:, None], DECIM, 1))
        self.state = states[:, -1].copy(); self.sens = sens[:, -1].copy()
        self.t += 1; self.dead = np.maximum(self.dead - 1, 0)
        obs0 = self.observe()
        up = -self.grav[:, 2]
        fell = (up < 0.5) | (self.qpos[:, 2] < 0.15) | ~np.isfinite(self.state).all(1)
        rew = self.reward(up, fell, ctrl) if self.train else np.zeros(self.n)
        timeout = (self.t >= self.max_t) & ~fell if self.train else np.zeros(self.n, bool)
        done = fell | timeout
        if self.train:
            self.reset(done)
            self.new_command((r.random(self.n) < DT / 6) & ~done)
            push = r.random(self.n) < DT / 4
            k = int(push.sum())
            ang, mag = r.uniform(0, 2 * np.pi, k), r.uniform(0, 1.0, k)
            self.state[push, 20] += mag * np.cos(ang); self.state[push, 21] += mag * np.sin(ang)
            # faults: about every 4 s, 0.1 to 4 s long, one sensor group or both
            f = (r.random(self.n) < DT / 4) & (self.dead.max(1) == 0) & (self.gains > 0.1)
            k = int(f.sum())
            kind, long = r.integers(0, 4, k), (r.uniform(0.1, 4.0, k) / DT).astype(int)
            self.dead[f] = np.stack([np.where(kind != 1, long, 0), np.where(kind != 0, long, 0)], 1)
        return obs0, rew.astype(np.float32), fell, timeout

    def reward(self, up, fell, ctrl):
        s = self.sens.reshape(self.n, 4, 6)
        moving = np.linalg.norm(self.cmd, axis=1) > 0.1
        land = self.contact & (self.air > 0)
        airt = ((np.minimum(self.air, 0.35) - 0.15) * land).sum(1) * moving
        self.air = np.where(self.contact, 0, self.air + DT)
        c = self.contact
        trot = (c[:, 0] == c[:, 3]) & (c[:, 1] == c[:, 2]) & (c[:, 0] != c[:, 1])
        slip = ((s[:, :, 3:5] ** 2).sum(2) * c).sum(1)
        hspeed = np.sqrt((s[:, :, 3:5] ** 2).sum(2))
        clear = (np.abs(s[:, :, 2] - 0.09) * hspeed * ~c).sum(1)
        ev = ((self.cmd[:, :2] - self.vel[:, :2]) ** 2).sum(1)
        ew = (self.cmd[:, 2] - self.gyro[:, 2]) ** 2
        dq = self.qpos[:, 7:] - HOME
        torque = np.clip(45 * (ctrl - self.qpos[:, 7:]), -30, 30)
        total = (1.5 * np.exp(-ev / 0.12) + 0.75 * np.exp(-ew / 0.2) + 0.35 * trot * moving + 3.0 * airt
                 - 1.5 * self.vel[:, 2] ** 2 - 0.04 * (self.gyro[:, :2] ** 2).sum(1) - 3.0 * (self.grav[:, :2] ** 2).sum(1)
                 - 0.0002 * (torque ** 2).sum(1) - 0.012 * ((self.act - self.prev) ** 2).sum(1)
                 - 0.12 * slip - 0.6 * clear - 0.25 * (dq[:, ::3] ** 2).sum(1) - 0.06 * (dq ** 2).sum(1)
                 - 10 * np.abs(self.qpos[:, 2] - 0.28) ** 2 - 0.4 * (np.abs(dq).sum(1)) * ~moving * 0.3 + 0.3)
        return np.maximum(total, -1.0) * 0.1 - 2.0 * fell
