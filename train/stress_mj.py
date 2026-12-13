#stress_mj.py  Try to knock Mac over in plain MuJoCo, count the falls
# CPU only, no rendering, safe next to a training run. Every episode: random speed command, a hard shove every few s, weaker motor, latency, friction roll. Prints the fall rate.
# usage (from MCFD/train): uv run --project ../../IsaacLab --extra importers python stress_mj.py <model.pt> [episodes] [max speed m/s] [push m/s]
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from play_mj import policy, JOINTS, mac  # noqa: E402

CK = sys.argv[1]
EPS = int(sys.argv[2]) if len(sys.argv) > 2 else 40
V_TOP = float(sys.argv[3]) if len(sys.argv) > 3 else 2.8
PUSH = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
EP_S, DECIM = 20.0, 20
TERRAIN = os.environ.get("TERRAIN", "")   # TERRAIN=blocks for rough ground
CLEAN = os.environ.get("CLEAN", "")   # comma list of knobs to switch off: mu,motor,lag,side  (to find what tips it)


def episode(act, rng):
    if TERRAIN:
        import terrain_mj
        m, d = terrain_mj.load(TERRAIN, seed=int(rng.integers(1 << 30)))
    else:
        m, d = mac.load()
    d.qpos[2] = mac.hip_height() + 0.02
    mu = rng.uniform(0.4, 1.0)
    mu = 1.0 if "mu" in CLEAN else mu
    m.geom_friction[:, 0] = mu
    strength = rng.uniform(0.85, 1.0)                     # only weaker, the real motor never gives more than 60
    strength = 1.0 if "motor" in CLEAN else strength
    lag = int(rng.integers(0, 21))                        # ms of action latency
    lag = 0 if "lag" in CLEAN else lag
    mujoco.mj_forward(m, d)
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    aid = np.array([m.actuator(j).id for j in JOINTS])
    hip, knee = mac.stand_angles()
    q0 = np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])
    body = m.body("body").id
    last, hist = np.zeros(12), [q0.copy()] * (lag + 1)
    cmd = np.array([rng.uniform(-1.5, V_TOP), rng.uniform(-1.0, 1.0), rng.uniform(-2.0, 2.0)])   # same spread as training now
    if "side" in CLEAN:
        cmd[1:] = 0
    next_push = rng.uniform(2, 5)
    tau_max = mac.TAU_MAX
    mac.TAU_MAX = tau_max * strength
    try:
        for i in range(int(EP_S / m.opt.timestep)):
            t = i * m.opt.timestep
            R = d.xmat[body].reshape(3, 3)
            g = R.T @ [0, 0, -1.0]
            if g[2] > -0.7 or d.xpos[body][2] < 0.2:   # on blocks the body sits higher, 0.2 still means lying down
                return t, mu, strength, lag, cmd[0]
            if i % DECIM == 0:
                obs = np.concatenate([d.qvel[3:6], g, cmd, d.qpos[qa] - q0, d.qvel[da], last])
                last = np.clip(act(obs, d.time), -100, 100)
            hist.append(q0 + 0.25 * last)                 # one entry per 1 ms physics step, so lag is really in ms
            if t >= next_push:                            # shove: set the body speed sideways/forward like Isaac does
                d.qvel[0] += rng.uniform(-PUSH, PUSH)
                d.qvel[1] += rng.uniform(-PUSH, PUSH)
                next_push = t + rng.uniform(3, 6)
            tgt = np.zeros(m.nu)
            tgt[aid] = hist[-1 - lag] if len(hist) > lag else hist[0]
            mac.drive(m, d, tgt)
            mujoco.mj_step(m, d)
            hist = hist[-(lag + 2):]
    finally:
        mac.TAU_MAX = tau_max
    return None, mu, strength, lag, cmd[0]


def main():
    act = policy(CK)
    rng = np.random.default_rng(0)
    falls = []
    for e in range(EPS):
        t, mu, s, lag, v = episode(act, rng)
        if t is not None:
            falls.append(f"  ep {e:3d}: fell at {t:4.1f} s  (cmd {v:.1f} m/s, friction {mu:.2f}, motor {s:.2f}, lag {lag} ms)")
    print(f"{os.path.basename(CK)}: {len(falls)}/{EPS} falls on {TERRAIN or 'flat'}, {EP_S:.0f} s each, speed up to {V_TOP} m/s, shoves +-{PUSH} m/s every 3-6 s")
    print("\n".join(falls) if falls else "  no falls")


if __name__ == "__main__":
    main()
