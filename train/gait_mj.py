#gait_mj.py  How clean does Mac walk
# Walks a checkpoint straight ahead on flat ground in plain MuJoCo and scores the gait: diagonal sync, step lift and how even it is, foot slip, body bounce and wobble. CPU only.
# usage (from MCFD/train): uv run --project ../../IsaacLab --extra importers python gait_mj.py <model.pt> [speeds m/s, comma list]
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from play_mj import policy, JOINTS, mac  # noqa: E402

DUR, SETTLE, DECIM = 10.0, 2.0, 20
TOUCH = 0.005      # m above the foot sphere's resting height counts as on the ground


def walk(act, v_cmd):
    m, d = mac.load()
    d.qpos[2] = mac.hip_height() + 0.02
    mujoco.mj_forward(m, d)
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    aid = np.array([m.actuator(j).id for j in JOINTS])
    hip, knee = mac.stand_angles()
    q0 = np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])
    body = m.body("body").id
    feet = [m.geom(f"{n}_foot").id for n in ("FL", "RR", "FR", "RL")]   # diagonal pairs next to each other
    r_foot = m.geom_size[feet[0]][0]
    last, q_des = np.zeros(12), q0.copy()
    down, z, rp, slip, peak, lifts = [], [], [], [[] for _ in feet], np.zeros(4), [[] for _ in feet]
    prev_on = np.ones(4, bool)
    for i in range(int(DUR / m.opt.timestep)):
        R = d.xmat[body].reshape(3, 3)
        g = R.T @ [0, 0, -1.0]
        if g[2] > -0.7:
            return None
        if i % DECIM == 0:
            obs = np.concatenate([d.qvel[3:6], g, [v_cmd, 0, 0], d.qpos[qa] - q0, d.qvel[da], last])
            last = np.clip(act(obs, d.time), -100, 100)
            q_des = q0 + 0.25 * last
        tgt = np.zeros(m.nu)
        tgt[aid] = q_des
        mac.drive(m, d, tgt)
        mujoco.mj_step(m, d)
        if i * m.opt.timestep < SETTLE:
            continue
        h = np.array([d.geom_xpos[f][2] - r_foot for f in feet])
        on = h < TOUCH
        peak = np.maximum(peak, h)
        for k in range(4):
            if on[k] and not prev_on[k]:          # landed: log that swing's top height
                lifts[k].append(peak[k])
                peak[k] = 0.0
            if on[k]:
                v = np.zeros(6)
                mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_GEOM, feet[k], v, 0)
                slip[k].append(np.linalg.norm(v[3:5]))
        prev_on = on
        down.append(on)
        z.append(d.qpos[2])
        rp.append(np.degrees([np.arctan2(R[2, 1], R[2, 2]), np.arcsin(-R[2, 0])]))
    c = np.array(down)
    sync = np.mean((c[:, 0] == c[:, 1]) & (c[:, 2] == c[:, 3]) & (c[:, 0] != c[:, 2]))   # standing still scores 0 now
    ls = np.concatenate(lifts) if any(lifts) else np.zeros(1)
    rp = np.array(rp)
    per_leg = [(np.mean(lifts[k]) if lifts[k] else 0.0, np.mean(slip[k]) if slip[k] else 0.0) for k in range(4)]
    allslip = np.concatenate([np.array(x) for x in slip if x]) if any(slip) else np.zeros(1)
    return dict(per_leg=per_leg, sync=sync, lift=ls.mean(), lift_sd=ls.std(), slip=allslip.mean(),
                bounce=np.std(z), roll=np.sqrt(np.mean(rp[:, 0] ** 2)), pitch=np.sqrt(np.mean((rp[:, 1] - rp[:, 1].mean()) ** 2)),
                steps=len(ls) / (DUR - SETTLE) / 4)


def main():
    ck = sys.argv[1]
    speeds = [float(s) for s in sys.argv[2].split(",")] if len(sys.argv) > 2 else [0.7, 1.4, 2.8]
    act = policy(ck)
    print(f"{os.path.basename(ck)}   (Spot-ish clean: sync ~1.0, lift even, slip ~0, bounce < 1 cm, roll/pitch < 2 deg)")
    print("  km/h | diag sync | lift cm (+-sd) | slip m/s | bounce cm | roll deg | pitch deg | steps/s per leg")
    for v in speeds:
        r = walk(act, v)
        if r is None:
            print(f"  {v * 3.6:4.1f} | FELL")
            continue
        print(f"  {v * 3.6:4.1f} | {r['sync']:9.2f} | {r['lift'] * 100:5.1f} (+-{r['lift_sd'] * 100:3.1f}) | {r['slip']:8.2f} | "
              f"{r['bounce'] * 100:9.2f} | {r['roll']:8.1f} | {r['pitch']:9.1f} | {r['steps']:4.1f}")
        print("         per leg lift cm / slip m/s: " + "  ".join(f"{n} {l * 100:4.1f}/{s:4.2f}" for n, (l, s) in zip(("FL", "RR", "FR", "RL"), r["per_leg"])))


if __name__ == "__main__":
    main()
