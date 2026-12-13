#legs_mj.py  Per-leg autopsy of a walking policy
# Walks a checkpoint straight in plain MuJoCo and, per leg: foot load, joint torque, time spent at the motor limit,
# joint range used, and whether the policy ASKS for a lift (target) vs what the leg actually does. CPU only.
# usage (from MCFD/train): uv run --project ../../IsaacLab --extra importers python legs_mj.py <model.pt> [speed m/s]
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from play_mj import policy, JOINTS, mac  # noqa: E402

DUR, SETTLE, DECIM = 10.0, 2.0, 20
LEG = ("FL", "FR", "RL", "RR")


def main():
    ck = sys.argv[1]
    v_cmd = float(sys.argv[2]) if len(sys.argv) > 2 else 1.4
    act = policy(ck)
    m, d = mac.load()
    d.qpos[2] = mac.hip_height() + 0.02
    mujoco.mj_forward(m, d)
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    aid = np.array([m.actuator(j).id for j in JOINTS])
    hip, knee = mac.stand_angles()
    q0 = np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])
    body = m.body("body").id
    foot = {n: m.geom(f"{n}_foot").id for n in LEG}
    col = {n: [JOINTS.index(f"{n}_{j}") for j in ("ab", "hip", "knee")] for n in LEG}
    last, q_des = np.zeros(12), q0.copy()
    log = {k: [] for k in ("fz", "tau", "sat", "q", "qdes", "h")}
    for i in range(int(DUR / m.opt.timestep)):
        R = d.xmat[body].reshape(3, 3)
        g = R.T @ [0, 0, -1.0]
        if g[2] > -0.7:
            print(f"fell at {d.time:.1f} s")
            break
        if i % DECIM == 0:
            obs = np.concatenate([d.qvel[3:6], g, [v_cmd, 0, 0], d.qpos[qa] - q0, d.qvel[da], last])
            last = np.clip(act(obs, d.time), -100, 100)
            q_des = q0 + 0.25 * last
        tgt = np.zeros(m.nu)
        tgt[aid] = q_des
        mac.drive(m, d, tgt)
        mujoco.mj_step(m, d)
        if d.time < SETTLE:
            continue
        fz = dict.fromkeys(LEG, 0.0)
        for c in range(d.ncon):
            con, fr = d.contact[c], np.zeros(6)
            mujoco.mj_contactForce(m, d, c, fr)
            for n in LEG:
                if foot[n] in (con.geom1, con.geom2):
                    fz[n] += fr[0]
        tau, w = d.ctrl[aid], d.qvel[da]
        hi = np.clip(mac.TAU_MAX * (1 - w / mac.W_MAX), -mac.TAU_MAX, mac.TAU_MAX)
        lo = np.clip(mac.TAU_MAX * (-1 - w / mac.W_MAX), -mac.TAU_MAX, mac.TAU_MAX)
        log["fz"].append([fz[n] for n in LEG])
        log["tau"].append(tau.copy())
        log["sat"].append((tau >= hi - 0.5) | (tau <= lo + 0.5))
        log["q"].append(d.qpos[qa].copy())
        log["qdes"].append(q_des.copy())
        log["h"].append([d.geom_xpos[foot[n]][2] - 0.02 for n in LEG])
    L = {k: np.array(v) for k, v in log.items()}
    print(f"{os.path.basename(ck)} at {v_cmd * 3.6:.1f} km/h, {len(L['h']) * m.opt.timestep:.1f} s logged")
    print("leg | load mean/peak N | stance % | knee |tau| mean/peak | hip |tau| mean | at limit % (ab hip knee) | "
          "knee range | hip range | foot peak cm | target knee range")
    for k, n in enumerate(LEG):
        a, hp, kn = col[n]
        st = L["fz"][:, k] > 1.0
        print(f"{n}  | {L['fz'][st, k].mean():5.0f} / {L['fz'][:, k].max():5.0f} | {st.mean() * 100:4.0f} | "
              f"{np.abs(L['tau'][:, kn]).mean():5.1f} / {np.abs(L['tau'][:, kn]).max():4.1f} | {np.abs(L['tau'][:, hp]).mean():5.1f} | "
              f"{L['sat'][:, a].mean() * 100:3.0f} {L['sat'][:, hp].mean() * 100:3.0f} {L['sat'][:, kn].mean() * 100:3.0f} | "
              f"{L['q'][:, kn].min():+.2f}..{L['q'][:, kn].max():+.2f} | {L['q'][:, hp].min():+.2f}..{L['q'][:, hp].max():+.2f} | "
              f"{L['h'][:, k].max() * 100:4.1f} | {L['qdes'][:, kn].min():+.2f}..{L['qdes'][:, kn].max():+.2f}")
    print(f"stand pose: hip {hip:+.2f}, knee {knee:+.2f}. knee limit -2.60..0.00, hip -1.80..1.80")


if __name__ == "__main__":
    main()
