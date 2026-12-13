#sprint_mj.py  How fast can Mac go, and what does it cost
# Ramps the forward command up in steps in plain MuJoCo, per step: steady speed, cost of transport, how close the joints run to no-load, torque^2 as a heat proxy. Stops at the first fall. CPU only.
# usage (from MCFD/train): uv run --project ../../IsaacLab --extra importers python sprint_mj.py <model.pt> [w_max rad/s, default mac.W_MAX] [top cmd m/s]
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from play_mj import policy, JOINTS, mac  # noqa: E402

SEG, SETTLE, DECIM = 5.0, 2.0, 20      # s per step, s ignored at the start of each step, policy every 20 ms
G = 9.81


def main():
    ck = sys.argv[1]
    if len(sys.argv) > 2:
        mac.W_MAX = float(sys.argv[2])     # mac.drive reads it every call, so this swaps the motor
    top = float(sys.argv[3]) if len(sys.argv) > 3 else 7.0
    cmds = np.arange(1.0, top + 1e-6, 0.5)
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
    mass = m.body_mass.sum()
    last, q_des = np.zeros(12), q0.copy()
    print(f"{os.path.basename(ck)}  motor no-load {mac.W_MAX:.1f} rad/s, cap {mac.TAU_MAX:.0f} Nm, mass {mass:.1f} kg")
    print("  cmd km/h | actual km/h | CoT  | mech W | peak |w|/no-load | tau^2 avg (heat proxy)")
    best = 0.0
    for v_cmd in cmds:
        vx, pw, wmax, t2, n = [], 0.0, 0.0, 0.0, 0
        for i in range(int(SEG / m.opt.timestep)):
            R = d.xmat[body].reshape(3, 3)
            g = R.T @ [0, 0, -1.0]
            if g[2] > -0.7:
                print(f"  {v_cmd * 3.6:8.1f} | FELL")
                print(f"top steady speed {best * 3.6:.1f} km/h ({best:.2f} m/s)")
                return
            if i % DECIM == 0:
                obs = np.concatenate([d.qvel[3:6], g, [v_cmd, 0, 0], d.qpos[qa] - q0, d.qvel[da], last])
                last = np.clip(act(obs, d.time), -100, 100)
                q_des = q0 + 0.25 * last
            tgt = np.zeros(m.nu)
            tgt[aid] = q_des
            mac.drive(m, d, tgt)
            mujoco.mj_step(m, d)
            if i * m.opt.timestep >= SETTLE:
                tau, w = d.ctrl[aid], d.qvel[da]
                vx.append((R.T @ d.qvel[:3])[0])
                pw += np.clip(tau * w, 0, None).sum()      # motors pushing, braking counted as free
                wmax = max(wmax, np.abs(w).max())
                t2 += (tau ** 2).sum()
                n += 1
        v = float(np.mean(vx))
        p = pw / n
        cot = p / (mass * G * max(v, 1e-3))
        best = max(best, v)
        print(f"  {v_cmd * 3.6:8.1f} | {v * 3.6:11.1f} | {cot:4.2f} | {p:6.0f} | {wmax / mac.W_MAX:16.2f} | {t2 / n:8.0f}")
    print(f"top steady speed {best * 3.6:.1f} km/h ({best:.2f} m/s), never fell up to cmd {top * 3.6:.0f} km/h")


if __name__ == "__main__":
    main()
