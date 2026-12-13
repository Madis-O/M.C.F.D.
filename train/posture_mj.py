#posture_mj.py  Body height, pitch and where the feet land vs their hips
# Walks a checkpoint straight in plain MuJoCo: crouch, nose up/down, and feet propped behind the hips show up here. CPU only.
# usage (from MCFD/train): uv run --project ../../IsaacLab --extra importers python posture_mj.py <model.pt> <speed m/s>
import os, sys, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from play_mj import policy, JOINTS, mac
ck, v = sys.argv[1], float(sys.argv[2])
act = policy(ck); m, d = mac.load(); d.qpos[2] = mac.hip_height() + 0.02; mujoco.mj_forward(m, d)
qa = np.array([m.joint(j).qposadr[0] for j in JOINTS]); da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
aid = np.array([m.actuator(j).id for j in JOINTS]); hip, knee = mac.stand_angles()
q0 = np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])
b = m.body("body").id; last = np.zeros(12); qd = q0.copy(); P, H, FX = [], [], []
for i in range(10000):
    R = d.xmat[b].reshape(3, 3); g = R.T @ [0, 0, -1.0]
    if i % 20 == 0:
        last = np.clip(act(np.concatenate([d.qvel[3:6], g, [v, 0, 0], d.qpos[qa] - q0, d.qvel[da], last]), d.time), -100, 100); qd = q0 + 0.25 * last
    t = np.zeros(m.nu); t[aid] = qd; mac.drive(m, d, t); mujoco.mj_step(m, d)
    if d.time > 2:
        P.append(np.degrees(np.arcsin(-R[2, 0]))); H.append(d.qpos[2])
        FX.append([(R.T @ (d.geom_xpos[m.geom(n + "_foot").id] - d.xpos[b]))[0] - sx * mac.HIP_X for n, sx, _ in mac.LEGS])
FX = np.array(FX)
print(f"{os.path.basename(ck)} {v*3.6:.0f} km/h: pitch mean {np.mean(P):+.1f} deg (+ = nose down), body height {np.mean(H):.3f} m (stand {mac.hip_height()+0.02:.3f})")
print("  foot x vs own hip, mean (min..max) cm, + = ahead: " + "  ".join(f"{n} {FX[:,k].mean()*100:+.0f} ({FX[:,k].min()*100:+.0f}..{FX[:,k].max()*100:+.0f})" for k, (n, _, _) in enumerate(mac.LEGS)))
