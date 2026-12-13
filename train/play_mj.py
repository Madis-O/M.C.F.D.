#play_mj.py  Watch a trained Mac policy in plain MuJoCo (mac.py), CPU only
# Loads an rsl_rl checkpoint, rebuilds the same 45 obs Isaac feeds it, drives mac.drive at 1 kHz, policy at 50 Hz. Renders a gif and prints speed per segment. Doubles as a sim2sim check.
# render after training, not during, keeps the GPU to itself. usage (from MCFD/train): uv run --project ../../IsaacLab --extra importers python play_mj.py <model.pt> [out.gif] [speeds m/s comma list]
import os
import sys
import numpy as np
import torch
from gait_clock import clock
import mujoco
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import mac  # noqa: E402
if os.environ.get("MAC_KP"):   # play a policy trained with other gains (MAC_KP=80,2). mac.py itself stays at its own KP/KD
    mac.KP, mac.KD = (float(x) for x in os.environ["MAC_KP"].split(","))

SEG = 4.0                         # s per speed segment
DECIM = 20                        # 1 ms physics, 50 Hz policy, same as Isaac
FPS, W, H = 20, 480, 270          # small gif, the laptop is busy training
JOINTS = [f"{l}_{j}" for l, _, _ in mac.LEGS for j in ("ab", "hip", "knee")]   # Isaac's order, from the train log


def policy(path):
    """act(obs45, t). a clock policy (47 inputs) gets the step clock tacked on"""
    sd = torch.load(path, map_location="cpu", weights_only=False)["actor_state_dict"]
    n_in = sd["mlp.0.weight"].shape[1]
    if n_in not in (45, 47):
        raise SystemExit(f"{path}: {n_in} inputs, expected 45 or 47 (with clock)")
    net = torch.nn.Sequential(torch.nn.Linear(n_in, 256), torch.nn.ELU(), torch.nn.Linear(256, 128), torch.nn.ELU(),
                              torch.nn.Linear(128, 128), torch.nn.ELU(), torch.nn.Linear(128, 12))
    net.load_state_dict({k[4:]: v for k, v in sd.items() if k.startswith("mlp.")})
    net.eval()
    def act(o, t):
        if n_in == 47:
            o = np.concatenate([o, clock(t)])
        return net(torch.as_tensor(o, dtype=torch.float32)).detach().numpy()
    return act


def main():
    # argv read here, not at import, stress_mj and growth import this file
    CK = sys.argv[1]
    OUT = sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "out", "mac_walk.gif")
    SPEEDS = [float(s) for s in (sys.argv[3] if len(sys.argv) > 3 else "0,1.4,2.8").split(",")]
    act = policy(CK)
    m, d = mac.load()
    d.qpos[2] = mac.hip_height() + 0.02
    mujoco.mj_forward(m, d)
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    act_id = np.array([m.actuator(j).id for j in JOINTS])
    hip, knee = mac.stand_angles()
    q0 = np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])
    body = m.body("body").id
    feet = [m.geom(f"{l}_foot").id for l, _, _ in mac.LEGS]

    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, body, 2.2, 135, -15
    frames, last, q_des = [], np.zeros(12), q0.copy()
    steps = int(SEG * len(SPEEDS) / m.opt.timestep)
    log = {v: [] for v in SPEEDS}
    peak_knee, foot_lift, fell = 0.0, 0.0, None
    ctrl = np.zeros(m.nu)
    for i in range(steps):
        t = i * m.opt.timestep
        v_cmd = SPEEDS[min(int(t // SEG), len(SPEEDS) - 1)]
        if i % DECIM == 0:
            R = d.xmat[body].reshape(3, 3)
            obs = np.concatenate([d.qvel[3:6], R.T @ [0, 0, -1.0], [v_cmd, 0, 0],
                                  d.qpos[qa] - q0, d.qvel[da], last])
            last = np.clip(act(obs, d.time), -100, 100)
            q_des = q0 + 0.25 * last
        tgt = np.zeros(m.nu)
        tgt[act_id] = q_des
        mac.drive(m, d, tgt)
        mujoco.mj_step(m, d)
        peak_knee = max(peak_knee, np.abs(d.ctrl[act_id[2::3]]).max())
        if t % SEG > 1.5:                                  # skip the speed-up part of each segment
            log[v_cmd].append((d.qvel[0], d.qvel[1]))
            foot_lift = max(foot_lift, max(d.geom_xpos[f][2] for f in feet) - 0.02)
        if fell is None and (R.T @ [0, 0, -1.0])[2] > -0.7:
            fell = t
        if i % int(1 / (FPS * m.opt.timestep)) == 0:
            ren.update_scene(d, cam)
            frames.append(Image.fromarray(ren.render()))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    frames[0].save(OUT, save_all=True, append_images=frames[1:], duration=int(1000 / FPS), loop=0)
    print(f"checkpoint {os.path.basename(CK)}, plain MuJoCo, {len(SPEEDS) * SEG:.0f} s")
    for v, xs in log.items():
        if xs:
            vx = np.mean([x for x, _ in xs])
            print(f"  cmd {v:4.1f} m/s ({v * 3.6:4.1f} km/h) -> actual {vx:5.2f} m/s ({vx * 3.6:4.1f} km/h)")
    print(f"  peak knee torque {peak_knee:.1f} Nm, highest foot lift {foot_lift * 100:.1f} cm, "
          f"{'FELL at %.1f s' % fell if fell is not None else 'stayed up'}")
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
