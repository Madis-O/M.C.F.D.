#growth.py  One mp4 of Mac learning: same course for several checkpoints, back to back
# Each checkpoint: stand, 5 km/h, 10 km/h, shove, crab, reverse, spin. Plain MuJoCo, labels burnt in, ffmpeg from MCFD's .venv (imageio-ffmpeg).
# run AFTER training, not during. usage (from MCFD/train): uv run --project ../../IsaacLab --extra importers python growth.py out.mp4 label=model.pt [label=model.pt ...]
import os
import sys
import glob
import time
import subprocess
import numpy as np
import mujoco
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from play_mj import policy, JOINTS, mac  # noqa: E402

FPS, W, H = 30, 960, 540
COURSE = [((0, 0, 0), 2.0, "stand"), ((1.4, 0, 0), 3.0, "walk"), ((2.8, 0, 0), 4.0, "run"), ((0, 0.8, 0), 3.0, "crab"),
          ((-1.0, 0, 0), 3.0, "reverse"), ((0, 0, 1.5), 3.0, "spin")]   # (vx, vy, yaw rate), seconds, name
SHOVE_AT, SHOVE = 7.5, 1.0                        # s, m/s sideways
DECIM = 20
TERRAIN = os.environ.get("TERRAIN", "")   # TERRAIN=stairs or blocks
FFMPEG = glob.glob(os.path.join(HERE, "..", ".venv", "Lib", "site-packages", "imageio_ffmpeg", "binaries", "ffmpeg*.exe"))


def font(size):
    try:
        return ImageFont.truetype("arial.ttf", size)
    except OSError:
        return ImageFont.load_default()


def clip(label, ck, frame_dir, n0):
    act = policy(ck)
    if TERRAIN:
        import terrain_mj
        m, d = terrain_mj.load(TERRAIN)
    else:
        m, d = mac.load()
    d.qpos[2] = mac.hip_height() + 0.02
    mujoco.mj_forward(m, d)
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    aid = np.array([m.actuator(j).id for j in JOINTS])
    hip, knee = mac.stand_angles()
    q0 = np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])
    body = m.body("body").id
    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, body, 2.4, 135, -15
    big, small = font(34), font(22)
    last, q_des, n, fell, shoved = np.zeros(12), q0.copy(), n0, None, False
    total = sum(s for _, s, _ in COURSE)
    every = int(round(1 / (FPS * m.opt.timestep)))
    for i in range(int(total / m.opt.timestep)):
        t = i * m.opt.timestep
        acc, (v_cmd, _, name) = 0.0, COURSE[-1]
        for c, s, nm in COURSE:
            acc += s
            if t < acc:
                v_cmd, name = c, nm
                break
        R = d.xmat[body].reshape(3, 3)
        g = R.T @ [0, 0, -1.0]
        if fell is None and g[2] > -0.7:
            fell = t
        if i % DECIM == 0:
            obs = np.concatenate([d.qvel[3:6], g, list(v_cmd), d.qpos[qa] - q0, d.qvel[da], last])
            last = np.clip(act(obs, d.time), -100, 100)
            q_des = q0 + 0.25 * last
        if not shoved and t >= SHOVE_AT:
            d.qvel[1] += SHOVE
            shoved = True
        tgt = np.zeros(m.nu)
        tgt[aid] = q_des
        mac.drive(m, d, tgt)
        mujoco.mj_step(m, d)
        if i % every == 0:
            ren.update_scene(d, cam)
            img = Image.fromarray(ren.render())
            dr = ImageDraw.Draw(img)
            dr.text((20, 15), label, font=big, fill=(255, 255, 255))
            vb = R.T @ d.qvel[:3]                          # body frame, that's what the command means
            dr.text((20, 58), f"{name}: cmd fwd {v_cmd[0]:+.1f} side {v_cmd[1]:+.1f} m/s turn {v_cmd[2]:+.1f} rad/s", font=small, fill=(230, 230, 230))
            dr.text((20, 84), f"actual fwd {vb[0]:+.1f} side {vb[1]:+.1f} m/s turn {d.qvel[5]:+.1f} rad/s", font=small, fill=(200, 200, 200))
            if SHOVE_AT <= t < SHOVE_AT + 0.8:
                dr.text((20, 112), "SHOVE 1 m/s sideways", font=small, fill=(255, 120, 80))
            if fell is not None:
                dr.text((20, 112), f"FELL at {fell:.1f} s", font=small, fill=(255, 80, 80))
            img.save(os.path.join(frame_dir, f"{n:06d}.png"))
            n += 1
    print(f"  {label}: {'fell at %.1f s' % fell if fell is not None else 'stayed up'}", flush=True)
    return n


def main():
    if not FFMPEG:
        sys.exit("no ffmpeg: pip install imageio-ffmpeg into MCFD/.venv")
    out = os.path.abspath(sys.argv[1])
    frame_dir = os.path.join(HERE, "out", "frames_" + time.strftime("%H%M%S"))   # fresh dir each time, nothing gets wiped
    os.makedirs(frame_dir)
    n = 0
    for arg in sys.argv[2:]:
        label, ck = arg.split("=", 1)
        n = clip(label, ck, frame_dir, n)
    subprocess.run([FFMPEG[0], "-y", "-loglevel", "error", "-framerate", str(FPS), "-i", os.path.join(frame_dir, "%06d.png"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], check=True)
    print(f"-> {out}  ({n / FPS:.0f} s)")


if __name__ == "__main__":
    main()
