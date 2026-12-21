#reel.py  The README gif
# Cuts of the trained policy in the playground with the real topopt parts on: a spin round him standing, walking, crab walking, junk field, 10 cm stairs. CPU physics, one small gif.
# usage (from MCFD/train): MAC_KP=80,2 uv run --project ../../IsaacLab --extra importers python reel.py keep/mac_rough_23700_kp80.pt ../media/mac.gif
import sys
import numpy as np
import mujoco
from PIL import Image, ImageDraw
import terrain_mj
import parts_mj
from play_mj import policy, JOINTS, mac, DECIM
from growth import font

W, H, FPS = 480, 270, 15
# label, spawn x/y, heading (rad), command vx vy, seconds, camera azimuth, camera spin deg/s
CUTS = [("Mac, HEPHAESTUS parts on", -1.0, 0.0, 0.0, 0.0, 0.0, 5.0, 90, 60),
        ("walking, 5 km/h", -1.0, 0.0, 0.0, 1.4, 0.0, 4.5, 100),
        ("crab walk", 0.0, 2.0, 0.0, 0.0, -0.8, 4.0, 180),
        ("junk field", 2.0, -7.0, 0.0, 1.2, 0.0, 5.0, 120),
        ("10 cm stairs", 10.0, 7.0, 0.0, 1.6, 0.0, 6.0, 90)]


def cut(act, xml, label, x0, y0, head, vx, vy, secs, az, spin=0):
    m, d = terrain_mj.load("playground", xml=xml)
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    ai = np.array([m.actuator(j).id for j in JOINTS])
    hip, knee = mac.stand_angles()
    q0 = np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])
    d.qpos[0], d.qpos[1] = x0, y0
    d.qpos[3:7] = [np.cos(head / 2), 0, 0, np.sin(head / 2)]
    mujoco.mj_forward(m, d)
    body = m.body("body").id
    ren = mujoco.Renderer(m, H, W)
    cam = mujoco.MjvCamera()
    cam.type, cam.trackbodyid, cam.distance, cam.azimuth, cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, body, (1.5 if spin else 2.6), az, -18   # the spin is the parts shot, get close
    frames, last = [], np.zeros(12)
    for s in range(int(secs * 50)):
        R = d.xmat[body].reshape(3, 3)
        yaw = np.arctan2(R[1, 0], R[0, 0])
        w = np.clip(-2.0 * (yaw - head), -1, 1)            # hold the heading, keeps the shot straight
        obs = np.concatenate([d.qvel[3:6], R.T @ [0, 0, -1.0], [vx, vy, w], d.qpos[qa] - q0, d.qvel[da], last])
        last = np.clip(act(obs, d.time), -100, 100)
        tgt = np.zeros(m.nu)
        tgt[ai] = q0 + 0.25 * last
        for _ in range(DECIM):
            mac.drive(m, d, tgt)
            mujoco.mj_step(m, d)
        if s % (50 // FPS) == 0 and s > 15:                # skip the first 0.3 s, he's still settling
            cam.azimuth = az + spin * d.time
            ren.update_scene(d, cam)
            im = Image.fromarray(ren.render())
            ImageDraw.Draw(im).text((12, 10), label, fill=(255, 255, 255), font=font(20))
            frames.append(im)
    return frames


def main():
    act = policy(sys.argv[1])
    xml = parts_mj.mjcf()
    frames = [f for c in CUTS for f in cut(act, xml, *c)]
    # one palette for the whole gif, per-frame palettes made the white parts go yellow in some cuts
    sheet = Image.new("RGB", (W, H * 8))
    for i, f in enumerate(frames[::max(1, len(frames) // 8)][:8]):
        sheet.paste(f, (0, i * H))
    pal = sheet.quantize(colors=128, method=Image.Quantize.MEDIANCUT)
    frames = [f.quantize(palette=pal, dither=Image.Dither.NONE) for f in frames]
    frames[0].save(sys.argv[2], save_all=True, append_images=frames[1:], duration=1000 * (50 // FPS) // 50, loop=0, optimize=True)
    print(f"{len(frames)} frames -> {sys.argv[2]}")


if __name__ == "__main__":
    main()
