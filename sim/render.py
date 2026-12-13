"""
render.py: records the trot to sim/trot.mp4 without a window (EGL). for when the viewer fights you.
usage: python sim/render.py [speed] [period] [step height]   (same args as trot.py)
"""
import os
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np
import mujoco
import mac
import trot  # reuses the gait + args

W, H_PX, FPS, SECS = 960, 540, 30, 8
m, d = mac.load()
r = mujoco.Renderer(m, H_PX, W)
cam = mujoco.MjvCamera()
cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
cam.trackbodyid = m.body("body").id
cam.distance, cam.azimuth, cam.elevation = 1.8, 90, -12

frames = []
while d.time < SECS:
    mac.drive(m, d, trot.ctrl_at(m, d.time))
    mujoco.mj_step(m, d)
    if len(frames) < d.time * FPS:
        r.update_scene(d, cam)
        frames.append(r.render().copy())

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "trot.mp4")
import subprocess
p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H_PX}",
                      "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", out], stdin=subprocess.PIPE)
p.stdin.write(np.stack(frames).tobytes()); p.stdin.close(); p.wait()
print("wrote", out, f"({len(frames)} frames)")
