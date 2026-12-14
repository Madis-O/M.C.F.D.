#pilot.py  Drive Mac yourself in MuJoCo with a DualSense
# Opens the MuJoCo viewer, runs a trained policy in real time and feeds it your sticks as the velocity command.
# left stick = walk / crab, right stick = turn, R2 = sprint, Options = reset. no pad -> arrow keys + space.
# usage (from MCFD/train): MAC_KP=80,2 uv run --project ../../IsaacLab --extra importers python pilot.py keep/mac_rough_23700_kp80.pt
# TERRAIN=blocks or stairs for rough ground. don't run it while training, the viewer wants the GPU too
import os
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
import pygame
from play_mj import policy, JOINTS, mac, DECIM

V_FWD, V_BACK, V_SIDE, YAW = 2.8, 1.5, 1.0, 2.0   # what it trained for. 10 km/h cruise
V_SPRINT = 4.2                                     # R2 all the way = 15 km/h
DEAD = 0.08
# SDL's DualSense layout on windows. if a stick does the wrong thing, fix it here
AX_LX, AX_LY, AX_RX, AX_R2 = 0, 1, 2, 5
BTN_OPTIONS = 6


def dz(x):
    return 0.0 if abs(x) < DEAD else (x - np.sign(x) * DEAD) / (1 - DEAD)


class Pad:
    """sticks -> (vx, vy, yaw). keyboard fallback steps the command per key press"""

    def __init__(self):
        pygame.init()
        pygame.joystick.init()
        self.js = pygame.joystick.Joystick(0) if pygame.joystick.get_count() else None
        self.key_cmd = np.zeros(3)
        self.reset = False
        if self.js:
            print(f"pad: {self.js.get_name()}, {self.js.get_numaxes()} axes")
        else:
            print("no controller found, keyboard: arrows = speed/turn steps, space = stop. click the viewer first")

    def key(self, k):   # mujoco viewer key callback, glfw key codes
        step = {265: (0.5, 0, 0), 264: (-0.5, 0, 0), 263: (0, 0, 0.5), 262: (0, 0, -0.5)}.get(k)
        if step:
            self.key_cmd = np.clip(self.key_cmd + step, [-V_BACK, -V_SIDE, -YAW], [V_FWD, V_SIDE, YAW])
        elif k == 32:
            self.key_cmd[:] = 0
        print(f"cmd vx {self.key_cmd[0]:+.1f} m/s  yaw {self.key_cmd[2]:+.1f} rad/s")

    def read(self):
        if not self.js:
            return self.key_cmd.copy()
        pygame.event.pump()
        if self.js.get_button(BTN_OPTIONS):
            self.reset = True
        fwd = -dz(self.js.get_axis(AX_LY))                     # stick up is negative
        r2 = (self.js.get_axis(AX_R2) + 1) / 2                 # -1 released .. +1 full
        top = V_FWD + r2 * (V_SPRINT - V_FWD)
        vx = fwd * (top if fwd > 0 else V_BACK)
        return np.array([vx, -dz(self.js.get_axis(AX_LX)) * V_SIDE, -dz(self.js.get_axis(AX_RX)) * YAW])


def load_world():
    if os.environ.get("TERRAIN"):
        import terrain_mj
        return terrain_mj.load(os.environ["TERRAIN"])
    return mac.load()


def main():
    act = policy(sys.argv[1])
    pad = Pad()
    m, d = load_world()
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    act_id = np.array([m.actuator(j).id for j in JOINTS])
    hip, knee = mac.stand_angles()
    q0 = np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])
    body = m.body("body").id

    def reset():
        mujoco.mj_resetData(m, d)
        d.qpos[2] = mac.hip_height() + 0.02
        d.qpos[qa] = q0
        mujoco.mj_forward(m, d)

    reset()
    last, q_des = np.zeros(12), q0.copy()
    with mujoco.viewer.launch_passive(m, d, key_callback=pad.key) as v:
        v.cam.type, v.cam.trackbodyid, v.cam.distance, v.cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, body, 2.5, -15
        t0 = time.perf_counter() - d.time
        while v.is_running():
            if pad.reset:
                pad.reset = False
                reset()
                last[:] = 0
                t0 = time.perf_counter()
            cmd = pad.read()
            R = d.xmat[body].reshape(3, 3)
            obs = np.concatenate([d.qvel[3:6], R.T @ [0, 0, -1.0], cmd, d.qpos[qa] - q0, d.qvel[da], last])
            last = np.clip(act(obs, d.time), -100, 100)
            q_des = q0 + 0.25 * last
            tgt = np.zeros(m.nu)
            tgt[act_id] = q_des
            for _ in range(DECIM):                 # 20 x 1 ms physics per 50 Hz policy step
                mac.drive(m, d, tgt)
                mujoco.mj_step(m, d)
            v.sync()
            lag = d.time - (time.perf_counter() - t0)
            if lag > 0:
                time.sleep(lag)                    # real time, not faster


if __name__ == "__main__":
    main()
