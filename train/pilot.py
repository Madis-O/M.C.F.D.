#pilot.py  Drive Mac yourself in MuJoCo with a DualSense
# Opens the MuJoCo viewer, runs a trained policy in real time, your pad is the velocity command. same scheme as the real Mac:
# hold PS = wake up + stand, tap PS = sit down + off, Triangle = kill, R2 = forward, L2 = backward, left stick = turn.
# pad drops out = Mac sits down by itself (~5 s). Options = respawn, sim only. no pad -> arrow keys + space, no safety stuff.
# usage (from MCFD/train): MAC_KP=80,2 uv run --project ../../IsaacLab --extra importers python pilot.py keep/mac_rough_23700_kp80.pt
# TERRAIN=playground for the test lap, blocks or stairs for plain rough ground. don't run it while training, the viewer wants the GPU too
import os
import sys
import time
import numpy as np
import mujoco
import mujoco.viewer
import pygame
from play_mj import policy, JOINTS, mac, DECIM

V_FWD, V_BACK, YAW = 2.8, 1.5, 2.0   # full R2 = 10 km/h, the goal. full L2 = 1.5 m/s back
DEAD = 0.08
WAKE_HOLD = 1.0                      # s holding PS before it stands up, no accidental wake ups
STAND_S, SETTLE_S, SIT_S = 2.0, 1.0, 4.0   # stand up 2 s. sit down: stop 1 s, fold 4 s = the ~5 s shutdown
SIT_EXT = 0.4                        # legs at 40% length = sitting
# SDL's DualSense layout on windows. if something does the wrong thing, fix it here
AX_LX, AX_L2, AX_R2 = 0, 4, 5
BTN_TRIANGLE, BTN_PS, BTN_OPTIONS = 3, 5, 6


def dz(x):
    return 0.0 if abs(x) < DEAD else (x - np.sign(x) * DEAD) / (1 - DEAD)


class Pad:
    """pad -> command + button events. keyboard fallback steps the command per key press"""

    def __init__(self):
        pygame.init()
        pygame.joystick.init()
        self.js = pygame.joystick.Joystick(0) if pygame.joystick.get_count() else None
        self.key_cmd = np.zeros(3)
        self.ps_down = None   # when PS went down
        self.lost = False     # pad dropped out, pick it back up when it reconnects
        self.events = set()   # wake, sleep, kill, respawn, lost
        if self.js:
            print(f"pad: {self.js.get_name()}. hold PS to wake Mac up")
        else:
            print("no controller found, keyboard: arrows = speed/turn steps, space = stop. click the viewer first")

    def key(self, k):   # mujoco viewer key callback, glfw key codes
        step = {265: (0.5, 0, 0), 264: (-0.5, 0, 0), 263: (0, 0, 0.5), 262: (0, 0, -0.5)}.get(k)
        if step:
            self.key_cmd = np.clip(self.key_cmd + step, [-V_BACK, 0, -YAW], [V_FWD, 0, YAW])
        elif k == 32:
            self.key_cmd[:] = 0
        print(f"cmd vx {self.key_cmd[0]:+.1f} m/s  yaw {self.key_cmd[2]:+.1f} rad/s")

    def poll(self):
        for e in pygame.event.get():
            if e.type == pygame.JOYDEVICEADDED and self.js is None and self.lost:
                self.js, self.lost = pygame.joystick.Joystick(e.device_index), False
                print("pad back. hold PS to wake Mac up")
            elif e.type == pygame.JOYDEVICEREMOVED and self.js:
                self.lost = True
                self.js = None
                self.events.add("lost")
                print("!!! controller lost, Mac sits down")
            elif e.type == pygame.JOYBUTTONDOWN:
                if e.button == BTN_TRIANGLE:
                    self.events.add("kill")
                elif e.button == BTN_OPTIONS:
                    self.events.add("respawn")
                elif e.button == BTN_PS:
                    self.ps_down = time.perf_counter()
            elif e.type == pygame.JOYBUTTONUP and e.button == BTN_PS and self.ps_down is not None:
                if time.perf_counter() - self.ps_down < WAKE_HOLD:
                    self.events.add("sleep")   # tap
                self.ps_down = None
        if self.ps_down is not None and time.perf_counter() - self.ps_down >= WAKE_HOLD:
            self.events.add("wake")
            self.ps_down = None

    def cmd(self):
        if not self.js:
            return self.key_cmd.copy()
        trig = lambda a: (self.js.get_axis(a) + 1) / 2   # -1 released .. +1 full
        vx = trig(AX_R2) * V_FWD - trig(AX_L2) * V_BACK
        return np.array([vx, 0.0, -dz(self.js.get_axis(AX_LX)) * YAW])


def load_world():
    if os.environ.get("TERRAIN"):
        import terrain_mj
        return terrain_mj.load(os.environ["TERRAIN"])
    return mac.load()


def pose(ext):
    hip, knee = mac.stand_angles(ext)
    return np.array([0.0 if j.endswith("ab") else hip if j.endswith("hip") else knee for j in JOINTS])


def main():
    act = policy(sys.argv[1])
    pad = Pad()
    m, d = load_world()
    qa = np.array([m.joint(j).qposadr[0] for j in JOINTS])
    da = np.array([m.joint(j).dofadr[0] for j in JOINTS])
    act_id = np.array([m.actuator(j).id for j in JOINTS])
    q0, q_sit = pose(mac.EXT), pose(SIT_EXT)
    body = m.body("body").id
    # no pad = keyboard only, skip the wake up dance and just walk
    state = {"mode": "off" if pad.js else "walk", "t": 0.0, "from": q_sit}

    def respawn():
        mujoco.mj_resetData(m, d)
        sit = pad.js is not None
        d.qpos[2] = (mac.hip_height(SIT_EXT) if sit else mac.hip_height()) + 0.02
        d.qpos[qa] = q_sit if sit else q0
        mujoco.mj_forward(m, d)
        state.update(mode="off" if sit else "walk", t=d.time)

    def go(mode, q_from):
        print(f"-> {mode}")
        state.update(mode=mode, t=d.time, **{"from": q_from})

    respawn()
    last, q_des = np.zeros(12), q_sit.copy()
    with mujoco.viewer.launch_passive(m, d, key_callback=pad.key) as v:
        v.cam.type, v.cam.trackbodyid, v.cam.distance, v.cam.elevation = mujoco.mjtCamera.mjCAMERA_TRACKING, body, 2.5, -15
        t0 = time.perf_counter() - d.time
        while v.is_running():
            pad.poll()
            ev, pad.events = pad.events, set()
            mode, dt = state["mode"], d.time - state["t"]
            if "respawn" in ev:
                respawn()
                last[:] = 0
                t0 = time.perf_counter() - d.time
                mode, dt = state["mode"], 0.0
            elif "kill" in ev and mode != "killed":
                print("!!! KILL, motors off. Options to respawn")
                go("killed", q_des)
            elif ("sleep" in ev or "lost" in ev) and mode in ("walk", "standup"):
                go("settle", q_des)
            elif "wake" in ev and mode == "off":
                go("standup", q_sit)
            mode, dt = state["mode"], d.time - state["t"]

            tgt = np.zeros(m.nu)
            if mode == "killed":
                pass                                           # tgt unused, torque zeroed below
            elif mode == "off":
                q_des = q_sit
            elif mode == "standup":
                q_des = state["from"] + min(dt / STAND_S, 1) * (q0 - state["from"])
                if dt >= STAND_S:
                    last[:] = 0
                    go("walk", q0)
            elif mode == "sitdown":
                q_des = state["from"] + min(dt / SIT_S, 1) * (q_sit - state["from"])
                if dt >= SIT_S:
                    go("off", q_sit)
            else:                                              # walk / settle both run the policy
                cmd = pad.cmd() if mode == "walk" else np.zeros(3)   # settle = told to stand still first
                R = d.xmat[body].reshape(3, 3)
                obs = np.concatenate([d.qvel[3:6], R.T @ [0, 0, -1.0], cmd, d.qpos[qa] - q0, d.qvel[da], last])
                last = np.clip(act(obs, d.time), -100, 100)
                q_des = q0 + 0.25 * last
                if mode == "settle" and dt >= SETTLE_S:
                    go("sitdown", q_des)
            tgt[act_id] = q_des
            for _ in range(DECIM):                 # 20 x 1 ms physics per 50 Hz policy step
                if mode == "killed":
                    d.ctrl[:] = 0
                else:
                    mac.drive(m, d, tgt)
                mujoco.mj_step(m, d)
            v.sync()
            lag = d.time - (time.perf_counter() - t0)
            if lag > 0:
                time.sleep(lag)                    # real time, not faster


if __name__ == "__main__":
    main()
