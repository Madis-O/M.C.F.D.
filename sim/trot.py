"""
trot.py: dumbest possible trot. open loop, diagonal pairs, foot paths through IK.
no balance, no feedback, if it stays up that's already something.
usage: python sim/trot.py [speed m/s] [period s] [step height m] [--view]
--view needs a window: on mac run it with mjpython instead of python
"""
import sys
import math
import numpy as np
import mujoco
import mac

args = [a for a in sys.argv[1:] if not a.startswith("--")]
VIEW = "--view" in sys.argv
V = float(args[0]) if len(args) > 0 else 0.5    # forward speed, m/s
T = float(args[1]) if len(args) > 1 else 0.4    # gait period, s
H = float(args[2]) if len(args) > 2 else 0.06   # how high the foot lifts, m
DUTY = 0.5                                      # half the cycle on the ground
RAMP = 1.0                                      # s to ramp from standing to full speed
L = mac.THIGH                                   # thigh = shin
PHASE = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}  # diagonal pairs move together


def ik(x, z):
    """foot (x, z) under the hip -> hip and knee angle. knee points back, same as mac.stand_angles"""
    r = min(math.hypot(x, z), 2 * L * 0.999)
    beta = math.acos(r / (2 * L))
    phi = math.atan2(-x, -z)
    return phi + beta, -2 * beta


def foot(ph, stride, h0):
    """foot position relative to the hip for a gait phase 0..1. x forward, z up (negative = below hip)"""
    if ph < DUTY:                      # stance, foot slides backward under the body
        u = ph / DUTY
        return stride / 2 - stride * u, -h0
    u = (ph - DUTY) / (1 - DUTY)       # swing, foot comes forward and lifts
    return -stride / 2 + stride * u, -h0 + H * math.sin(math.pi * u)


def ctrl_at(m, t):
    k = min(t / RAMP, 1.0)
    stride = V * k * T * DUTY  # stance length = speed * stance time
    h0 = mac.hip_height()
    c = [0.0] * m.nu
    for n, _, _ in mac.LEGS:
        ph = (t / T + PHASE[n]) % 1.0
        x, z = foot(ph, stride, h0)
        hip, knee = ik(x, z)
        c[m.actuator(f"{n}_hip").id] = hip
        c[m.actuator(f"{n}_knee").id] = knee
    return c


def run(m, d, t_end, viewer=None):
    peak, x0 = 0.0, d.qpos[0]
    while d.time < t_end:
        mac.drive(m, d, ctrl_at(m, d.time))
        mujoco.mj_step(m, d)
        peak = max(peak, float(np.abs(d.actuator_force).max()))
        w, x, y, zq = d.qpos[3:7]
        up = 1 - 2 * (x * x + y * y)  # body z axis dot world z
        if d.qpos[2] < 0.5 * mac.hip_height() or up < 0.7:
            return f"FELL at t={d.time:.2f} s, x={d.qpos[0]-x0:.2f} m", peak
        if viewer is not None:
            if not viewer.is_running():
                break
            viewer.sync()
    dist = d.qpos[0] - x0
    return f"stayed up, moved {dist:.2f} m in {d.time:.1f} s ({dist/d.time*3.6:.1f} km/h avg incl ramp), tilt up={up:.2f}", peak


if __name__ == "__main__":
    m, d = mac.load()
    print(f"trot: v {V} m/s  period {T} s  step height {H} m")
    if VIEW:
        import mujoco.viewer
        with mujoco.viewer.launch_passive(m, d) as v:
            msg, peak = run(m, d, 10.0, v)
    else:
        msg, peak = run(m, d, 6.0)
    print(msg)
    print(f"peak joint torque {peak:.1f} Nm (limit {mac.JOINT_TORQUE:.0f})")
    if msg.startswith("FELL"):
        sys.exit(1)  # fail loud
