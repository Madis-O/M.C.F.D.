"""
mac.py: builds Mac's MuJoCo model (MJCF) from a handful of numbers.
Everything is approx, V1 is paper. Change a number here, rerun, see what breaks.
"""
import math
import numpy as np
import mujoco

# --- numbers (specs/mac-v1.md, standing height changed to 78% extension) ---
BODY_MASS = 23.0          # kg, frame + 12 motors + battery + cage + electronics
BODY_L, BODY_W, BODY_H = 0.60, 0.20, 0.14   # m
THIGH = SHIN = 0.25       # m
THIGH_M, SHIN_M, FOOT_M = 0.25, 0.20, 0.05  # kg per leg
EXT = 0.78                # standing height / full leg length (bible says 70-78%, never 80+)
HIP_X, HIP_Y = 0.25, 0.10  # hip offsets from body centre
AB_OFFSET = 0.06          # sideways offset ab/ad to hip plane
TAU_MAX = 60.0            # Nm peak at the joint (6:1 * ~10 Nm at the motor)
W_MAX = 30.0              # rad/s joint no-load speed. spec motor (570 rpm at 6:1) is ~9.9, V1 all-out is ~30
JOINT_TORQUE = TAU_MAX
KP, KD = 400.0, 10.0
ARMATURE = 0.02           # reflected rotor inertia guess, kg m^2 at the joint

LEGS = [("FL", 1, 1), ("FR", 1, -1), ("RL", -1, 1), ("RR", -1, -1)]  # name, x sign, y sign


def stand_angles(ext=EXT):
    """hip + knee angles that put the foot straight under the hip at ext * full leg length."""
    a = math.acos(ext)  # cos(a) = h / (2L), equal links
    return a, -2 * a    # knee points back like Mini Cheetah


def hip_height(ext=EXT):
    return ext * (THIGH + SHIN)


def mjcf(ext=EXT, drop=0.0):
    hip, knee = stand_angles(ext)
    z0 = hip_height(ext) + 0.02 + drop  # 2 cm for the foot sphere
    legs, acts = "", ""
    for n, sx, sy in LEGS:
        legs += f"""
      <body name="{n}_ab" pos="{sx*HIP_X} {sy*HIP_Y} 0">
        <joint name="{n}_ab" type="hinge" axis="1 0 0" range="-0.6 0.6" armature="{ARMATURE}" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0 0 {sy*AB_OFFSET} 0" size="0.03" mass="0.0001"/>
        <body name="{n}_thigh" pos="0 {sy*AB_OFFSET} 0">
          <joint name="{n}_hip" type="hinge" axis="0 1 0" range="-1.8 1.8" armature="{ARMATURE}" damping="0.05"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-THIGH}" size="0.025" mass="{THIGH_M}"/>
          <body name="{n}_shin" pos="0 0 {-THIGH}">
            <joint name="{n}_knee" type="hinge" axis="0 1 0" range="-2.6 0.0" armature="{ARMATURE}" damping="0.05"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-SHIN}" size="0.02" mass="{SHIN_M}"/>
            <geom name="{n}_foot" type="sphere" pos="0 0 {-SHIN}" size="0.02" mass="{FOOT_M}" friction="1.0 0.005 0.0001"/>
          </body>
        </body>
      </body>"""
        for j in ("ab", "hip", "knee"):
            acts += f'    <motor name="{n}_{j}" joint="{n}_{j}"/>\n'
    return f"""<mujoco model="mac">
  <compiler angle="radian"/>  <!-- mujoco defaults to degrees, ranges were ±1.8 deg and Mac exploded -->
  <option timestep="0.001" integrator="implicitfast"/>
  <visual><global offwidth="960" offheight="540"/><headlight ambient="0.5 0.5 0.5" diffuse="0.8 0.8 0.8"/></visual>
  <asset>
    <texture name="grid" type="2d" builtin="checker" width="256" height="256" rgb1="0.35 0.35 0.38" rgb2="0.5 0.5 0.54"/>
    <material name="grid" texture="grid" texrepeat="40 40" reflectance="0.0"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom name="floor" type="plane" size="50 50 0.1" friction="1.0" material="grid"/>
    <body name="body" pos="0 0 {z0}">
      <freejoint name="root"/>
      <geom type="box" size="{BODY_L/2} {BODY_W/2} {BODY_H/2}" mass="{BODY_MASS}"/>{legs}
    </body>
  </worldbody>
  <actuator>
{acts}  </actuator>
</mujoco>"""


def load(ext=EXT, drop=0.0):
    m = mujoco.MjModel.from_xml_string(mjcf(ext, drop))
    d = mujoco.MjData(m)
    hip, knee = stand_angles(ext)
    for n, _, _ in LEGS:
        d.qpos[m.joint(f"{n}_hip").qposadr] = hip
        d.qpos[m.joint(f"{n}_knee").qposadr] = knee
    mujoco.mj_forward(m, d)
    return m, d


def targets(m, ext=EXT):
    """position targets for the standing pose, indexed by actuator"""
    hip, knee = stand_angles(ext)
    t = [0.0] * m.nu
    for n, _, _ in LEGS:
        t[m.actuator(f"{n}_hip").id] = hip
        t[m.actuator(f"{n}_knee").id] = knee
    return t


_cache = {}


def drive(m, d, q_des):
    """PD on every joint, then squeeze the torque through the motor's torque-speed line.
    full torque at standstill, zero at W_MAX, only when the motor is pushing along its own motion."""
    if id(m) not in _cache:
        jid = m.actuator_trnid[:, 0]
        _cache[id(m)] = (m.jnt_qposadr[jid], m.jnt_dofadr[jid])
    qa, da = _cache[id(m)]
    q, w = d.qpos[qa], d.qvel[da]
    tau = KP * (np.asarray(q_des) - q) - KD * w
    lim = np.where(tau * w > 0, TAU_MAX * np.clip(1 - np.abs(w) / W_MAX, 0, 1), TAU_MAX)
    d.ctrl[:] = np.clip(tau, -lim, lim)
