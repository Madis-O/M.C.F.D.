"""
mac.py: builds Mac's MuJoCo model (MJCF) from a handful of numbers.
Everything is approx, V1 is paper. Change a number here, rerun, see what breaks.
"""
import math
import os
import json
import numpy as np
import mujoco

# --- numbers (specs/mac-v1.md, standing height changed to 78% extension) ---
BODY_MASS = 23.0          # kg, sum of PARTS below
BODY_L, BODY_W, BODY_H = 0.60, 0.20, 0.14   # m
THIGH = SHIN = 0.25       # m
THIGH_M, SHIN_M, FOOT_M = 0.25, 0.20, 0.05  # kg per leg
EXT = 0.78                # standing height / full leg length (bible says 70-78%, never 80+)
HIP_X, HIP_Y = 0.25, 0.10  # hip offsets from body centre
# body parts (specs mass budget): name, kg, centre x y z (m), half size x y z (m). body frame, origin = body centre.
# sums to BODY_MASS, the last line is the ~25% margin for the stuff I forgot
PARTS = [
    ("battery",     1.8, ( 0.00, 0.00, -0.040), (0.13, 0.05, 0.030)),
    ("act_FL",      2.4, ( 0.25, 0.07,  0.000), (0.05, 0.05, 0.050)),   # 3 motors + gearboxes + drivers per hip
    ("act_FR",      2.4, ( 0.25,-0.07,  0.000), (0.05, 0.05, 0.050)),
    ("act_RL",      2.4, (-0.25, 0.07,  0.000), (0.05, 0.05, 0.050)),
    ("act_RR",      2.4, (-0.25,-0.07,  0.000), (0.05, 0.05, 0.050)),
    ("electronics", 2.0, ( 0.08, 0.00,  0.030), (0.08, 0.06, 0.020)),   # pi, esp32, drivers, wiring
    ("frame",       3.0, ( 0.00, 0.00,  0.000), (0.28, 0.08, 0.010)),   # spine + hip plates
    ("cage",        1.5, ( 0.00, 0.00,  0.085), (0.28, 0.10, 0.010)),   # roll cage / crash bars
    ("margin",      5.1, ( 0.00, 0.00,  0.000), (0.05, 0.05, 0.020)),
]
# --- generative parts (gen/to_sim.py -> gen_parts.json). False = the old guessed masses above ---
USE_GEN = os.environ.get("MAC_GEN", "1") != "0"   # MAC_GEN=0 to compare against the old guesses
GEN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "gen_parts.json"))) if USE_GEN else None
ROD_M, ROD_X = 0.076, 0.04   # 4-bar rod, 12 mm solid AlSi10Mg x 250 mm, rides parallel to the thigh so its mass goes there
if GEN:  # topopt frame replaces frame + cage, legs get the real parts
    PARTS = [p for p in PARTS if p[0] not in ("frame", "cage")]
    BODY_MASS = sum(p[1] for p in PARTS) + GEN["body"]["mass"]
    THIGH_M, SHIN_M = GEN["thigh_L"]["mass"] + ROD_M, GEN["shin_L"]["mass"]

AB_OFFSET = 0.06          # sideways offset ab/ad to hip plane
TAU_MAX = 60.0            # Nm peak at the joint (6:1 * ~10 Nm at the motor)
W_MAX = 30.0              # rad/s joint no-load speed. spec motor (570 rpm at 6:1) is ~9.9, V1 all-out is ~30
W_SPEC = 570 * 2 * np.pi / 60 / 6   # rad/s, that spec motor at the joint. the sprint test runs both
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


def gen_geom(key, leg=""):
    """box with the same mass + inertia as a topopt part, no collisions, just mass"""
    if not GEN:
        return ""
    g = GEN[key]
    f = lambda v: " ".join(f"{x:.6g}" for x in v)
    return (f'\n      <geom name="{leg}{key}" type="box" pos="{f(g["pos"])}" quat="{f(g["quat"])}" size="{f(g["size"])}" '
            f'mass="{g["mass"]:.6g}" rgba="0.8 0.6 0.3 0.5" contype="0" conaffinity="0"/>')


def mjcf(ext=EXT, drop=0.0):
    hip, knee = stand_angles(ext)
    z0 = hip_height(ext) + 0.02 + drop  # 2 cm for the foot sphere
    parts = "".join(
        f'\n      <geom name="{n}" type="box" pos="{p[0]} {p[1]} {p[2]}" size="{s[0]} {s[1]} {s[2]}" mass="{kg}" rgba="0.45 0.45 0.5 1" contype="0" conaffinity="0"/>'
        for n, kg, p, s in PARTS) + gen_geom("body")
    legs, acts = "", ""
    for n, sx, sy in LEGS:
        side = "L" if sy > 0 else "R"
        link_m = (0.0001, 0.0001) if GEN else (THIGH_M, SHIN_M)   # with GEN the capsules are just collision, mass sits in the gen boxes
        rod = f'\n          <geom type="capsule" fromto="{ROD_X} 0 0 {ROD_X} 0 {-THIGH}" size="0.006" mass="{ROD_M}" contype="0" conaffinity="0"/>' if GEN else ""
        legs += f"""
      <body name="{n}_ab" pos="{sx*HIP_X} {sy*HIP_Y} 0">
        <joint name="{n}_ab" type="hinge" axis="1 0 0" range="-0.6 0.6" armature="{ARMATURE}" damping="0.05"/>
        <geom type="capsule" fromto="0 0 0 0 {sy*AB_OFFSET} 0" size="0.03" mass="0.0001"/>{gen_geom("abad_" + side, n + "_")}
        <body name="{n}_thigh" pos="0 {sy*AB_OFFSET} 0">
          <joint name="{n}_hip" type="hinge" axis="0 1 0" range="-1.8 1.8" armature="{ARMATURE}" damping="0.05"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-THIGH}" size="0.025" mass="{link_m[0]}"/>{gen_geom("thigh_" + side, n + "_")}{rod}
          <body name="{n}_shin" pos="0 0 {-THIGH}">
            <joint name="{n}_knee" type="hinge" axis="0 1 0" range="-2.6 0.0" armature="{ARMATURE}" damping="0.05"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-SHIN}" size="0.02" mass="{link_m[1]}"/>{gen_geom("shin_" + side, n + "_")}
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
      <geom type="box" size="{BODY_L/2} {BODY_W/2} {BODY_H/2}" mass="0.000001" rgba="0.7 0.7 0.75 0.35" contype="0" conaffinity="0"/>{parts}{legs}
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
    """PD on every joint, then squeeze the torque through the motor's voltage limit (back-EMF).
    full torque at standstill, pushing torque falls to zero at W_MAX, and past W_MAX the back-EMF beats the supply
    so it HAS to brake. stall torque taken as TAU_MAX."""
    if id(m) not in _cache:
        jid = m.actuator_trnid[:, 0]
        _cache[id(m)] = (m.jnt_qposadr[jid], m.jnt_dofadr[jid])
    qa, da = _cache[id(m)]
    q, w = d.qpos[qa], d.qvel[da]
    tau = KP * (np.asarray(q_des) - q) - KD * w
    hi = np.clip(TAU_MAX * (1 - w / W_MAX), -TAU_MAX, TAU_MAX)    # full +V on the windings
    lo = np.clip(TAU_MAX * (-1 - w / W_MAX), -TAU_MAX, TAU_MAX)   # full -V
    d.ctrl[:] = np.clip(tau, lo, hi)


def report(m=None):
    """body centre of mass + inertia, to see what the layout does"""
    m = m or load()[0]
    b = m.body("body").id
    print(f"body {m.body_mass[b]:.2f} kg (BODY_MASS {BODY_MASS:.2f}), legs thigh {THIGH_M:.3f} shin {SHIN_M:.3f} kg, total {sum(m.body_mass):.2f} kg, "
          f"CoM offset {np.round(m.body_ipos[b]*100, 1)} cm, inertia {np.round(m.body_inertia[b], 3)} kg m^2")
