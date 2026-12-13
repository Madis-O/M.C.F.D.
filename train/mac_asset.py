#mac_asset.py  Mac as an Isaac Lab articulation
# Takes the MJCF straight out of sim/mac.py, bakes every body's mass + inertia into one explicit inertial (Newton wants real numbers, not mass-only boxes), drops the floor/motors, puts a collision box on the body, hands it to MjcfFileCfg.
import os
import sys
import numpy as np
import mujoco

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "sim"))
import mac  # noqa: E402  the one source of truth for masses, limits, gains

from isaaclab.assets import ArticulationCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from mac_actuator import MacMotorCfg  # noqa: E402

XML = os.path.join(HERE, "out", "mac_isaac.xml")


def export(path=XML):
    """mac.mjcf() -> MJCF Isaac can import. fails loud if any body ends up without real mass"""
    xml = mac.mjcf()
    m = mujoco.MjModel.from_xml_string(xml)          # let MuJoCo add up the geoms the way the sim does
    spec = mujoco.MjSpec.from_string(xml)
    for b in spec.bodies:
        if b.name in ("world", ""):
            continue
        i = m.body(b.name).id
        b.explicitinertial = True
        b.mass = float(m.body_mass[i])
        b.ipos = m.body_ipos[i].tolist()
        b.iquat = m.body_iquat[i].tolist()
        b.inertia = m.body_inertia[i].tolist()
    for g in list(spec.geoms):
        mass_only = g.contype == 0 and g.conaffinity == 0
        if mass_only or g.name == "floor":
            spec.delete(g)
        else:
            g.mass = 0.0                                 # mass lives in the inertials now, don't count it twice
    for thing in list(spec.actuators) + list(spec.lights) + list(spec.materials) + list(spec.textures):
        spec.delete(thing)
    body = spec.body("body")                             # without this "body hits the ground" can never fire
    body.add_geom(name="body_col", type=mujoco.mjtGeom.mjGEOM_BOX, size=[mac.BODY_L / 2, mac.BODY_W / 2, mac.BODY_H / 2], mass=0.0)
    spec.compiler.inertiafromgeom = mujoco.mjtInertiaFromGeom.mjINERTIAFROMGEOM_FALSE

    m2 = spec.compile()
    bad = [m2.body(i).name for i in range(1, m2.nbody) if m2.body_mass[i] <= 1e-3 or (m2.body_inertia[i] <= 0).any()]
    if bad:
        raise ValueError(f"bodies without real mass/inertia, Newton will reject or blow up: {bad}")
    if abs(m2.body_mass[1:].sum() - m.body_mass[1:].sum()) > 1e-6:
        raise ValueError("total mass changed during export, something got dropped twice")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(spec.to_xml())
    return path, m2


def stand_pose():
    hip, knee = mac.stand_angles()
    return {".*_ab": 0.0, ".*_hip": hip, ".*_knee": knee}


def robot_cfg(min_delay=0, max_delay=0, w_max=None):   # w_max: joint no-load speed, default mac.W_MAX
    path, _ = export()
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.MjcfFileCfg(
            asset_path=path,
            usd_dir=os.path.join(HERE, "out", "usd"),
            force_usd_conversion=False,              # it rebuilds on its own when the xml changes, forcing just piles up numbered copies
            fix_base=False,
            self_collision=False,
        ),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, mac.hip_height() + 0.02),   # same 2 cm foot sphere offset as mac.mjcf
            joint_pos=stand_pose(),
        ),
        soft_joint_pos_limit_factor=0.95,
        actuators={
            "legs": MacMotorCfg(
                joint_names_expr=[".*"],
                stiffness=mac.KP,
                damping=mac.KD,
                actuator_effort_limit=mac.TAU_MAX,
                actuator_velocity_limit=w_max or mac.W_MAX,
                armature=mac.ARMATURE,
                min_delay=min_delay,
                max_delay=max_delay,
            )
        },
    )


if __name__ == "__main__":
    p, mm = export()
    print(f"-> {p}")
    for i in range(1, mm.nbody):
        print(f"  {mm.body(i).name:9s} {mm.body_mass[i]:7.3f} kg  I {np.round(mm.body_inertia[i], 5)}")
    print(f"total {mm.body_mass[1:].sum():.2f} kg, {mm.njnt} joints, {mm.ngeom} collision geoms")
