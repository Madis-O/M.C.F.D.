#terrain_mj.py  Rough ground for the plain MuJoCo checks
# Takes mac.mjcf() and drops a field of random blocks around the start, or a staircase ahead. Same load() shape as mac.load so stress_mj and growth just swap it in.
import numpy as np
import mujoco

from play_mj import mac


def _spec(xml=None):
    return mujoco.MjSpec.from_string(xml or mac.mjcf())


def _box(spec, name, pos, half, rgba=(0.45, 0.45, 0.5, 1), quat=(1, 0, 0, 0)):
    g = spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=half, quat=quat)
    g.rgba = list(rgba)


def blocks(spec, rng, n=250, area=6.0, h=(0.02, 0.10), at=(0, 0), ay=None):
    """random flat-topped blocks, 2-10 cm, scattered around the start. a step, a curb, a doorsill, a pile of junk"""
    ay = area if ay is None else ay
    for i in range(n):
        x, y = rng.uniform(-area, area) + at[0], rng.uniform(-ay, ay) + at[1]
        if abs(x) < 0.6 and abs(y) < 0.4:
            continue                                         # leave the spawn spot clear
        sx, sy = rng.uniform(0.1, 0.4, 2)
        hh = rng.uniform(*h) / 2
        _box(spec, f"blk{i}", [x, y, hh], [sx, sy, hh])


def stairs(spec, x0=4.0, n=5, rise=0.10, tread=0.35, width=1.5, y=0.0, tag=""):
    """up n steps, a landing, down n steps. along +x"""
    for k in range(n):
        top = (k + 1) * rise
        _box(spec, f"up{tag}{k}", [x0 + k * tread + tread / 2, y, top / 2], [tread / 2, width, top / 2])
    land = x0 + n * tread
    _box(spec, f"landing{tag}", [land + 0.5, y, n * rise / 2], [0.5, width, n * rise / 2])
    for k in range(n):
        top = (n - k) * rise
        _box(spec, f"dn{tag}{k}", [land + 1.0 + k * tread + tread / 2, y, top / 2], [tread / 2, width, top / 2])


def ramp(spec, name, x0, y, deg, run=3.0, top=2.0, width=1.2, rgba=(0.55, 0.5, 0.4, 1)):
    """up a slope, flat top, back down. along +x"""
    a = np.radians(deg)
    h, t = run * np.tan(a), 0.1
    for k, sgn, xc in ((0, 1, x0 + run / 2), (1, -1, x0 + run + top + run / 2)):
        q = [np.cos(-sgn * a / 2), 0, np.sin(-sgn * a / 2), 0]         # tilt about y, up then down
        L = run / np.cos(a) / 2
        _box(spec, f"{name}{k}", [xc + sgn * t / 2 * np.sin(a), y, h / 2 - t / 2 * np.cos(a)], [L, width, t / 2], rgba, q)
    _box(spec, f"{name}top", [x0 + run + top / 2, y, h / 2], [top / 2, width, h / 2], rgba)


def free_body(spec, name, pos, geom, size, mass, rgba):
    """loose stuff to shove around"""
    b = spec.worldbody.add_body(name=name, pos=pos)
    b.add_freejoint()
    g = b.add_geom(type=geom, size=size, mass=mass)
    g.rgba = list(rgba)


def playground(spec, rng):
    """a lap to drive. spawn facing +x. ahead: slalom then two ramps. left lane: stairs. right lane: junk field.
    behind: boxes + a ball to push. walls all round"""
    orange, teal = (0.95, 0.45, 0.1, 1), (0.1, 0.6, 0.6, 1)
    for i, x in enumerate(range(3, 13, 2)):                          # slalom, weave through
        g = spec.worldbody.add_geom(name=f"post{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                                    pos=[x, 0.9 * (-1) ** i, 0.4], size=[0.08, 0.4, 0])
        g.rgba = list(orange)
    ramp(spec, "easy", 15.0, 0.0, 8)                                 # 8 deg, then
    ramp(spec, "steep", 15.0, 3.5, 15, rgba=(0.6, 0.35, 0.3, 1))     # 15 deg next to it. trained up to ~20
    stairs(spec, x0=4.0, y=7.0, rise=0.06, tag="a")                  # 6 cm, walks right up
    stairs(spec, x0=12.0, y=7.0, rise=0.10, tag="b")                 # 10 cm, blind Mac needs ~1.5 m/s run-up or he stalls at the first step
    blocks(spec, rng, n=120, area=5.0, at=(8.0, -7.0), ay=1.8)       # junk field
    for i in range(4):
        free_body(spec, f"crate{i}", [-3.0, -1.5 + i, 0.15], mujoco.mjtGeom.mjGEOM_BOX, [0.15, 0.15, 0.15], 2.0, teal)
    free_body(spec, "ball", [-3.0, 2.5, 0.25], mujoco.mjtGeom.mjGEOM_SPHERE, [0.25, 0, 0], 1.0, (0.9, 0.85, 0.2, 1))
    wall = (0.3, 0.3, 0.35, 1)
    for n, pos, half in (("wN", [9, 10.5, 0.3], [16, 0.1, 0.3]), ("wS", [9, -10.5, 0.3], [16, 0.1, 0.3]),
                         ("wE", [25, 0, 0.3], [0.1, 10.5, 0.3]), ("wW", [-7, 0, 0.3], [0.1, 10.5, 0.3])):
        _box(spec, n, pos, half, wall)
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX, builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.45, 0.6, 0.8], rgb2=[0.1, 0.12, 0.18], width=256, height=256)


def load(kind, seed=0, xml=None):
    """like mac.load(), on rough ground. kind: blocks | stairs | playground. xml = another mac mjcf, e.g. parts_mj with the real parts on"""
    spec = _spec(xml)
    if kind == "blocks":
        blocks(spec, np.random.default_rng(seed))
    elif kind == "stairs":
        stairs(spec)
    elif kind == "playground":
        playground(spec, np.random.default_rng(seed))
    else:
        raise ValueError(f"unknown terrain {kind!r}, blocks, stairs or playground")
    m = spec.compile()
    d = mujoco.MjData(m)
    hip, knee = mac.stand_angles()
    for n, _, _ in mac.LEGS:
        d.qpos[m.joint(f"{n}_hip").qposadr] = hip
        d.qpos[m.joint(f"{n}_knee").qposadr] = knee
    mujoco.mj_forward(m, d)
    return m, d
