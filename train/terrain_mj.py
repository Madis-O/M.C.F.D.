#terrain_mj.py  Rough ground for the plain MuJoCo checks
# Takes mac.mjcf() and drops a field of random blocks around the start, or a staircase ahead. Same load() shape as mac.load so stress_mj and growth just swap it in.
import numpy as np
import mujoco

from play_mj import mac


def _spec():
    return mujoco.MjSpec.from_string(mac.mjcf())


def _box(spec, name, pos, half):
    g = spec.worldbody.add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_BOX, pos=pos, size=half)
    g.rgba = [0.45, 0.45, 0.5, 1]


def blocks(spec, rng, n=250, area=6.0, h=(0.02, 0.10)):
    """random flat-topped blocks, 2-10 cm, scattered around the start. a step, a curb, a doorsill, a pile of junk"""
    for i in range(n):
        x, y = rng.uniform(-area, area, 2)
        if abs(x) < 0.6 and abs(y) < 0.4:
            continue                                         # leave the spawn spot clear
        sx, sy = rng.uniform(0.1, 0.4, 2)
        hh = rng.uniform(*h) / 2
        _box(spec, f"blk{i}", [x, y, hh], [sx, sy, hh])


def stairs(spec, x0=4.0, n=5, rise=0.10, tread=0.35, width=1.5):
    """up n steps, a landing, down n steps. along +x"""
    for k in range(n):
        top = (k + 1) * rise
        _box(spec, f"up{k}", [x0 + k * tread + tread / 2, 0, top / 2], [tread / 2, width, top / 2])
    land = x0 + n * tread
    _box(spec, "landing", [land + 0.5, 0, n * rise / 2], [0.5, width, n * rise / 2])
    for k in range(n):
        top = (n - k) * rise
        _box(spec, f"dn{k}", [land + 1.0 + k * tread + tread / 2, 0, top / 2], [tread / 2, width, top / 2])


def load(kind, seed=0):
    """like mac.load(), on rough ground. kind: blocks | stairs"""
    spec = _spec()
    if kind == "blocks":
        blocks(spec, np.random.default_rng(seed))
    elif kind == "stairs":
        stairs(spec)
    else:
        raise ValueError(f"unknown terrain {kind!r}, blocks or stairs")
    m = spec.compile()
    d = mujoco.MjData(m)
    hip, knee = mac.stand_angles()
    for n, _, _ in mac.LEGS:
        d.qpos[m.joint(f"{n}_hip").qposadr] = hip
        d.qpos[m.joint(f"{n}_knee").qposadr] = knee
    mujoco.mj_forward(m, d)
    return m, d
