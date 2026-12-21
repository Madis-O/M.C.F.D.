#parts_mj.py  Mac with his real generated parts on
# Bolts the HEPHAESTUS parts (body, ab/ad, thigh, shin) onto the sim as looks-only meshes: no mass, no collision, physics stays the boxes from gen_parts.json.
# meshes come ready made from HEPHAESTUS/out/mujoco_meshes (meters, joint frames, L/R mirrored). for renders and the README gif
import os
import re

from play_mj import mac

HERE = os.path.dirname(os.path.abspath(__file__))
MESHES = os.environ.get("HEPH_MESHES", os.path.join(HERE, "..", "..", "HEPHAESTUS", "out", "mujoco_meshes"))
KEYS = ("body", "abad_L", "abad_R", "thigh_L", "thigh_R", "shin_L", "shin_R")
ALU, DARK = "0.78 0.79 0.81 1", "0.14 0.15 0.18 1"


def mjcf():
    """mac.mjcf() with the parts on. the sim's stand-in shapes go invisible, physics untouched"""
    missing = [k for k in KEYS if not os.path.isfile(os.path.join(MESHES, k + ".obj"))]
    if missing:
        raise SystemExit(f"no {missing} in {MESHES}, run HEPHAESTUS/out/pilot_mac_shell.py once or set HEPH_MESHES")
    x = mac.mjcf()
    assets = "".join(f'\n    <mesh name="m_{k}" file="{os.path.abspath(os.path.join(MESHES, k + ".obj"))}"/>' for k in KEYS)
    x = x.replace("  </asset>", assets + "\n  </asset>", 1)

    def geom(k):   # no pos/quat: mujoco keeps the mesh in its own coords = the link frame
        return f'\n      <geom type="mesh" mesh="m_{k}" rgba="{ALU}" contype="0" conaffinity="0" mass="0" group="1"/>'

    x = x.replace('rgba="0.8 0.6 0.3 0.5"', 'rgba="0 0 0 0"')                 # gen inertia boxes
    x = x.replace('rgba="0.7 0.7 0.75 0.35"', 'rgba="0 0 0 0"')               # see-through body hull
    x = re.sub(r'(<geom name="(?:margin|electronics)"[^>]*?)rgba="0\.45 0\.45 0\.5 1"', r'\1rgba="0 0 0 0"', x)
    x = x.replace('rgba="0.45 0.45 0.5 1"', f'rgba="{DARK}"')                 # battery + motors, the guts
    x = re.sub(r'(<geom type="capsule" fromto="[^"]*" size="0\.0(?:3|25|2)" mass="[^"]*")/>', r'\1 rgba="0 0 0 0"/>', x)   # stick legs
    x = x.replace('<freejoint name="root"/>', '<freejoint name="root"/>' + geom("body"), 1)
    for n, _, sy in mac.LEGS:
        s = "L" if sy > 0 else "R"
        for link, part in (("ab", "abad"), ("thigh", "thigh"), ("shin", "shin")):
            x = re.sub(rf'(<body name="{n}_{link}"[^>]*>)', lambda mt: mt.group(1) + geom(f"{part}_{s}"), x, count=1)
    return x
