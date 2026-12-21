#parts_mj.py  Mac with his real topopt parts on
# Bolts the STLs from gen/out onto the sim as looks-only meshes: no mass, no collision, physics stays the boxes from gen_parts.json.
# picks each STL by matching its mass to gen_parts.json, so it always shows what the sim actually runs. for renders and the README gif
import os
import re
import glob
import json
import numpy as np
import trimesh

from play_mj import mac

HERE = os.path.dirname(os.path.abspath(__file__))
GEN_OUT = os.path.join(HERE, "..", "gen", "out")
CACHE = os.path.join(HERE, "out", "parts")
RHO = 2700.0                                   # same aluminium as gen/to_sim.py
FACES = 60000                                  # mujoco caps an STL at 200k faces, body_v2 is 224k. 60k still looks the same at gif size
# STL as exported is this side, the other one gets mirrored across y (same table as to_sim.py)
AS_IS = {"thigh": "R", "shin": "R", "abad": "L"}
ALU, DARK = "0.78 0.79 0.81 1", "0.32 0.33 0.36 1"


def pick_stl(part, kg):
    """the STL in gen/out whose mass matches what the sim uses. v1 or v2, whatever to_sim.py was run with"""
    for f in sorted(glob.glob(os.path.join(GEN_OUT, f"{part}*.stl"))):
        m = trimesh.load(f)
        m.density = RHO
        if abs(m.mass - kg) < 1e-3 * kg:
            return f, m
    raise SystemExit(f"no STL in gen/out matches {part} at {kg:.3f} kg, rerun gen/to_sim.py")


def meshes():
    """{key: stl path} for body, thigh_L/R, shin_L/R, abad_L/R. decimated + mirrored copies cached in train/out/parts"""
    os.makedirs(CACHE, exist_ok=True)
    gen = json.load(open(os.path.join(HERE, "..", "sim", "gen_parts.json")))
    out = {}
    for part in ("body", "thigh", "shin", "abad"):
        key = part if part == "body" else f"{part}_{AS_IS[part]}"
        f, m = pick_stl(part, gen[key]["mass"])
        base = os.path.join(CACHE, os.path.basename(f)[:-4])
        if not os.path.exists(base + ".stl") or os.path.getmtime(base + ".stl") < os.path.getmtime(f):
            if len(m.faces) > FACES:
                m = m.simplify_quadric_decimation(face_count=FACES)
            m.export(base + ".stl")
            if part != "body":
                m.apply_transform(np.diag([1.0, -1.0, 1.0, 1.0]))   # trimesh fixes the winding on a mirror
                m.export(base + "_mirror.stl")
        out[key] = base + ".stl"
        if part != "body":
            out[f"{part}_{'L' if AS_IS[part] == 'R' else 'R'}"] = base + "_mirror.stl"
    return out


def mjcf():
    """mac.mjcf() with the parts on. the sim's stand-in shapes go invisible, physics untouched"""
    x = mac.mjcf()
    files = meshes()
    assets = "".join(f'\n    <mesh name="m_{k}" file="{os.path.abspath(f)}"/>' for k, f in files.items())
    x = x.replace("  </asset>", assets + "\n  </asset>", 1)

    def geom(k, rgba):   # no pos/quat: mujoco keeps the mesh in its own coords = the link frame, like to_sim.py
        return f'\n      <geom type="mesh" mesh="m_{k}" rgba="{rgba}" contype="0" conaffinity="0" density="0" group="1"/>'

    x = x.replace('<freejoint name="root"/>', '<freejoint name="root"/>' + geom("body", ALU), 1)
    for n, _, sy in mac.LEGS:
        s = "L" if sy > 0 else "R"
        for link, part, rgba in (("ab", "abad", DARK), ("thigh", "thigh", ALU), ("shin", "shin", ALU)):
            x = re.sub(rf'(<body name="{n}_{link}"[^>]*>\s*<joint [^>]*/>)', lambda mt: mt.group(1) + geom(f"{part}_{s}", rgba), x, count=1)
    x = re.sub(r'rgba="0\.8 0\.6 0\.3 0\.5"', 'rgba="0 0 0 0"', x)            # gen boxes
    x = x.replace('rgba="0.7 0.7 0.75 0.35"', 'rgba="0 0 0 0"')                # see-through body hull
    x = re.sub(r'(<geom type="capsule" fromto="[^"]*" size="0\.0(?:3|25|2)" mass="[^"]*")/>', r'\1 rgba="0 0 0 0"/>', x)   # stick legs
    return x
