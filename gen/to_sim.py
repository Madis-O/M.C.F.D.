#to_sim.py  Topopt STLs -> mass numbers the sim can eat
# Mass, CoM and inertia of every part from its STL, turned into a box with the same inertia (MuJoCo just sums geoms). Writes sim/gen_parts.json, L and R versions. usage: python gen/to_sim.py [part=stl_name ...]  e.g. body=body_v2 thigh=thigh_v2_heavy
import os
import sys
import json
import numpy as np
import trimesh

RHO_MAT = 2700.0
here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "out")
S = np.diag([1.0, -1.0, 1.0])   # mirror across y

# which side has to be mirrored, per part. thigh: +y is the motor side = inboard, sim left legs have inboard at -y.
# abad: +y is outboard already for the left. body is a full model, no sides.
MIRROR = {"body": None, "thigh": "L", "shin": "L", "abad": "R"}
PICK = dict(a.split("=", 1) for a in sys.argv[1:])   # which stl per part, default the plain name
if set(PICK) - set(MIRROR):
    raise SystemExit(f"unknown part(s) {set(PICK) - set(MIRROR)}, pick from {list(MIRROR)}")


def box_equiv(m, com, I):
    """box with the same mass + inertia tensor about its CoM. returns pos, quat (w x y z), half sizes"""
    w, R = np.linalg.eigh(I)
    if np.linalg.det(R) < 0:
        R[:, 0] *= -1
    a2 = 1.5 / m * np.array([w[1] + w[2] - w[0], w[0] + w[2] - w[1], w[0] + w[1] - w[2]])
    if (a2 <= 0).any():
        raise ValueError(f"inertia isn't physical, eigenvalues {w}")
    q = trimesh.transformations.quaternion_from_matrix(np.block([[R, np.zeros((3, 1))], [np.zeros((1, 3)), 1]]))
    return com.tolist(), q.tolist(), np.sqrt(a2).tolist()


parts = {}
for name, side in MIRROR.items():
    stl = os.path.join(out, f"{PICK.get(name, name)}.stl")
    m = trimesh.load(stl)
    if not m.is_watertight:
        raise SystemExit(f"{stl} isn't watertight, its mass would be junk")
    m.density = RHO_MAT
    mass, com, I = float(m.mass), np.asarray(m.center_mass), np.asarray(m.moment_inertia)
    variants = {"": (com, I)} if side is None else {
        side: (S @ com, S @ I @ S), ("R" if side == "L" else "L"): (com, I)}
    for s, (c, Ii) in variants.items():
        pos, quat, size = box_equiv(mass, c, Ii)
        parts[name + (f"_{s}" if s else "")] = {"mass": mass, "pos": pos, "quat": quat, "size": size}
    print(f"{name:6s} {mass:.3f} kg, CoM {np.round(com*1000, 1)} mm, principal I {np.round(np.linalg.eigvalsh(I)*1e4, 2)} kg cm^2")

dst = os.path.join(here, "..", "sim", "gen_parts.json")
json.dump(parts, open(dst, "w"), indent=1)
print(f"-> {os.path.normpath(dst)}")
