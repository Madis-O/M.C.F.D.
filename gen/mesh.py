#mesh.py  Density field -> smooth STL
# Takes gen/out/<name>.npz, mirrors it if it's a half model, upsamples, blurs a bit, marching cubes, Taubin smoothing. usage: python gen/mesh.py body [up]
import os
import sys
import numpy as np
from scipy import ndimage
from skimage import measure
import trimesh

RHO_MAT = 2700.0
name = sys.argv[1] if len(sys.argv) > 1 else "body"
UP = int(sys.argv[2]) if len(sys.argv) > 2 else 2     # upsample factor, 2 is plenty at 3 mm cells
PAD = 2

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
z = np.load(os.path.join(out, f"{name}.npz"))
rho, h, o = z["rho"], float(z["h"]), z["origin"].astype(float)
vox_kg = rho.sum() * h ** 3 * RHO_MAT * (2 if z["mirror_y"] else 1)

if z["mirror_y"]:                                   # half model sits at y >= 0, glue the mirror on
    rho = np.concatenate([rho[:, ::-1, :], rho], axis=1)
    o[1] -= z["rho"].shape[1] * h
rho = np.pad(rho, PAD)                              # air all round so the skin closes
o -= PAD * h

# upsample (cell-centred), blur ~ one fine cell so voxel steps go away
fine = ndimage.zoom(rho, UP, order=1, grid_mode=True, mode="nearest")
fine = ndimage.gaussian_filter(fine, 0.6 * UP)


def skin(lvl):
    """marching cubes at lvl, drop crumbs, Taubin. returns mesh + grams of crumbs dropped"""
    verts, faces, _, _ = measure.marching_cubes(fine, level=lvl)
    m = trimesh.Trimesh(o + (verts + 0.5) * h / UP, faces[:, ::-1], process=True)
    m.update_faces(m.nondegenerate_faces())
    parts, lost = m.split(only_watertight=False), 0.0
    if len(parts) > 1:                              # floating crumbs from grey leftovers, bin them but say how much
        m = max(parts, key=lambda p: abs(p.volume))
        lost = sum(abs(p.volume) for p in parts) - abs(m.volume)
    trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=20)
    return m, lost * RHO_MAT * 1000


# iso 0.5 + blur + Taubin eats thin bones (bracket came out 30% light), so bisect the level until the
# smoothed mesh weighs what the voxels weigh. the STL has to be the part that got analysed
target = vox_kg / RHO_MAT
lo, hi = 0.05, 0.6
for _ in range(10):
    lvl = 0.5 * (lo + hi)
    m, lost = skin(lvl)
    if abs(abs(m.volume) / target - 1) < 0.01:
        break
    if abs(m.volume) < target: hi = lvl
    else: lo = lvl
print(f"iso level {lvl:.3f}, dropped {lost:.0f} g of loose bits")
if abs(abs(m.volume) / target - 1) > 0.05:
    sys.exit(f"mesh is {abs(m.volume)/target*100:.0f}% of the voxel volume, the STL is not the analysed part")

if not m.is_watertight:
    print("WARNING: mesh not watertight, volume/mass below is junk. check it in a viewer before printing")
kg = abs(m.volume) * RHO_MAT
stl = os.path.join(out, f"{name}.stl")
m.export(stl)
bb = (m.bounds[1] - m.bounds[0]) * 1000
print(f"{name}: {len(m.faces)} tris, watertight={m.is_watertight}, {kg:.2f} kg mesh vs {vox_kg:.2f} kg voxels, bbox {bb.round(0)} mm")
print(f"-> {stl}")
