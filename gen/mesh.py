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

# upsample (cell-centred), blur ~ one fine cell so voxel steps go away, iso at 0.5 keeps the volume roughly where SIMP put it
fine = ndimage.zoom(rho, UP, order=1, grid_mode=True, mode="nearest")
fine = ndimage.gaussian_filter(fine, 0.6 * UP)
verts, faces, _, _ = measure.marching_cubes(fine, level=0.5)
verts = o + (verts + 0.5) * h / UP

m = trimesh.Trimesh(verts, faces[:, ::-1], process=True)
m.update_faces(m.nondegenerate_faces())
parts = m.split(only_watertight=False)
if len(parts) > 1:                                  # floating crumbs from grey leftovers, bin them but say how much
    keep = max(parts, key=lambda p: abs(p.volume))
    lost = sum(abs(p.volume) for p in parts) - abs(keep.volume)
    print(f"dropped {len(parts)-1} loose bits, {lost*RHO_MAT*1000:.0f} g")
    m = keep
trimesh.smoothing.filter_taubin(m, lamb=0.5, nu=-0.53, iterations=20)

if not m.is_watertight:
    print("WARNING: mesh not watertight, volume/mass below is junk. check it in a viewer before printing")
kg = abs(m.volume) * RHO_MAT
stl = os.path.join(out, f"{name}.stl")
m.export(stl)
bb = (m.bounds[1] - m.bounds[0]) * 1000
print(f"{name}: {len(m.faces)} tris, watertight={m.is_watertight}, {kg:.2f} kg mesh vs {vox_kg:.2f} kg voxels, bbox {bb.round(0)} mm")
print(f"-> {stl}")
