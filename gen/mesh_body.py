"""
mesh_body.py: density field -> smooth STL + render. Mirrors the half model into the full frame.
usage: python gen/mesh_body.py
"""
import os
import numpy as np
from scipy.ndimage import gaussian_filter
from skimage import measure
import trimesh

here = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(here, "out")
rho = np.load(os.path.join(out, "body_rho.npy"))
NX, NY, NZ = rho.shape
LX, LY, LZ = 0.60, 0.10, 0.125
h = LX / NX

# mirror across y=0, pad with air so the surface closes, light blur for smooth skin
full = np.concatenate([rho[:, ::-1, :], rho], axis=1)
full = np.pad(full, 1, constant_values=0)
full = gaussian_filter(full, 0.5)
verts, faces, _, _ = measure.marching_cubes(full, level=0.3, spacing=(h, h, h))
verts -= np.array([h * (NX / 2 + 1), h * (NY + 1), h * (NZ / 2 + 1)])
m = trimesh.Trimesh(verts, faces[:, ::-1])
trimesh.smoothing.filter_taubin(m, iterations=10)
m.export(os.path.join(out, "body_frame.stl"))
print(f"mesh: {len(m.faces)} tris, watertight={m.is_watertight}, volume={m.volume*1e6:.0f} cm3 -> {m.volume*2700:.2f} kg in AlSi10Mg")
print("bbox mm:", (m.bounds[1] - m.bounds[0]) * 1000)
