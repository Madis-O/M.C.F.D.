#render.py  Quick look at a part STL
# Two shaded views of gen/out/<name>.stl to a PNG, matplotlib only. usage: python gen/render.py body
import os
import sys
import numpy as np
import trimesh
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

name = sys.argv[1] if len(sys.argv) > 1 else "body"
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
m = trimesh.load(os.path.join(out, f"{name}.stl"))
if len(m.faces) > 400_000:                      # matplotlib dies on millions of tris, thin it for the picture only
    m = m.simplify_quadric_decimation(face_count=400_000)
tri = m.vertices[m.faces]
light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
sh = np.clip(m.face_normals @ light, 0, 1) * 0.65 + 0.3
cols = np.stack([sh * 0.80, sh * 0.82, sh * 0.86, np.ones_like(sh)], 1)
c, r = m.bounds.mean(0), (m.bounds[1] - m.bounds[0]).max() / 2
fig = plt.figure(figsize=(14, 6), facecolor="#101114")
for i, (el, az) in enumerate([(25, -55), (80, -90)]):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d", facecolor="#101114")
    ax.add_collection3d(Poly3DCollection(tri, facecolors=cols, edgecolor="none"))
    for k, s in enumerate((ax.set_xlim, ax.set_ylim, ax.set_zlim)):
        s(c[k] - r, c[k] + r)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(el, az); ax.set_axis_off()
plt.tight_layout(pad=0)
plt.savefig(os.path.join(out, f"{name}.png"), dpi=110, facecolor=fig.get_facecolor())
print(f"-> {os.path.join(out, name + '.png')}")
