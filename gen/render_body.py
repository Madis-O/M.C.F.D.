import numpy as np, trimesh, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
m = trimesh.load("gen/out/body_frame.stl")
tri = m.vertices[m.faces]
n = m.face_normals
light = np.array([0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
sh = np.clip(n @ light, 0, 1) * 0.65 + 0.3
cols = np.stack([sh * 0.80, sh * 0.82, sh * 0.86, np.ones_like(sh)], 1)
fig = plt.figure(figsize=(14, 6), facecolor="#101114")
for i, (el, az) in enumerate([(25, -55), (80, -90)]):
    ax = fig.add_subplot(1, 2, i + 1, projection="3d", facecolor="#101114")
    pc = Poly3DCollection(tri, facecolors=cols, edgecolor="none"); ax.add_collection3d(pc)
    ax.set_xlim(-0.3, 0.3); ax.set_ylim(-0.3, 0.3); ax.set_zlim(-0.3, 0.3)
    ax.set_box_aspect((1, 1, 1)); ax.view_init(el, az); ax.set_axis_off()
plt.tight_layout(pad=0)
plt.savefig("gen/out/body_frame.png", dpi=110, facecolor=fig.get_facecolor())
