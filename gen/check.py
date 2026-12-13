#check.py  Von Mises check on a topopt result
# Rebuilds the grid from gen/out/<name>.npz, stress at every solid element centre, compares to AlSi10Mg yield. usage: python gen/check.py body
import os
import sys
import numpy as np
import fem3d

E0, NU = 70e9, 0.33
YIELD = 230e6       # AlSi10Mg as-built, roughly. stress relieved drops to ~170, so watch the margin
name = sys.argv[1] if len(sys.argv) > 1 else "body"

z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"{name}.npz"))
rho, h = z["rho"], float(z["h"])
g = fem3d.Grid(*rho.shape, h, z["origin"])
solid = rho.ravel() > 0.5
U = z["U"].reshape(g.ndof, -1)
vm = np.max([fem3d.von_mises(g, U[:, i], E0, NU, solid) for i in range(U.shape[1])], axis=0)   # worst load case per element

p = np.percentile(vm, [50, 99, 99.9])
i = np.argmax(vm)
print(f"{name}: {solid.sum()} solid elements, von Mises median {p[0]/1e6:.0f}  p99 {p[1]/1e6:.0f}  p99.9 {p[2]/1e6:.0f}  max {vm.max()/1e6:.0f} MPa "
      f"(yield {YIELD/1e6:.0f})")
print(f"max at {np.round(g.ec[solid][i]*1000)} mm. single-element max sits at load patches / corners, the p99.9 is the honest-ish number")
print(f"safety factor on p99.9: {YIELD/p[2]:.1f}  (static only, no fatigue, no buckling)")
if p[2] > YIELD:
    sys.exit("FAILED: bulk of the part is past yield, add material or spread the load")
