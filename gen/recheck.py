#recheck.py  Stress per load case on a finished part, cases it wasn't optimised for included
# Rebuilds the problem from topopt_<part>.setup() with every case + the knock, solves on the final density, von Mises per case. usage: python gen/recheck.py thigh [npz name, e.g. thigh_v2]
import os
import sys
import importlib
import numpy as np
import fem3d
import topopt

YIELD = 230e6       # same as check.py, AlSi10Mg as-built
part = sys.argv[1] if len(sys.argv) > 1 else "thigh"
name = sys.argv[2] if len(sys.argv) > 2 else part

z = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out", f"{name}.npz"))
rho, h = z["rho"].ravel(), float(z["h"])
mod = importlib.import_module(f"topopt_{part}")
g, f, fixed, solid, void, names = mod.setup(h, skip=(), knock=True)
if g.nel != rho.size:
    raise SystemExit(f"grid mismatch: setup gives {g.nel} el, npz has {rho.size}. changed the design space since the run?")

KE = fem3d.hex_ke(h, topopt.NU)
K = fem3d.Assembler(g, KE, fixed)(topopt.EMIN + rho ** topopt.P * (topopt.E0 - topopt.EMIN))
f[fixed] = 0
U = np.zeros_like(f)
fem3d.solve(K, f, fem3d.rigid_modes(g), U, tol=1e-6)
hot = rho > 0.5
bad = []
print(f"{name}: {hot.sum()} solid elements, {(hot.sum()*h**3*2700):.3f} kg voxels")
for i, n in enumerate(names):
    vm = fem3d.von_mises(g, U[:, i], topopt.E0, topopt.NU, hot)
    p999 = np.percentile(vm, 99.9)
    flag = "  <-- OVER YIELD" if p999 > YIELD else ""
    print(f"  {n:6s}  p99.9 {p999/1e6:5.0f} MPa  max {vm.max()/1e6:5.0f} MPa  SF {YIELD/p999:4.1f}{flag}")
    if p999 > YIELD:
        bad.append(n)
if bad:
    sys.exit(f"FAILED: {', '.join(bad)} over yield, rerun {part} with those cases in")
