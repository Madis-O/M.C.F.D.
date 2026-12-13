"""
topopt_body.py: generative design for Mac's body frame. Just the problem setup now, the solver lives in topopt.py / fem3d.py.
Fill a box with metal, push the four hip loads through it, delete whatever isn't carrying anything.
Half model (y >= 0), the other half is a mirror.
usage: python gen/topopt_body.py [nx] [mass_kg] [iters] [out name]
out:   gen/out/body.npz  (density, h, origin, displacement)
"""
import sys
import os
import numpy as np
import fem3d
import topopt

NX = int(sys.argv[1]) if len(sys.argv) > 1 else 192
MASS = float(sys.argv[2]) if len(sys.argv) > 2 else 4.3     # kg full frame, budget frame 3.0 + cage 1.5 = 4.5, keep a bit for smoothing
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 120
NAME = sys.argv[4] if len(sys.argv) > 4 else "body"       # body_v2 etc, so a rerun never eats the last good one

# --- design space, m. x along the body, y across (half), z up ---
LX, LY, LZ = 0.60, 0.10, 0.125
h = LX / NX
NY, NZ = round(LY / h), round(LZ / h)
LY, LZ = NY * h, NZ * h
RHO_MAT = 2700.0
RMIN = max(1.5, 0.0078 / h)                      # filter radius in elements, ~7.8 mm = smallest bone thickness. was 16 mm at the old 10 mm grid
HIP_X = 0.25
F_Z, F_X, M_Y = 500.0, 150.0, 60.0               # per hip: vertical N, fore-aft N, pitch couple Nm (the 60 Nm joint cap)

g = fem3d.Grid(NX, NY, NZ, h, o=(-LX / 2, 0.0, -LZ / 2))
print(f"mesh {NX}x{NY}x{NZ} = {g.nel} elements, h = {h*1000:.2f} mm, filter {RMIN*h*1000:.1f} mm")
ex, ey, ez = g.ec.T
npx, npy, npz = g.nc.T

# --- passive regions: solid hip mounts, void battery bay, solid battery tray floor ---
solid = np.zeros(g.nel, bool)
for sx in (-1, 1):
    solid |= (np.abs(ex - sx * HIP_X) < 0.035) & (ey > LY - 0.025) & (np.abs(ez) < 0.035)
BAY_Z0, BAY_Z1, BAY_X, BAY_Y = -0.040, 0.010, 0.14, 0.055
void = (np.abs(ex) < BAY_X) & (ey < BAY_Y) & (ez > BAY_Z0) & (ez < BAY_Z1)
TRAY_T = 0.005                                   # tray floor 5 mm, was 1.5 cells = 15 mm on the coarse grid
tray = (np.abs(ex) < BAY_X) & (ey < BAY_Y) & (ez > BAY_Z0 - TRAY_T) & (ez <= BAY_Z0)
solid |= tray
solid &= ~void

# --- loads: hip loads in, body inertia balanced on the tray floor nodes only (never on void nodes) ---
f = np.zeros(g.ndof)
for sx in (-1, 1):
    patch = np.where((np.abs(npx - sx * HIP_X) < 0.036) & (npy > LY - 1e-9) & (np.abs(npz) < 0.036))[0]
    f[patch * 3 + 2] += F_Z / patch.size
    f[patch * 3 + 0] += F_X / patch.size
    arm = 0.036
    front = patch[npx[patch] > sx * HIP_X]; back = patch[npx[patch] <= sx * HIP_X]
    f[front * 3 + 2] += (M_Y / (2 * arm)) / front.size   # couple about y
    f[back * 3 + 2] -= (M_Y / (2 * arm)) / back.size
Fx_t, Fz_t = f[0::3].sum(), f[2::3].sum()
My_t = (npz * f[0::3] - npx * f[2::3]).sum()
S = np.where((npz > BAY_Z0 - TRAY_T - 1e-9) & (npz < BAY_Z0 + 1e-9) & (np.abs(npx) < BAY_X + 1e-9) & (npy < BAY_Y + 1e-9))[0]
# fz_i = a + b*x_i, fx_i = c ; rows: sum fz = -Fz_t ; moment sum(z*fx - x*fz) = -My_t ; sum fx = -Fx_t
A = np.array([[len(S), npx[S].sum(), 0.0],
              [-npx[S].sum(), -(npx[S] ** 2).sum(), npz[S].sum()],
              [0.0, 0.0, len(S)]])
a, b, c = np.linalg.solve(A, np.array([-Fz_t, -My_t, -Fx_t]))
f[S * 3 + 2] += a + b * npx[S]
f[S * 3 + 0] += c
bal = np.array([f[0::3].sum(), f[2::3].sum(), (npz*f[0::3]-npx*f[2::3]).sum()])
print(f"load balance: net Fx {bal[0]:.2e} Fz {bal[1]:.2e} My {bal[2]:.2e}  ({len(S)} tray nodes)")
if np.abs(bal).max() > 1e-6:
    sys.exit("loads don't balance, the pins would carry them, fix that first")

# --- supports: mirror plane (uy = 0) + 3 pins to stop rigid motion (reactions ~0) ---
fixed = set((np.where(npy < 1e-9)[0] * 3 + 1).tolist())
k0 = int(round((BAY_Z0 + LZ / 2) / h))
pin = [g.node(NX // 2, 0, k0), g.node(NX // 2 + 3, 0, k0)]
fixed |= {pin[0] * 3 + 0, pin[0] * 3 + 2, pin[1] * 3 + 2}
fixed = np.array(sorted(fixed))

# --- go ---
volfrac = MASS / (2 * LX * LY * LZ * RHO_MAT)
print(f"target {MASS} kg -> volfrac {volfrac:.4f}")
rho, U = topopt.run(g, f, fixed, solid, void, volfrac, rmin=RMIN, iters=ITERS, tag="body")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
os.makedirs(out, exist_ok=True)
np.savez_compressed(os.path.join(out, f"{NAME}.npz"), rho=rho.reshape(NX, NY, NZ), h=h, origin=g.o, U=U, mirror_y=True)
print(f"solid voxels give {2*(rho > 0.5).sum()*h**3*RHO_MAT:.2f} kg for the frame (budget 4.5 kg)")
