#topopt_shin.py  Generative shin, problem setup only
# Shin frame: knee axis along y at the origin, foot at z = -0.25. Knee hub lives in the thigh slot, lever pin is a clevis around the rod eye, foot at the bottom. usage: python gen/topopt_shin.py [h_mm] [mass_kg] [iters]
import os
import sys
import numpy as np
import fem3d
import topopt
import linkage as lk

H = float(sys.argv[1]) / 1000 if len(sys.argv) > 1 else 0.002
MASS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.20    # kg, sim guess was 0.20
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 150
RHO_MAT = 2700.0
L = lk.L_SHIN

X0, X1, Y0, Y1, Z0, Z1 = -0.030, 0.030, -0.020, 0.020, -L - 0.016, 0.026
HUB_Y = 0.0075           # half width inside the thigh slot (slot is 8, 0.5 mm clearance)
HUB_D = 0.09             # stay hub-width this far from the knee or the thigh cheeks eat it at full crouch
KNEE_SEAT = (0.010, 0.016)
PIN_SEAT = (0.004, 0.009)  # 8 mm lever pin
ROD_GAP = 0.004          # half thickness of the rod eye slot in the clevis
FOOT_R = 0.012
CLEAR = 0.008

g = fem3d.Grid(round((X1 - X0) / H), round((Y1 - Y0) / H), round((Z1 - Z0) / H), H, o=(X0, Y0, Z0))
ex, ey, ez = g.ec.T
npx, npy, npz = g.nc.T
rk = np.hypot(ex, ez)
pin = lk.R_LEVER * np.array([np.cos(lk.ALPHA), np.sin(lk.ALPHA)])
rp = np.hypot(ex - pin[0], ez - pin[1])
rf = np.hypot(ex, ez + L)
print(f"shin grid {g.nx}x{g.ny}x{g.nz} = {g.nel} el, h {H*1000:.1f} mm, lever pin at {np.round(pin*1000, 1)} mm")


def seg_dist(px, pz, a, b):
    d = b - a
    t = np.clip(((px - a[0]) * d[0] + (pz - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(px - a[0] - t * d[0], pz - a[1] - t * d[1])


inside = ((ez <= 0) & (ez >= -L)) | (rk <= 0.024) | (rf <= 0.015)
inside &= (rk >= HUB_D) | (np.abs(ey) <= HUB_Y)
void = ~inside
# rod body swinging past the lever pin, in shin coords the thigh direction turns with -q
rod = np.zeros(g.nel, bool)
for q in np.linspace(lk.Q_MIN, lk.Q_MAX, 25):
    up = lk.rot(-q, np.array([0.0, 1.0]))
    rod |= seg_dist(ex, ez, pin, pin + 0.12 * up) < CLEAR
void |= (np.abs(ey) < ROD_GAP) & rod & (rp > PIN_SEAT[1])
void |= (np.abs(ey) < ROD_GAP) & (rp <= PIN_SEAT[1])      # rod eye itself
void |= rk < KNEE_SEAT[0]
void |= rp < PIN_SEAT[0]

solid = (rk >= KNEE_SEAT[0]) & (rk <= KNEE_SEAT[1]) & (np.abs(ey) <= HUB_Y)
solid |= (rp >= PIN_SEAT[0]) & (rp <= PIN_SEAT[1]) & (np.abs(ey) >= ROD_GAP) & (np.abs(ey) <= HUB_Y)
solid |= (rf <= FOOT_R) & (np.abs(ey) <= FOOT_R)
solid &= ~void

# --- support: knee bore pinned (it's a bearing on the pin) ---
nrk, nrp, nrf = np.hypot(npx, npz), np.hypot(npx - pin[0], npz - pin[1]), np.hypot(npx, npz + L)
bore = np.where((np.abs(nrk - KNEE_SEAT[0]) < 0.6 * H) & (np.abs(npy) <= HUB_Y))[0]
fixed = (bore[:, None] * 3 + np.arange(3)).ravel()

# --- loads: foot force at the foot ball, rod force on the clevis bores. moment balanced about the knee by linkage.shin_loads ---
pin_nodes = np.where((np.abs(nrp - PIN_SEAT[0]) < 0.6 * H) & (np.abs(npy) >= ROD_GAP) & (np.abs(npy) <= HUB_Y))[0]
foot_nodes = np.where((nrf <= FOOT_R) & (np.abs(npy) <= FOOT_R))[0]
cols = []
for name, q, f2, fy in lk.load_cases():
    fr, f_rod, fpin, tau = lk.shin_loads(q, f2)
    ff = lk.rot(-q, f2)                  # thigh frame -> shin frame
    fr2 = lk.rot(-q, f_rod)
    col = fem3d.ring_load(g, foot_nodes, (0, 0, -L), (ff[0], fy, ff[1]))
    col += fem3d.ring_load(g, pin_nodes, (pin[0], 0, pin[1]), (fr2[0], 0, fr2[1]))
    m_knee = (-L * ff[0]) - (pin[0] * fr2[1] - pin[1] * fr2[0])   # z*fx - x*fz summed, should be ~0
    print(f"  case {name:6s}: foot {np.round(ff)} y {fy:.0f}  rod {np.round(fr2)} N  leftover knee moment {m_knee:.1e} Nm")
    if abs(m_knee) > 1e-6:
        sys.exit("shin moment doesn't balance about the knee, linkage.shin_loads is lying")
    cols.append(col)
f = np.stack(cols, 1)
print(f"{len(bore)} knee bore nodes, {len(pin_nodes)} pin nodes, {len(foot_nodes)} foot nodes, solid share {solid.mean():.3f}")

volfrac = MASS / (g.nel * H ** 3 * RHO_MAT)
print(f"target {MASS} kg -> volfrac {volfrac:.4f}")
rho, U = topopt.run(g, f, fixed, solid, void, volfrac, rmin=max(1.5, 0.004 / H), iters=ITERS, tag="shin")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
np.savez_compressed(os.path.join(out, "shin.npz"), rho=rho.reshape(g.nx, g.ny, g.nz), h=H, origin=g.o, U=U, mirror_y=False)
print(f"solid voxels give {(rho > 0.5).sum()*H**3*RHO_MAT:.3f} kg")
