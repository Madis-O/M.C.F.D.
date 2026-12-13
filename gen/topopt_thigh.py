#topopt_thigh.py  Generative thigh, problem setup only
# Thigh frame: hip axis along y at the origin, knee at z = -0.25, x forward, +y = motor side. Hip flange bolts to the motor, twin knee seats, slot down the middle for the 4-bar rod. usage: python gen/topopt_thigh.py [h_mm] [mass_kg] [iters] [skip cases, comma list or none] [knock|-] [out name]
import os
import sys
import numpy as np
import fem3d
import topopt
import linkage as lk

RHO_MAT = 2700.0
L = lk.L_THIGH

# --- design space, m ---
X0, X1, Y0, Y1, Z0, Z1 = -0.055, 0.055, -0.025, 0.025, -L - 0.0275, 0.0525
SLOT = 0.008             # half width of the middle slot, rod + crank + lever + shin hub live in there
FLANGE_R = (0.030, 0.045)  # bolt ring for the 100 mm motor, ~80 mm bolt circle
FLANGE_T = 0.005
BORE_HIP = 0.0125        # crank shaft comes through the hollow hip motor
KNEE_SEAT = (0.010, 0.018)  # bearing seat ring in each cheek
CLEAR = 0.009            # rod/arm half thickness + clearance around the linkage sweep

def seg_dist(px, pz, a, b):
    """distance from points to segment a-b in the x-z plane"""
    d = b - a
    t = np.clip(((px - a[0]) * d[0] + (pz - a[1]) * d[1]) / (d @ d), 0, 1)
    return np.hypot(px - a[0] - t * d[0], pz - a[1] - t * d[1])


def setup(H, skip=("brake", "push"), knock=False):
    """builds the thigh problem. skip = load cases to leave out, knock = add the sideways knock (recheck only)"""
    g = fem3d.Grid(round((X1 - X0) / H), round((Y1 - Y0) / H), round((Z1 - Z0) / H), H, o=(X0, Y0, Z0))
    ex, ey, ez = g.ec.T
    npx, npy, npz = g.nc.T
    rh = np.hypot(ex, ez)
    rk = np.hypot(ex, ez + L)
    print(f"thigh grid {g.nx}x{g.ny}x{g.nz} = {g.nel} el, h {H*1000:.1f} mm")

    # envelope: straight between the axes, round ends so the shin and motor housing can swing past
    inside = ((ez <= 0) & (ez >= -L)) | (rh <= 0.052) | (rk <= 0.024)
    void = ~inside

    # linkage sweep in the slot: crank arm, rod, lever arm at every knee angle in range
    knee = np.array([0.0, -L])
    sweep = np.zeros(g.nel, bool)
    for q in np.linspace(lk.Q_MIN, lk.Q_MAX, 25):
        c = lk.lever_in_thigh(q)
        for a, b in [(np.zeros(2), c), (c, knee + c), (knee, knee + c)]:
            sweep |= seg_dist(ex, ez, a, b) < CLEAR
    void |= (np.abs(ey) < SLOT) & (sweep | (rk < 0.026))     # rk: shin hub turning in the slot
    void |= rh < BORE_HIP
    void |= rk < KNEE_SEAT[0]

    solid = (rh >= FLANGE_R[0]) & (rh <= FLANGE_R[1]) & (ey > Y1 - FLANGE_T)
    solid |= (rk >= KNEE_SEAT[0]) & (rk <= KNEE_SEAT[1]) & (np.abs(ey) >= SLOT)
    solid &= ~void

    # --- supports: motor face of the flange clamped ---
    nrh = np.hypot(npx, npz)
    clamp = np.where((npy > Y1 - 1e-9) & (nrh >= FLANGE_R[0] - 1e-9) & (nrh <= FLANGE_R[1] + 1e-9))[0]
    fixed = (clamp[:, None] * 3 + np.arange(3)).ravel()

    # --- loads: knee pin pushes on the thigh = -(pin force on the shin), smeared over both bearing bores ---
    nrk = np.hypot(npx, npz + L)
    bore = np.where((nrk < KNEE_SEAT[0] + 0.6 * H) & (nrk > KNEE_SEAT[0] - 0.6 * H) & (np.abs(npy) >= SLOT))[0]
    cols = []
    names = []
    for name, q, f2, fy in lk.load_cases(knock=knock):
        if name in skip:   # thigh only sees the knee pin, brake + push land within 5% of stand. halves the solve time
            continue
        names.append(name)
        fr, _, fpin, tau = lk.shin_loads(q, f2)
        F = np.array([-fpin[0], fy, -fpin[1]])
        foot = lk.rot(q, np.array([0.0, -lk.L_SHIN]))
        M = np.cross([foot[0], 0, foot[1]], [0, fy, 0])            # sideways foot force twists the knee
        cols.append(fem3d.ring_load(g, bore, (0, 0, -L), F, M))
        print(f"  case {name:6s}: knee pin {np.round(F)} N, moment {np.round(M)} Nm")
    f = np.stack(cols, 1)
    print(f"{len(clamp)} clamped nodes, {len(bore)} bore nodes, solid share {solid.mean():.3f}")
    return g, f, fixed, solid, void, names


if __name__ == "__main__":
    H = float(sys.argv[1]) / 1000 if len(sys.argv) > 1 else 0.0025
    MASS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.30    # kg, sim had 0.25 as a guess
    ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 120
    SKIP = () if len(sys.argv) > 4 and sys.argv[4] == "none" else tuple(sys.argv[4].split(",")) if len(sys.argv) > 4 else ("brake", "push")
    KNOCK = len(sys.argv) > 5 and sys.argv[5] == "knock"
    NAME = sys.argv[6] if len(sys.argv) > 6 else "thigh"    # thigh_v2 etc, never eat the last good one
    g, f, fixed, solid, void, names = setup(H, SKIP, KNOCK)
    print(f"optimising for: {', '.join(names)}")
    volfrac = MASS / (g.nel * H ** 3 * RHO_MAT)
    print(f"target {MASS} kg -> volfrac {volfrac:.4f}")
    rho, U = topopt.run(g, f, fixed, solid, void, volfrac, rmin=max(1.5, 0.005 / H), iters=ITERS, tag="thigh")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, f"{NAME}.npz"), rho=rho.reshape(g.nx, g.ny, g.nz), h=H, origin=g.o, U=U, mirror_y=False)
    print(f"solid voxels give {(rho > 0.5).sum()*H**3*RHO_MAT:.3f} kg")
