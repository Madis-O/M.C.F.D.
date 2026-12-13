#topopt_abad.py  Generative ab/ad bracket, problem setup only
# Frame: origin on the ab/ad axis at the hip, x forward (= ab/ad axis), y outward, z up. Left side, right is a mirror.
# Bolts to the ab/ad motor output at the back, holds the knee+hip motor stack (2x 100x40 pancakes, axis along y) by its stator rings. usage: python gen/topopt_abad.py [h_mm] [mass_kg] [iters]
import os
import sys
import numpy as np
import fem3d
import topopt
import linkage as lk

H = float(sys.argv[1]) / 1000 if len(sys.argv) > 1 else 0.0025
MASS = float(sys.argv[2]) if len(sys.argv) > 2 else 0.25    # kg, sim has no bracket, it hides in the 2.4 kg actuator cluster
ITERS = int(sys.argv[3]) if len(sys.argv) > 3 else 150
RHO_MAT = 2700.0

AB_OFF = 0.06                      # thigh plane outboard of the ab/ad axis (sim AB_OFFSET)
MOT_R, MOT_T = 0.050, 0.040        # placeholder pancake, 100 x 40 mm
STACK_Y = (AB_OFF - 0.025 - 2 * MOT_T, AB_OFF - 0.025)   # knee motor inboard, hip motor outboard, thigh flange face at the outer end
FLANGE_X = -0.065                  # ab/ad output face
FLANGE_R = (0.030, 0.045)
X0, X1, Y0, Y1, Z0, Z1 = FLANGE_X, 0.060, STACK_Y[0] - 0.010, 0.050, -0.060, 0.060

g = fem3d.Grid(round((X1 - X0) / H), round((Y1 - Y0) / H), round((Z1 - Z0) / H), H, o=(X0, Y0, Z0))
ex, ey, ez = g.ec.T
npx, npy, npz = g.nc.T
rs = np.hypot(ex, ez)              # radius about the stack axis (y)
ra = np.hypot(ey, ez)              # radius about the ab/ad axis (x)
print(f"abad grid {g.nx}x{g.ny}x{g.nz} = {g.nel} el, h {H*1000:.1f} mm, stack y {np.round(np.array(STACK_Y)*1000)} mm")

# motor stack is a keep-out, plus the thigh swinging past outboard of it
void = (rs < MOT_R) & (ey > STACK_Y[0]) & (ey < STACK_Y[1])
void |= ey >= STACK_Y[1]                                    # thigh + its flange live out there
# stator mounts: back-face bolt ring of the knee motor, collar round the hip motor housing
back = (rs >= FLANGE_R[0]) & (rs <= FLANGE_R[1]) & (ey <= STACK_Y[0]) & (ey > STACK_Y[0] - 0.005)
collar = (rs >= MOT_R) & (rs < MOT_R + 0.005) & (ey > STACK_Y[1] - 0.012) & (ey < STACK_Y[1])
flange = (ra >= FLANGE_R[0]) & (ra <= FLANGE_R[1]) & (ex < FLANGE_X + 0.005)
solid = (back | collar | flange) & ~void

# --- support: ab/ad output face clamped ---
nra = np.hypot(npy, npz)
clamp = np.where((npx < FLANGE_X + 1e-9) & (nra >= FLANGE_R[0] - 1e-9) & (nra <= FLANGE_R[1] + 1e-9))[0]
fixed = (clamp[:, None] * 3 + np.arange(3)).ravel()

# --- loads: foot force + its moment, into the stack through both stator mounts as one rigid lump ---
nrs = np.hypot(npx, npz)
mount = np.where(((nrs >= FLANGE_R[0]) & (nrs <= FLANGE_R[1]) & (np.abs(npy - STACK_Y[0]) < 0.6 * H)) |
                 ((np.abs(nrs - MOT_R) < 0.6 * H) & (npy > STACK_Y[1] - 0.012) & (npy < STACK_Y[1])))[0]
F = lk.F_DESIGN
h_st, h_cr = 0.39, 2 * lk.L_THIGH * np.cos(-lk.Q_MIN / 2)
cases = [("stand", (0, AB_OFF, -h_st), (0, 0, F)),
         ("brake", (0.12, AB_OFF, -h_st), (-lk.MU * F, 0, F)),
         ("push", (-0.12, AB_OFF, -h_st), (lk.MU * F, 0, F)),
         ("side_out", (0, AB_OFF, -h_st), (0, lk.MU * F, F)),
         ("side_in", (0, AB_OFF, -h_st), (0, -lk.MU * F, F)),
         ("crouch", (0, AB_OFF, -h_cr), (0, 0, 3 * lk.TAU_CAP / (lk.L_SHIN * np.sin(-lk.Q_MIN / 2))))]
cols = []
for name, p, fv in cases:
    cols.append(fem3d.ring_load(g, mount, p, fv))
    M = np.cross(p, fv)
    print(f"  case {name:8s}: foot {np.round(fv)} N at {np.round(np.array(p)*1000)} mm, moment about hip {np.round(M)} Nm")
f = np.stack(cols, 1)
print(f"{len(clamp)} clamped nodes, {len(mount)} mount nodes, solid share {solid.mean():.3f}")

volfrac = MASS / (g.nel * H ** 3 * RHO_MAT)
print(f"target {MASS} kg -> volfrac {volfrac:.4f}")
rho, U = topopt.run(g, f, fixed, solid, void, volfrac, rmin=max(1.5, 0.005 / H), iters=ITERS, tag="abad")

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
np.savez_compressed(os.path.join(out, "abad.npz"), rho=rho.reshape(g.nx, g.ny, g.nz), h=H, origin=g.o, U=U, mirror_y=False)
print(f"solid voxels give {(rho > 0.5).sum()*H**3*RHO_MAT:.3f} kg")
