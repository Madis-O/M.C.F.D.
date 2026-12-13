"""
topopt_body.py: generative design for Mac's body frame. Plain SIMP topology optimization, 3D hex mesh, no deps beyond numpy/scipy/skimage.
Fill a box with metal, push the four hip loads through it, delete whatever isn't carrying anything.
Half model (y >= 0), the other half is a mirror.
usage: python gen/topopt_body.py [iters] [volfrac] [nx]
out:   gen/out/body_rho.npy  gen/out/body_frame.stl
"""
import sys
import os
import time
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 60
VOLFRAC = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
NX = int(sys.argv[3]) if len(sys.argv) > 3 else 72

# --- design space, m. x along the body, y across (half), z up ---
LX, LY, LZ = 0.60, 0.10, 0.125
h = LX / NX
NY, NZ = round(LY / h), round(LZ / h)
LY, LZ = NY * h, NZ * h
E0, NU, EMIN, P = 70e9, 0.33, 70e9 * 1e-9, 3.0   # AlSi10Mg-ish, 3D printed metal
RHO_MAT = 2700.0
RMIN = 1.6                                       # filter radius in elements, sets the smallest bone thickness
HIP_X = 0.25
F_Z, F_X, M_Y = 500.0, 150.0, 60.0               # per hip: vertical N, fore-aft N, pitch couple Nm (the 60 Nm joint cap)

nel = NX * NY * NZ
print(f"mesh {NX}x{NY}x{NZ} = {nel} elements, h = {h*1000:.1f} mm")


def hex_ke(h, E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    D = np.zeros((6, 6)); D[:3, :3] = lam
    D[range(3), range(3)] += 2 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    s = np.array([[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
    g = 1 / np.sqrt(3)
    K = np.zeros((24, 24))
    for gx in (-g, g):
        for gy in (-g, g):
            for gz in (-g, g):
                dN = np.zeros((8, 3))
                for a in range(8):
                    dN[a, 0] = 0.125 * s[a, 0] * (1 + s[a, 1] * gy) * (1 + s[a, 2] * gz)
                    dN[a, 1] = 0.125 * s[a, 1] * (1 + s[a, 0] * gx) * (1 + s[a, 2] * gz)
                    dN[a, 2] = 0.125 * s[a, 2] * (1 + s[a, 0] * gx) * (1 + s[a, 1] * gy)
                dN *= 2 / h
                B = np.zeros((6, 24))
                for a in range(8):
                    B[0, 3*a] = dN[a, 0]; B[1, 3*a+1] = dN[a, 1]; B[2, 3*a+2] = dN[a, 2]
                    B[3, 3*a] = dN[a, 1]; B[3, 3*a+1] = dN[a, 0]
                    B[4, 3*a+1] = dN[a, 2]; B[4, 3*a+2] = dN[a, 1]
                    B[5, 3*a] = dN[a, 2]; B[5, 3*a+2] = dN[a, 0]
                K += B.T @ D @ B * (h / 2) ** 3
    return K


KE = hex_ke(h, 1.0, NU)  # unit E, scale per element later

# node n(i,j,k) = i*(NY+1)*(NZ+1) + j*(NZ+1) + k, element e(i,j,k) = i*NY*NZ + j*NZ + k
nn = lambda i, j, k: i * (NY + 1) * (NZ + 1) + j * (NZ + 1) + k
ii, jj, kk = np.meshgrid(np.arange(NX), np.arange(NY), np.arange(NZ), indexing="ij")
ii, jj, kk = ii.ravel(), jj.ravel(), kk.ravel()
corners = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
enodes = np.stack([nn(ii + a, jj + b, kk + c) for a, b, c in corners], axis=1)
edof = (enodes[:, :, None] * 3 + np.arange(3)).reshape(nel, 24)
iK = np.repeat(edof, 24, axis=1).ravel()
jK = np.tile(edof, (1, 24)).ravel()
ndof = 3 * (NX + 1) * (NY + 1) * (NZ + 1)

# --- coordinates ---
ex, ey, ez = (ii + 0.5) * h - LX / 2, (jj + 0.5) * h, (kk + 0.5) * h - LZ / 2   # element centres
nx_, ny_, nz_ = np.meshgrid(np.arange(NX + 1), np.arange(NY + 1), np.arange(NZ + 1), indexing="ij")
npx, npy, npz = nx_.ravel() * h - LX / 2, ny_.ravel() * h, nz_.ravel() * h - LZ / 2
nnodes = npx.size

# --- passive regions: solid hip mounts, void battery bay, solid battery tray floor ---
solid = np.zeros(nel, bool)
for sx in (-1, 1):
    solid |= (np.abs(ex - sx * HIP_X) < 0.035) & (ey > LY - 0.025) & (np.abs(ez) < 0.035)
BAY_Z0, BAY_Z1, BAY_X, BAY_Y = -0.040, 0.010, 0.14, 0.055
void = (np.abs(ex) < BAY_X) & (ey < BAY_Y) & (ez > BAY_Z0) & (ez < BAY_Z1)
tray = (np.abs(ex) < BAY_X) & (ey < BAY_Y) & (ez > BAY_Z0 - 1.5 * h) & (ez <= BAY_Z0)
solid |= tray
solid &= ~void

# --- loads: hip loads in, body inertia balanced on the tray floor nodes only (never on void nodes) ---
f = np.zeros(ndof)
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
S = np.where((npz > BAY_Z0 - 1.5 * h - 1e-9) & (npz < BAY_Z0 + 1e-9) & (np.abs(npx) < BAY_X + 1e-9) & (npy < BAY_Y + 1e-9))[0]
# fz_i = a + b*x_i, fx_i = c ; solve the 3 force balances
A = np.array([[len(S), npx[S].sum(), 0.0],
              [npx[S].sum(), (npx[S] ** 2).sum(), 0.0],
              [0.0, -(npx[S] * 0).sum() + 0.0, len(S)]])
# rows: sum fz = -Fz_t ; moment sum(z*fx - x*fz) = -My_t ; sum fx = -Fx_t
A = np.array([[len(S), npx[S].sum(), 0.0],
              [-npx[S].sum(), -(npx[S] ** 2).sum(), npz[S].sum()],
              [0.0, 0.0, len(S)]])
a, b, c = np.linalg.solve(A, np.array([-Fz_t, -My_t, -Fx_t]))
f[S * 3 + 2] += a + b * npx[S]
f[S * 3 + 0] += c
print(f"load balance: net Fx {f[0::3].sum():.2e} Fz {f[2::3].sum():.2e} My {(npz*f[0::3]-npx*f[2::3]).sum():.2e}  ({len(S)} tray nodes)")

# --- supports: mirror plane (uy = 0) + 3 pins to stop rigid motion (reactions ~0) ---
fixed = set((np.where(npy < 1e-9)[0] * 3 + 1).tolist())
k0 = int(round((BAY_Z0 + LZ / 2) / h))
fixed |= {nn(NX // 2, 0, k0) * 3 + 0, nn(NX // 2, 0, k0) * 3 + 2, nn(NX // 2 + 3, 0, k0) * 3 + 2}
fixed = np.array(sorted(fixed))
free = np.setdiff1d(np.arange(ndof), fixed)

# --- density filter ---
r = int(np.ceil(RMIN)) - 1
rows, cols, vals = [], [], []
for di in range(-r, r + 1):
    for dj in range(-r, r + 1):
        for dk in range(-r, r + 1):
            d = np.sqrt(di*di + dj*dj + dk*dk)
            if d >= RMIN: continue
            i2, j2, k2 = ii + di, jj + dj, kk + dk
            ok = (i2 >= 0) & (i2 < NX) & (j2 >= 0) & (j2 < NY) & (k2 >= 0) & (k2 < NZ)
            rows.append(np.arange(nel)[ok]); cols.append((i2 * NY * NZ + j2 * NZ + k2)[ok]); vals.append(np.full(ok.sum(), RMIN - d))
Hf = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(nel, nel))
Hs = np.asarray(Hf.sum(axis=1)).ravel()

# --- optimize ---
x = np.full(nel, VOLFRAC)
x[solid], x[void] = 1.0, 0.0
xp = Hf @ x / Hs
t0 = time.time()
c0 = None
for it in range(1, ITERS + 1):
    Ex = EMIN + xp ** P * (E0 - EMIN)
    K = sp.csc_matrix((((KE.ravel()[None, :]) * Ex[:, None]).ravel(), (iK, jK)), shape=(ndof, ndof))
    U = np.zeros(ndof)
    U[free] = spl.spsolve(K[free][:, free].tocsc(), f[free])
    ue = U[edof]
    ce = np.einsum("ij,jk,ik->i", ue, KE, ue)
    c = float(np.sum(Ex * ce))
    c0 = c0 or c
    dc = -P * xp ** (P - 1) * (E0 - EMIN) * ce
    dc = Hf @ (dc / Hs)
    dv = Hf @ (np.ones(nel) / Hs)
    l1, l2, move = 0.0, 1e9, 0.2
    while (l2 - l1) / (l1 + l2 + 1e-30) > 1e-4:
        lm = 0.5 * (l1 + l2)
        xn = np.clip(x * np.sqrt(np.maximum(-dc, 1e-30) / dv / lm), np.maximum(x - move, 0), np.minimum(x + move, 1))
        xn[solid], xn[void] = 1.0, 0.0
        xpn = Hf @ xn / Hs
        if xpn.mean() > VOLFRAC: l1 = lm
        else: l2 = lm
    change = np.abs(xn - x).max()
    x, xp = xn, xpn
    print(f"it {it:3d}  compliance {c/c0*100:6.1f}% of start  vol {xp.mean():.3f}  change {change:.3f}  {time.time()-t0:5.0f}s", flush=True)
    if change < 0.01 and it > 25: break

os.makedirs(os.path.join(os.path.dirname(os.path.abspath(__file__)), "out"), exist_ok=True)
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")
rho = xp.reshape(NX, NY, NZ)
np.save(os.path.join(out, "body_rho.npy"), rho)
vol_half = (rho > 0.5).sum() * h ** 3
print(f"solid voxels give {2*vol_half*RHO_MAT:.2f} kg for the frame (budget: frame 3.0 + cage 1.5 = 4.5 kg), design space {LX*LY*2*LZ*RHO_MAT:.0f} kg if solid")
