#fem3d.py  Hex FEM guts for the topopt
# Grid numbering, 8-node hex stiffness, fast re-assembly and a PCG solve with AMG (pyamg). Knows nothing about Mac.
import numpy as np
import scipy.sparse as sp
import pyamg

CORNERS = np.array([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)])


def d_matrix(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    D = np.zeros((6, 6)); D[:3, :3] = lam
    D[range(3), range(3)] += 2 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    return D


def b_matrix(h, gx, gy, gz):
    s = CORNERS * 2 - 1
    dN = np.zeros((8, 3))
    dN[:, 0] = 0.125 * s[:, 0] * (1 + s[:, 1] * gy) * (1 + s[:, 2] * gz)
    dN[:, 1] = 0.125 * s[:, 1] * (1 + s[:, 0] * gx) * (1 + s[:, 2] * gz)
    dN[:, 2] = 0.125 * s[:, 2] * (1 + s[:, 0] * gx) * (1 + s[:, 1] * gy)
    dN *= 2 / h
    B = np.zeros((6, 24))
    for a in range(8):
        B[0, 3*a] = dN[a, 0]; B[1, 3*a+1] = dN[a, 1]; B[2, 3*a+2] = dN[a, 2]
        B[3, 3*a] = dN[a, 1]; B[3, 3*a+1] = dN[a, 0]
        B[4, 3*a+1] = dN[a, 2]; B[4, 3*a+2] = dN[a, 1]
        B[5, 3*a] = dN[a, 2]; B[5, 3*a+2] = dN[a, 0]
    return B


def hex_ke(h, nu):
    """element stiffness at E = 1, 2x2x2 gauss"""
    D, g, K = d_matrix(1.0, nu), 1 / np.sqrt(3), np.zeros((24, 24))
    for gx in (-g, g):
        for gy in (-g, g):
            for gz in (-g, g):
                B = b_matrix(h, gx, gy, gz)
                K += B.T @ D @ B * (h / 2) ** 3
    return K


class Grid:
    """box of nx*ny*nz cubes of size h, corner at origin o. node n(i,j,k) = i*(ny+1)*(nz+1) + j*(nz+1) + k, same for elements"""
    def __init__(s, nx, ny, nz, h, o=(0.0, 0.0, 0.0)):
        s.nx, s.ny, s.nz, s.h, s.o = nx, ny, nz, h, np.asarray(o, float)
        s.nel, s.nnode = nx * ny * nz, (nx + 1) * (ny + 1) * (nz + 1)
        s.ndof = 3 * s.nnode
        i, j, k = [a.ravel() for a in np.meshgrid(np.arange(nx), np.arange(ny), np.arange(nz), indexing="ij")]
        nn = lambda a, b, c: a * (ny + 1) * (nz + 1) + b * (nz + 1) + c
        en = np.stack([nn(i + a, j + b, k + c) for a, b, c in CORNERS], axis=1)
        s.edof = (en[:, :, None] * 3 + np.arange(3)).reshape(s.nel, 24).astype(np.int32)
        s.ec = np.stack([i + 0.5, j + 0.5, k + 0.5], 1) * h + s.o   # element centres
        ni, nj, nk = [a.ravel() for a in np.meshgrid(np.arange(nx + 1), np.arange(ny + 1), np.arange(nz + 1), indexing="ij")]
        s.nc = np.stack([ni, nj, nk], 1) * h + s.o                  # node coords
        s.node = nn


class Assembler:
    """works out once where every element entry lands in the global CSR, then each iteration is one bincount.
    fixed dofs: row + column zeroed, diagonal kept, so K stays SPD and 3x3 blocked for the AMG"""
    def __init__(s, g, KE, fixed):
        s.g, s.KEf = g, KE.ravel()
        isfix = np.zeros(g.ndof, bool); isfix[fixed] = True
        r = np.repeat(g.edof, 24, axis=1).ravel()
        c = np.tile(g.edof, (1, 24)).ravel()
        drop = (r != c) & (isfix[r] | isfix[c])
        key = r.astype(np.int64) * g.ndof + c
        del r, c
        uniq, inv = np.unique(key[~drop], return_inverse=True)
        s.nnz = uniq.size
        s.slot = np.full(key.size, s.nnz, np.int32)   # dropped entries go in a bin we throw away
        s.slot[~drop] = inv
        del key, inv, drop
        s.indices = (uniq % g.ndof).astype(np.int32)
        s.indptr = np.searchsorted(uniq // g.ndof, np.arange(g.ndof + 1)).astype(np.int32)
        print(f"assembler: {g.ndof} dofs, {s.nnz} nonzeros", flush=True)

    def __call__(s, Ex):
        w = (Ex[:, None] * s.KEf[None, :]).ravel()
        data = np.bincount(s.slot, weights=w, minlength=s.nnz + 1)[:s.nnz]
        return sp.csr_matrix((data, s.indices, s.indptr), shape=(s.g.ndof, s.g.ndof))


def rigid_modes(g):
    """6 rigid body modes, the near-nullspace the AMG needs for elasticity"""
    x, y, z = (g.nc - g.nc.mean(0)).T
    B = np.zeros((g.nnode, 3, 6))
    B[:, 0, 0] = B[:, 1, 1] = B[:, 2, 2] = 1
    B[:, 1, 3], B[:, 2, 3] = -z, y
    B[:, 0, 4], B[:, 2, 4] = z, -x
    B[:, 0, 5], B[:, 1, 5] = -y, x
    return B.reshape(g.ndof, 6)


def ring_load(g, nodes, point, F, M=(0, 0, 0)):
    """force F + moment M about point, smeared over nodes like a rigid hub would (bearing seat, bolt ring). returns nodal f"""
    c = g.nc[nodes].mean(0)
    r = g.nc[nodes] - c                                              # around the node centroid so the twist part adds no net force
    M = np.asarray(M, float) + np.cross(np.asarray(point, float) - c, F)  # move the moment over from point to centroid
    I = (r ** 2).sum() * np.eye(3) - r.T @ r
    w = np.linalg.solve(I, M)
    fn = np.asarray(F, float) / len(nodes) + np.cross(w, r)
    f = np.zeros(g.ndof)
    for d in range(3):
        f[nodes * 3 + d] = fn[:, d]
    return f


def solve(K, F, B, X0, tol=1e-5, maxiter=300):
    """PCG with a smoothed aggregation AMG preconditioner, one hierarchy for all load cases (columns of F).
    fills X0 in place, screams if anything doesn't converge"""
    ml = pyamg.smoothed_aggregation_solver(K.tobsr(blocksize=(3, 3)), B=B, max_coarse=1000, coarse_solver="splu")  # default pinv = dense SVD, ate 18 s a call
    its = 0
    for i in range(F.shape[1]):
        res = []
        X0[:, i] = ml.solve(F[:, i], x0=X0[:, i], tol=tol, accel="cg", maxiter=maxiter, residuals=res)
        rel = res[-1] / np.linalg.norm(F[:, i])
        if not np.isfinite(rel) or rel > 10 * tol:
            raise RuntimeError(f"PCG didn't converge on load case {i}: rel residual {rel:.1e} after {len(res)-1} its")
        its += len(res) - 1
    return its


def von_mises(g, U, E, nu, mask):
    """von Mises at element centres, solid material (E) on the strain the optimised part sees. only where mask"""
    S = d_matrix(E, nu) @ b_matrix(g.h, 0, 0, 0)
    s = U[g.edof[mask]] @ S.T
    sx, sy, sz, txy, tyz, txz = s.T
    return np.sqrt(0.5 * ((sx - sy) ** 2 + (sy - sz) ** 2 + (sz - sx) ** 2) + 3 * (txy ** 2 + tyz ** 2 + txz ** 2))
