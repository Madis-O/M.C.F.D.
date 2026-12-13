#topopt.py  The SIMP loop, problem-agnostic
# Give it a grid, loads, supports and solid/void masks, it carves away whatever isn't carrying load. Density filter + tanh projection so the result is crisp 0/1, not grey mush.
import time
import numpy as np
from scipy import ndimage
import fem3d

E0, NU, EMIN, P = 70e9, 0.33, 70e9 * 1e-6, 3.0   # AlSi10Mg printed. EMIN 1e-6 not 1e-9, the AMG chokes on 1e9 contrast


def make_filter(g, rmin):
    """cone filter as a 3D convolution, reflect at the walls (matches the mirror plane)"""
    r = int(np.ceil(rmin)) - 1
    d = np.sqrt(sum(a ** 2 for a in np.meshgrid(*[np.arange(-r, r + 1)] * 3, indexing="ij")))
    w = np.maximum(0, rmin - d)
    w /= w.sum()
    shape = (g.nx, g.ny, g.nz)
    return lambda v: ndimage.correlate(v.reshape(shape), w, mode="reflect").ravel()


def project(xt, beta, eta=0.5):
    t = np.tanh(beta * eta)
    den = t + np.tanh(beta * (1 - eta))
    xp = (t + np.tanh(beta * (xt - eta))) / den
    return xp, beta * (1 - np.tanh(beta * (xt - eta)) ** 2) / den


def run(g, f, fixed, solid, void, volfrac, rmin=2.0, iters=120, beta_max=16, tag="topopt"):
    KE = fem3d.hex_ke(g.h, NU)
    asm = fem3d.Assembler(g, KE, fixed)
    B = fem3d.rigid_modes(g)
    f = f.reshape(g.ndof, -1).copy(); f[fixed] = 0       # columns = load cases, compliance gets summed over them
    nlc = f.shape[1]
    filt = make_filter(g, rmin)
    passive = solid | void
    if volfrac <= solid.mean():
        raise ValueError(f"volfrac {volfrac:.3f} is below the forced-solid share {solid.mean():.3f}, nothing left to design")

    x = np.full(g.nel, volfrac); x[solid], x[void] = 1.0, 0.0
    beta, since_beta, c0, t0 = 1.0, 0, None, time.time()
    U = np.zeros((g.ndof, nlc))

    def fea(Ex):
        its = fem3d.solve(asm(Ex), f, B, U)
        ce = np.zeros(g.nel)
        for i in range(nlc):
            ue = U[g.edof, i]
            ce += np.einsum("ij,jk,ik->i", ue, KE, ue)
        return ce, its

    def physical(x):
        xp, dp = project(filt(x), beta)
        xp[solid], xp[void] = 1.0, 0.0
        dp[passive] = 0.0
        return xp, dp

    xp, dp = physical(x)
    for it in range(1, iters + 1):
        Ex = EMIN + xp ** P * (E0 - EMIN)
        ce, cg_its = fea(Ex)
        c = float(Ex @ ce)
        c0 = c0 or c
        dc = filt(-P * xp ** (P - 1) * (E0 - EMIN) * ce * dp)
        dv = filt(dp / g.nel)
        dc = np.minimum(dc, -1e-30)
        dv = np.maximum(dv, 1e-30)
        l1, l2, move = 0.0, 1e12, 0.1
        while (l2 - l1) / (l1 + l2 + 1e-30) > 1e-5:
            lm = 0.5 * (l1 + l2)
            xn = np.clip(x * np.sqrt(-dc / dv / lm), np.maximum(x - move, 0), np.minimum(x + move, 1))
            xn[solid], xn[void] = 1.0, 0.0
            if physical(xn)[0].mean() > volfrac: l1 = lm
            else: l2 = lm
        change = np.abs(xn - x).max()
        x = xn
        since_beta += 1
        if beta < beta_max and (change < 0.02 or since_beta >= 15):  # sharpen the projection step by step
            beta, since_beta = beta * 2, 0
        xp, dp = physical(x)
        grey = np.mean((xp > 0.05) & (xp < 0.95))
        print(f"[{tag}] it {it:3d}  c {c/c0*100:6.2f}%  vol {xp.mean():.4f}  change {change:.3f}  beta {beta:4.0f}  "
              f"grey {grey:.3f}  cg {cg_its:3d}  {time.time()-t0:6.0f}s", flush=True)
        if beta >= beta_max and change < 0.01 and since_beta > 5:
            break

    # one last solve on the final design so U matches what gets meshed
    fea(EMIN + xp ** P * (E0 - EMIN))
    return xp, U
