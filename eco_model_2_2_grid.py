"""Grid Model 2.2: grid Model 2.1 with population-dependent extinction.

E_{i,s} = min(1, E_ref * (X_ref,s / X_{i,s})^x), with E_ref = e / A^x (0.316 for the
default grid parameters), x = 1.5, X_ref = (C* = 11.0618, B* = 4.2613), the coexistence
equilibrium at delta = 0.5, Ni = 50. X = 0 gives E = 1. Everything else as Model 2.1
(eco_model_2_1_grid.py), which this file imports.
"""

import random

import numpy as np

from eco_model_2_1_grid import (manhattan_distance_matrix, NUMBA_AVAILABLE,
                                _sim_rk4_single)
if NUMBA_AVAILABLE:
    from eco_model_2_1_grid import _sim_rk4_single_jit

X_REF_C, X_REF_B = 11.061776, 4.261311


def _ext(X, E_ref, X_ref, x):
    out = np.ones_like(X)
    pos = X > X_ref * E_ref ** (1.0 / x)     # below this E = 1 (also avoids overflow)
    out[pos] = E_ref * (X_ref / X[pos]) ** x
    return out


def sim_run_grid_22(N_grid, Ni, A, eps, m, lamb, Kc, Kb, bc, bb, e, x, alpha, y, delta,
                    N0, C0, R0, B0, initial_state, iter=10, dt=0.01, steps=100000,
                    beta2=1.0, rng_seed=None, record_densities=False):
    """Returns history_chl, history_bra (and per-step stats if record_densities:
    columns = mean C in Chlorella-occupied flasks, mean B in Brachionus-occupied flasks,
    fraction of flasks with Brachionus but no Chlorella)."""
    if rng_seed is not None:
        random.seed(rng_seed)
    P = N_grid * N_grid
    D = manhattan_distance_matrix(N_grid).astype(float)
    Kmat = np.exp(-alpha * D)
    np.fill_diagonal(Kmat, 0.0)
    pc = np.array([int(initial_state[i][j][0]) for i in range(N_grid) for j in range(N_grid)])
    pb = np.array([int(initial_state[i][j][1]) for i in range(N_grid) for j in range(N_grid)])
    Nv = np.full(P, float(N0)); Cv = C0 * pc.astype(float)
    Rv = R0 * pb.astype(float); Bv = B0 * pb.astype(float)
    E_ref = min(1.0, e / A ** x)
    hc = np.zeros((iter, N_grid, N_grid), dtype=np.int8); hb = np.zeros_like(hc)
    stats = []
    integ = _sim_rk4_single_jit if NUMBA_AVAILABLE else _sim_rk4_single
    for t in range(iter):
        hc[t] = pc.reshape(N_grid, N_grid); hb[t] = pb.reshape(N_grid, N_grid)
        for p in range(P):
            Nv[p], Cv[p], Rv[p], Bv[p] = integ(Nv[p], Cv[p], Rv[p], Bv[p], dt, steps, delta, Ni,
                                               Kc, Kb, bc, bb, eps, m, lamb)
        if record_densities:
            stats.append((Cv[pc == 1].mean() if pc.any() else 0.0,
                          Bv[pb == 1].mean() if pb.any() else 0.0,
                          float(((pb == 1) & (pc == 0)).mean())))
        inC, inR, inB = Kmat @ (pc * Cv), Kmat @ (pb * Rv), Kmat @ (pb * Bv)
        colC = np.where(inC > 0, inC**2 / (inC**2 + y**2), 0.0)
        colB = np.where(inB > 0, inB**2 / (inB**2 + y**2), 0.0)
        EC = _ext(Cv * pc, E_ref, X_REF_C, x)          # new: population-dependent
        EB = _ext(Bv * pb, E_ref, X_REF_B, x)
        u1 = np.array([random.random() for _ in range(P)]); u2 = np.array([random.random() for _ in range(P)])
        nc = np.where(pc == 1, (u1 >= EC), (u1 < colC)).astype(int)
        nb = np.where(pb == 1, (u2 >= EB), (u2 < colB)).astype(int)
        Cv = (Cv + beta2 * inC) * nc; Rv = (Rv + beta2 * inR) * nb; Bv = (Bv + beta2 * inB) * nb
        pc, pb = nc, nb
    if record_densities:
        return hc, hb, np.array(stats)
    return hc, hb
