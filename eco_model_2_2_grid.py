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


# =============================================================================
# Tracking variant (added 17 Dec 2026 for the (Ni, delta) sweep)
# =============================================================================
# Same model as sim_run_grid_22, plus:
#   * the minimum C and B reached DURING each chemostat interval is recorded per flask
#     (catches deep troughs of large-amplitude cycles that recover before the interval
#     ends, which end-of-interval checks miss);
#   * optional cutoff x_min (default 0 = off, i.e. exactly Model 2.2): if C falls below
#     x_min at any RK4 step it is set to 0; if B falls below x_min, B and R are set to 0
#     (a population that small is treated as extinct).
# All 100 flasks are integrated inside one compiled loop.

if NUMBA_AVAILABLE:
    from numba import njit

    @njit(cache=True)
    def _rk4_grid_track(Nv, Cv, Rv, Bv, dt, steps, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb, x_min):
        # Integrates each flask for time T = dt*steps with RK4 and an ADAPTIVE step
        # h = min(dt, 1/L), L a bound on the local rates (largest Jacobian entries).
        # With large densities (high Ni plus immigrants) the nutrient equation becomes
        # stiff (rate ~ bc*C/Kc) and a fixed dt = 0.01 makes RK4 unstable (NaN).
        P = Nv.shape[0]
        minC = np.empty(P); minB = np.empty(P)
        T_total = dt * steps
        for p in range(P):
            N = Nv[p]; C = Cv[p]; R = Rv[p]; B = Bv[p]
            mc = C; mb = B
            t = 0.0
            while t < T_total - 1e-12:
                L = delta + m + lamb + bc + bb + bc * C / Kc + bb * B / (eps * Kb)
                h = dt
                if 1.0 / L < h:
                    h = 1.0 / L
                if t + h > T_total:
                    h = T_total - t
                t += h
                # one RK4 step of size h (same equations as the rest of the code)
                Fc = bc * N / (Kc + N); Fb = bb * C / (Kb + C)
                k1N = delta * (Ni - N) - Fc * C; k1C = Fc * C - Fb * B / eps - delta * C
                k1R = Fb * R - (delta + m + lamb) * R; k1B = Fb * R - (delta + m) * B
                N2 = N + 0.5 * h * k1N; C2 = C + 0.5 * h * k1C; R2 = R + 0.5 * h * k1R; B2 = B + 0.5 * h * k1B
                Fc = bc * N2 / (Kc + N2); Fb = bb * C2 / (Kb + C2)
                k2N = delta * (Ni - N2) - Fc * C2; k2C = Fc * C2 - Fb * B2 / eps - delta * C2
                k2R = Fb * R2 - (delta + m + lamb) * R2; k2B = Fb * R2 - (delta + m) * B2
                N3 = N + 0.5 * h * k2N; C3 = C + 0.5 * h * k2C; R3 = R + 0.5 * h * k2R; B3 = B + 0.5 * h * k2B
                Fc = bc * N3 / (Kc + N3); Fb = bb * C3 / (Kb + C3)
                k3N = delta * (Ni - N3) - Fc * C3; k3C = Fc * C3 - Fb * B3 / eps - delta * C3
                k3R = Fb * R3 - (delta + m + lamb) * R3; k3B = Fb * R3 - (delta + m) * B3
                N4 = N + h * k3N; C4 = C + h * k3C; R4 = R + h * k3R; B4 = B + h * k3B
                Fc = bc * N4 / (Kc + N4); Fb = bb * C4 / (Kb + C4)
                k4N = delta * (Ni - N4) - Fc * C4; k4C = Fc * C4 - Fb * B4 / eps - delta * C4
                k4R = Fb * R4 - (delta + m + lamb) * R4; k4B = Fb * R4 - (delta + m) * B4
                N += h / 6.0 * (k1N + 2 * k2N + 2 * k3N + k4N)
                C += h / 6.0 * (k1C + 2 * k2C + 2 * k3C + k4C)
                R += h / 6.0 * (k1R + 2 * k2R + 2 * k3R + k4R)
                B += h / 6.0 * (k1B + 2 * k2B + 2 * k3B + k4B)
                if x_min > 0.0:
                    if C < x_min:
                        C = 0.0
                    if B < x_min:
                        B = 0.0; R = 0.0
                if C < mc:
                    mc = C
                if B < mb:
                    mb = B
            Nv[p] = N; Cv[p] = C; Rv[p] = R; Bv[p] = B
            minC[p] = mc; minB[p] = mb
        return minC, minB


def sim_run_grid_22_track(N_grid, Ni, A, eps, m, lamb, Kc, Kb, bc, bb, e, x, alpha, y, delta,
                          N0, C0, R0, B0, initial_state, iter=10, dt=0.01, steps=100000,
                          beta2=1.0, rng_seed=None, x_min=0.0):
    """Grid Model 2.2 with within-interval minima (and optional cutoff x_min).

    Returns hc, hb (iter x N x N occupancy, int8), minC, minB (iter x P: minimum density
    during each interval, NaN where the species was absent at the start of the interval),
    dens (iter x 2: mean end-of-interval C and B over occupied flasks)."""
    if not NUMBA_AVAILABLE:
        raise RuntimeError("sim_run_grid_22_track needs numba")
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
    minC = np.full((iter, P), np.nan); minB = np.full((iter, P), np.nan)
    dens = np.zeros((iter, 2))
    for t in range(iter):
        hc[t] = pc.reshape(N_grid, N_grid); hb[t] = pb.reshape(N_grid, N_grid)
        mc, mb = _rk4_grid_track(Nv, Cv, Rv, Bv, dt, steps, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb, x_min)
        minC[t] = np.where(pc == 1, mc, np.nan); minB[t] = np.where(pb == 1, mb, np.nan)
        dens[t] = (Cv[pc == 1].mean() if pc.any() else 0.0, Bv[pb == 1].mean() if pb.any() else 0.0)
        inC, inR, inB = Kmat @ (pc * Cv), Kmat @ (pb * Rv), Kmat @ (pb * Bv)
        colC = np.where(inC > 0, inC**2 / (inC**2 + y**2), 0.0)
        colB = np.where(inB > 0, inB**2 / (inB**2 + y**2), 0.0)
        EC = _ext(Cv * pc, E_ref, X_REF_C, x)
        EB = _ext(Bv * pb, E_ref, X_REF_B, x)
        u1 = np.array([random.random() for _ in range(P)]); u2 = np.array([random.random() for _ in range(P)])
        nc = np.where(pc == 1, (u1 >= EC), (u1 < colC)).astype(int)
        nb = np.where(pb == 1, (u2 >= EB), (u2 < colB)).astype(int)
        Cv = (Cv + beta2 * inC) * nc; Rv = (Rv + beta2 * inR) * nb; Bv = (Bv + beta2 * inB) * nb
        pc, pb = nc, nb
    return hc, hb, minC, minB, dens
