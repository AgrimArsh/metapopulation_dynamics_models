"""Grid-based ecological model (NxN flasks)

This module generalizes the two-flask model into an NxN grid where distances
between flasks are the Manhattan (taxicab) distances. Most parameters may be
passed as either scalars (applied to all flasks) or NxN arrays to allow
per-flask customization.

API
---
- sim_run_grid(...): run the discrete+continuous simulation on an NxN grid.

The discrete colonization/ extinction step follows the same logic as the
original two-flask model but sums contributions from all other flasks,
weighted by exp(-alpha_target * distance).

Return value from `sim_run_grid`:
- `history_chl`, `history_bra`: NumPy arrays with shape `(iter, N, N)` giving
  presence (0/1) of each species at each discrete observation step.

"""

from typing import Sequence, Tuple
import numpy as np
import random
import math

# Optional Numba for performance-critical kernels
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False


def _ensure_matrix(x, N, name="param"):
    """Return an (N,N) numpy array for scalar or array-like `x`.

    Raises ValueError if `x` has an incompatible shape.
    """
    if np.isscalar(x):
        return np.full((N, N), x, dtype=float)
    arr = np.asarray(x, dtype=float)
    if arr.shape == (N, N):
        return arr
    raise ValueError(f"{name} must be scalar or shape ({N},{N})")


def manhattan_distance_matrix(N: int) -> np.ndarray:
    """Return pairwise Manhattan distances between N*N grid cells.

    Returns an array of shape (N*N, N*N) where element (p, q) is the Manhattan
    distance between flattened cell indices p and q.
    """
    coords = [(i, j) for i in range(N) for j in range(N)]
    P = N * N
    D = np.zeros((P, P), dtype=int)
    for p, (i1, j1) in enumerate(coords):
        for q, (i2, j2) in enumerate(coords):
            D[p, q] = abs(i1 - i2) + abs(j1 - j2)
    return D


def _rhs_scalar(N, C, R, B, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb):
    """Right-hand side derivatives for a single flask's continuous model.

    This matches the dynamics in the original two-flask implementation but
    takes all model parameters explicitly so each flask can have its own
    parameters.

    Returns d(parameter)/dt and not d(parameter)
    """
    Fc = bc * N / (Kc + N)
    Fb = bb * C / (Kb + C)
    dN = delta * (Ni - N) - Fc * C
    dC = Fc * C - Fb * B / eps - delta * C
    dR = Fb * R - (delta + m + lamb) * R
    dB = Fb * R - (delta + m) * B
    return dN, dC, dR, dB


def _sim_rk4_single(N0, C0, R0, B0, dt, steps, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb):
    """Simple RK4 integrator for one flask.

    Takes default step size h = dt. Returns final values (N, C, R, B) after `steps` integration steps.

    """
    N = float(N0)
    C = float(C0)
    R = float(R0)
    B = float(B0)
    for _ in range(steps):
        k1 = _rhs_scalar(N, C, R, B, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
        k2 = _rhs_scalar(N + 0.5 * dt * k1[0], C + 0.5 * dt * k1[1], R + 0.5 * dt * k1[2], B + 0.5 * dt * k1[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
        k3 = _rhs_scalar(N + 0.5 * dt * k2[0], C + 0.5 * dt * k2[1], R + 0.5 * dt * k2[2], B + 0.5 * dt * k2[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
        k4 = _rhs_scalar(N + dt * k3[0], C + dt * k3[1], R + dt * k3[2], B + dt * k3[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
        N += (dt / 6.0) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0])
        C += (dt / 6.0) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        R += (dt / 6.0) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        B += (dt / 6.0) * (k1[3] + 2 * k2[3] + 2 * k3[3] + k4[3])
    return N, C, R, B


if NUMBA_AVAILABLE:
    @njit(cache=True)
    def _compute_S_all_jit(D, present, A_sources, alpha):
        P = D.shape[0]
        S = np.zeros(P, dtype=np.float64)
        for p in range(P):
            s = 0.0
            ap = alpha[p]
            for j in range(P):
                if present[j] != 0 and j != p:  # FIX: exclude the flask itself (Hanski sum is over j != i)
                    s += A_sources[j] * math.exp(-ap * D[p, j])
            S[p] = s
        return S

    @njit(cache=True)
    def _sim_rk4_single_jit(N0, C0, R0, B0, dt, steps, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb):
        N = N0; C = C0; R = R0; B = B0
        for _ in range(steps):
            Fc = bc * N / (Kc + N)
            Fb = bb * C / (Kb + C)
            k1_N = delta * (Ni - N) - Fc * C
            k1_C = Fc * C - Fb * B / eps - delta * C
            k1_R = Fb * R - (delta + m + lamb) * R
            k1_B = Fb * R - (delta + m) * B

            N2 = N + 0.5 * dt * k1_N
            C2 = C + 0.5 * dt * k1_C
            R2 = R + 0.5 * dt * k1_R
            B2 = B + 0.5 * dt * k1_B
            Fc = bc * N2 / (Kc + N2)
            Fb = bb * C2 / (Kb + C2)
            k2_N = delta * (Ni - N2) - Fc * C2
            k2_C = Fc * C2 - Fb * B2 / eps - delta * C2
            k2_R = Fb * R2 - (delta + m + lamb) * R2
            k2_B = Fb * R2 - (delta + m) * B2

            N3 = N + 0.5 * dt * k2_N
            C3 = C + 0.5 * dt * k2_C
            R3 = R + 0.5 * dt * k2_R
            B3 = B + 0.5 * dt * k2_B
            Fc = bc * N3 / (Kc + N3)
            Fb = bb * C3 / (Kb + C3)
            k3_N = delta * (Ni - N3) - Fc * C3
            k3_C = Fc * C3 - Fb * B3 / eps - delta * C3
            k3_R = Fb * R3 - (delta + m + lamb) * R3
            k3_B = Fb * R3 - (delta + m) * B3  # FIX: was * R3

            N4 = N + dt * k3_N
            C4 = C + dt * k3_C
            R4 = R + dt * k3_R
            B4 = B + dt * k3_B
            Fc = bc * N4 / (Kc + N4)
            Fb = bb * C4 / (Kb + C4)
            k4_N = delta * (Ni - N4) - Fc * C4
            k4_C = Fc * C4 - Fb * B4 / eps - delta * C4
            k4_R = Fb * R4 - (delta + m + lamb) * R4
            k4_B = Fb * R4 - (delta + m) * B4  # FIX: was * R4

            N = N + (dt / 6.0) * (k1_N + 2.0 * k2_N + 2.0 * k3_N + k4_N)
            C = C + (dt / 6.0) * (k1_C + 2.0 * k2_C + 2.0 * k3_C + k4_C)
            R = R + (dt / 6.0) * (k1_R + 2.0 * k2_R + 2.0 * k3_R + k4_R)
            B = B + (dt / 6.0) * (k1_B + 2.0 * k2_B + 2.0 * k3_B + k4_B)
        return N, C, R, B


def sim_run_grid(
    N_grid: int,
    Ni,
    A,
    eps,
    m,
    lamb,
    Kc,
    Kb,
    bc,
    bb,
    e,
    x,
    alpha,
    y,
    beta,
    delta,
    N0,
    C0,
    R0,
    B0,
    initial_state: Sequence[Sequence[Tuple[int, int]]],
    iter: int = 10,
    dt: float = 0.01,
    steps: int = 2000,
    rng_seed: int = None,
):
    """Run the NxN-grid discrete + continuous simulation.

    Parameters
    ----------
    N_grid : int
        Grid dimension (N). Total flasks = N*N.
    Ni, A, eps, m, lamb, Kc, Kb, bc, bb, e, x, alpha, y, beta, delta : scalar or (N,N) array
        Model parameters. Scalars are broadcast to (N,N).
    N0, C0, R0, B0 : scalar or (N,N) array
        Initial continuous-state values per flask.
    initial_state : NxN sequence of 2-tuples
        Occupancy of each flask at start: (chl_present, bra_present) with 0/1 ints.
    iter : int
        Number of discrete migration/observation steps.
    dt, steps : numeric
        Time-step and number of RK4 steps for the continuous integrator per
        discrete interval.
    rng_seed : int or None
        Seed for Python random module for reproducibility.

    Returns
    -------
    history_chl, history_bra : np.ndarray
        Arrays of shape (iter, N, N) with 0/1 presence values recorded each
        discrete step (before migration/extinction update for that step).
    """
    if rng_seed is not None:
        random.seed(rng_seed)

    # Ensure all parameters are NxN matrices
    Ni_m = _ensure_matrix(Ni, N_grid, 'Ni')
    A_m = _ensure_matrix(A, N_grid, 'A')
    eps_m = _ensure_matrix(eps, N_grid, 'eps')
    m_m = _ensure_matrix(m, N_grid, 'm')
    lamb_m = _ensure_matrix(lamb, N_grid, 'lamb')
    Kc_m = _ensure_matrix(Kc, N_grid, 'Kc')
    Kb_m = _ensure_matrix(Kb, N_grid, 'Kb')
    bc_m = _ensure_matrix(bc, N_grid, 'bc')
    bb_m = _ensure_matrix(bb, N_grid, 'bb')
    e_m = _ensure_matrix(e, N_grid, 'e')
    x_m = _ensure_matrix(x, N_grid, 'x')
    alpha_m = _ensure_matrix(alpha, N_grid, 'alpha')
    y_m = _ensure_matrix(y, N_grid, 'y')
    beta_m = _ensure_matrix(beta, N_grid, 'beta')
    delta_m = _ensure_matrix(delta, N_grid, 'delta')

    N0_m = _ensure_matrix(N0, N_grid, 'N0')
    C0_m = _ensure_matrix(C0, N_grid, 'C0')
    R0_m = _ensure_matrix(R0, N_grid, 'R0')
    B0_m = _ensure_matrix(B0, N_grid, 'B0')

    # Parse initial occupancy into two boolean arrays
    present_chl = np.zeros((N_grid, N_grid), dtype=int)
    present_bra = np.zeros((N_grid, N_grid), dtype=int)
    for i in range(N_grid):
        for j in range(N_grid):
            # accept sequence-of-seq of 2-tuples
            present_chl[i, j] = int(initial_state[i][j][0])
            present_bra[i, j] = int(initial_state[i][j][1])

    # Flatten helper
    P = N_grid * N_grid
    coords = [(i, j) for i in range(N_grid) for j in range(N_grid)]
    D = manhattan_distance_matrix(N_grid)  # shape (P,P)

    # Flattened continuous-state arrays for easier loops
    N_curr = N0_m.flatten()
    C_curr = C0_m.flatten()
    R_curr = R0_m.flatten()
    B_curr = B0_m.flatten()

    present_chl_f = present_chl.flatten()
    present_bra_f = present_bra.flatten()

    Ni_f = Ni_m.flatten()
    A_f = A_m.flatten()
    eps_f = eps_m.flatten()
    m_f = m_m.flatten()
    lamb_f = lamb_m.flatten()
    Kc_f = Kc_m.flatten()
    Kb_f = Kb_m.flatten()
    bc_f = bc_m.flatten()
    bb_f = bb_m.flatten()
    e_f = e_m.flatten()
    x_f = x_m.flatten()
    alpha_f = alpha_m.flatten()
    y_f = y_m.flatten()
    beta_f = beta_m.flatten()
    delta_f = delta_m.flatten()

    # Prepare histories
    history_chl = np.zeros((iter, N_grid, N_grid), dtype=int)
    history_bra = np.zeros((iter, N_grid, N_grid), dtype=int)

    for t in range(iter):
        
        # Record present state at this step
        history_chl[t, :, :] = present_chl_f.reshape((N_grid, N_grid))
        history_bra[t, :, :] = present_bra_f.reshape((N_grid, N_grid))

        # Compute colonization metrics for each target cell
        # For target p, compute S_p = sum_j p_j * exp(-alpha_p * D[p,j]) * A_j
        if NUMBA_AVAILABLE:
            S_chl = _compute_S_all_jit(D, present_chl_f, A_f, alpha_f)
            S_bra = _compute_S_all_jit(D, present_bra_f, A_f, alpha_f)
        else:
            # Broadcasted numpy computation: exp(-alpha_p * D_pj) * (A_j * p_j)
            A_present_chl = A_f * present_chl_f
            A_present_bra = A_f * present_bra_f
            offdiag = 1.0 - np.eye(P)  # FIX: exclude the flask itself
            S_chl = (offdiag * np.exp(-alpha_f[:, None] * D) * A_present_chl[None, :]).sum(axis=1)
            S_bra = (offdiag * np.exp(-alpha_f[:, None] * D) * A_present_bra[None, :]).sum(axis=1)

        # Colonization probabilities and immigrant numbers
        C_chl = np.zeros(P, dtype=float)
        C_bra = np.zeros(P, dtype=float)
        M_chl = np.zeros(P, dtype=float)
        M_bra = np.zeros(P, dtype=float)
        for p in range(P):
            if S_chl[p] == 0:
                C_chl[p] = 0.0
            else:
                C_chl[p] = 1.0 / (1.0 + (y_f[p] / S_chl[p]) ** 2)
            M_chl[p] = beta_f[p] * S_chl[p]

            if S_bra[p] == 0:
                C_bra[p] = 0.0
            else:
                C_bra[p] = 1.0 / (1.0 + (y_f[p] / S_bra[p]) ** 2)
            M_bra[p] = beta_f[p] * S_bra[p]

        # Extinction probabilities per target
        E = np.minimum(1.0, e_f / (A_f ** x_f))

        # Determine next presence for each species in each flask
        nex_chl = np.zeros(P, dtype=int)
        nex_bra = np.zeros(P, dtype=int)
        for p in range(P):
            # Chl
            if present_chl_f[p] == 1:
                nex_chl[p] = 0 if random.random() < E[p] else 1
            else:
                nex_chl[p] = 1 if random.random() < C_chl[p] else 0
            # Bra
            if present_bra_f[p] == 1:
                nex_bra[p] = 0 if random.random() < E[p] else 1
            else:
                nex_bra[p] = 1 if random.random() < C_bra[p] else 0

        # Run continuous-time integrator for each flask with its own params
        N_next = np.empty_like(N_curr)
        C_next = np.empty_like(C_curr)
        R_next = np.empty_like(R_curr)
        B_next = np.empty_like(B_curr)
        for p in range(P):
            # call RK4 integrator for this flask
            if NUMBA_AVAILABLE:
                Nf, Cf, Rf, Bf = _sim_rk4_single_jit(
                    N_curr[p], C_curr[p], R_curr[p], B_curr[p],
                    dt, steps, delta_f[p], Ni_f[p], Kc_f[p], Kb_f[p], bc_f[p], bb_f[p], eps_f[p], m_f[p], lamb_f[p]
                )
            else:
                Nf, Cf, Rf, Bf = _sim_rk4_single(
                    N_curr[p], C_curr[p], R_curr[p], B_curr[p],
                    dt, steps, delta_f[p], Ni_f[p], Kc_f[p], Kb_f[p], bc_f[p], bb_f[p], eps_f[p], m_f[p], lamb_f[p]
                )
            # Apply colonist additions and extinction masking (presence)
            # If a species is absent after the discrete step, set its continuous
            # variables appropriately (chlorophyll C and B for bra?)
            # Follow original semantics: C and B updated with immigrant numbers
            # multiplied by presence indicator (nex)
            N_next[p] = Nf
            # Chlorophyll and Brine shrimp are affected by colonists for their
            # respective species if the discrete colonization succeeded.
            C_next[p] = (Cf + M_chl[p]) * nex_chl[p]
            R_next[p] = (Rf + M_bra[p]) * nex_bra[p]  # FIX: colonists are fertile too
            B_next[p] = (Bf + M_bra[p]) * nex_bra[p]

        # Update for next discrete iteration
        N_curr[:] = N_next
        C_curr[:] = C_next
        R_curr[:] = R_next
        B_curr[:] = B_next
        present_chl_f[:] = nex_chl
        present_bra_f[:] = nex_bra

    # reshape histories are already set
    return history_chl, history_bra


if __name__ == "__main__":
    # Run with middle 16 containing both chlorella and brachionus and rest containing only chlorella
    N = 10
    Ni = 50
    A = 10
    eps = 0.25
    m = 0.055
    lamb = 0.4
    Kc = 4.3
    Kb = 15
    bc = 3.3
    bb = 2.25
    e = 10
    x = 1.5
    alpha = 0.8
    y = 2
    beta = 20
    delta = 0.5

    N0 = 150
    C0 = 50
    R0 = 10
    B0 = 20

    # FIX: layout matched to the description (was reversed)
    start_state = [[(1,0) for _ in range(10)] for j in range(10)]
    for i in range(3,7):
        for j in range(3, 7):
            start_state[i][j] = (1, 1)

    hist_chl, hist_bra = sim_run_grid(
        N,
        Ni, A, eps, m, lamb, Kc, Kb, bc, bb, e, x, alpha, y, beta, delta,
        N0, C0, R0, B0,
        initial_state = start_state,
        iter=10000,
        dt=0.001,
        steps=200,
        rng_seed=123,
    )

    np.save('HIST_BRA_Run with middle 16 containing both chlorella and brachionus and rest containing only chlorella.npy', hist_bra)
    np.save('HIST_CHL_Run with middle 16 containing both chlorella and brachionus and rest containing only chlorella.npy', hist_chl)  # FIX: savetxt cannot write 3-D arrays
    

# =============================================================================
# MODEL 2: connectivity / immigrants from actual source populations
# =============================================================================
# S_i = sum_{j != i} p_j exp(-alpha_i d_ij) X_j   (X = C for Chlorella, B for Brachionus,
# taken at the END of the chemostat interval); immigrants M = beta2 * (same sum) for each
# class (C, R, B). Extinction unchanged. Order: chemostat -> draw -> mask + immigrants.

def sim_run_grid_pop(N_grid, Ni, A, eps, m, lamb, Kc, Kb, bc, bb, e, x, alpha, y, delta,
                     N0, C0, R0, B0, initial_state, iter=10, dt=0.01, steps=2000,
                     beta2=1.0, rng_seed=None, record_densities=False):
    """Grid Model 2 (scalar parameters only). Returns history_chl, history_bra
    (and mean end-of-interval densities over occupied flasks if record_densities)."""
    if rng_seed is not None:
        random.seed(rng_seed)
    P = N_grid * N_grid
    D = manhattan_distance_matrix(N_grid).astype(float)
    Kmat = np.exp(-alpha * D)
    np.fill_diagonal(Kmat, 0.0)                      # j != i
    pc = np.array([int(initial_state[i][j][0]) for i in range(N_grid) for j in range(N_grid)])
    pb = np.array([int(initial_state[i][j][1]) for i in range(N_grid) for j in range(N_grid)])
    Nv = np.full(P, float(N0)); Cv = C0 * pc.astype(float)
    Rv = R0 * pb.astype(float); Bv = B0 * pb.astype(float)
    E = min(1.0, e / A ** x)
    hc = np.zeros((iter, N_grid, N_grid), dtype=np.int8); hb = np.zeros_like(hc)
    dens = []
    integ = _sim_rk4_single_jit if NUMBA_AVAILABLE else _sim_rk4_single
    for t in range(iter):
        hc[t] = pc.reshape(N_grid, N_grid); hb[t] = pb.reshape(N_grid, N_grid)
        for p in range(P):
            Nv[p], Cv[p], Rv[p], Bv[p] = integ(Nv[p], Cv[p], Rv[p], Bv[p], dt, steps, delta, Ni,
                                               Kc, Kb, bc, bb, eps, m, lamb)
        if record_densities:
            dens.append((Cv[pc == 1].mean() if pc.any() else 0.0, Bv[pb == 1].mean() if pb.any() else 0.0))
        inC, inR, inB = Kmat @ (pc * Cv), Kmat @ (pb * Rv), Kmat @ (pb * Bv)
        colC = np.where(inC > 0, inC**2 / (inC**2 + y**2), 0.0)
        colB = np.where(inB > 0, inB**2 / (inB**2 + y**2), 0.0)
        u1 = np.array([random.random() for _ in range(P)]); u2 = np.array([random.random() for _ in range(P)])
        nc = np.where(pc == 1, (u1 >= E), (u1 < colC)).astype(int)
        nb = np.where(pb == 1, (u2 >= E), (u2 < colB)).astype(int)
        Cv = (Cv + beta2 * inC) * nc; Rv = (Rv + beta2 * inR) * nb; Bv = (Bv + beta2 * inB) * nb
        pc, pb = nc, nb
    if record_densities:
        return hc, hb, np.array(dens)
    return hc, hb