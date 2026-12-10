import matplotlib.pyplot as plt
import random
from typing import Annotated
import math

# Optional Numba for JIT-accelerated integrator
try:
    from numba import njit
    NUMBA_AVAILABLE = True
except Exception:
    NUMBA_AVAILABLE = False

"""eco_model_2
=================

This module implements a simple two-flask predator-prey / nutrient dynamics
experiment with occasional instantaneous migration events between the two
flasks. The implementation follows a two-phase model:

- a continuous-time predator-prey nutrient interaction (Fussmann-like), and
- a discrete, stochastic colonization/extinction step between intervals

"""

# TWO CELL SYSTEM
# Suppose you run it for 10 days and then instantaneously open the cofers for an exchange

# CELL-1

eps, m, lamb, Kc, Kb, bc, bb = 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25     # Fussmann parameters 
# FIX: separate names per cell (previously CELL-2 overwrote these globals)
e1, A1, x1, alpha1, y1, beta1 = 10, 10, 1.5, 0.8, 2, 20                 # Hanski parameters
d12 = 1                                                                 # Distance parameters

STATE_1_HISTORY = []


# CELL-2

eps, m, lamb, Kc, Kb, bc, bb = 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25     # Fussmann parameters 
e2, A2, x2, alpha2, y2, beta2 = 3, 2, 2.4, 0.1, 2, 10                   # Hanski parameters
d21 = 1                                                                 # Distance parameters

STATE_2_HISTORY = []                                

# SIMULATION

KEY = {'00': 'CHL. IN APPARATUS 1', 
       '01': 'BR. IN APPARATUS 1', 
       '10': 'CHLORELLA IN APPARATUS 2', 
       '11': 'BR. IN APPARATUS 2'}

def _rhs(N, C, R, B, delta, Ni):
    """Compute right-hand side derivatives for the continuous submodel.

    Parameters
    ----------
    N, C, R, B : float
        Current state variables (nutrient, chlorophyll, rotifer, brine shrimp).
    delta : float
        Dilution/flow rate.
    Ni : float
        Inflow nutrient concentration.

    Returns
    -------
    tuple
        Time derivatives (dN, dC, dR, dB).
    """
    Fc = bc * N / (Kc + N)
    Fb = bb * C / (Kb + C)
    dN = delta * (Ni - N) - Fc * C
    dC = Fc * C - Fb * B / eps - delta * C
    dR = Fb * R - (delta + m + lamb) * R
    dB = Fb * R - (delta + m) * B
    return dN, dC, dR, dB

def _sim_rk4_py(N0, C0, R0, B0, dt=0.01, steps=20000, delta=0.50, Ni=50.0):
    """Run a 4th-order Runge-Kutta integration (pure Python) of the submodel.

    Parameters
    ----------
    N0, C0, R0, B0 : float
        Initial state values.
    dt : float
        Time step size.
    steps : int
        Number of integration steps.
    delta : float
        Dilution/flow rate passed to the RHS.
    Ni : float
        Inflow nutrient concentration passed to the RHS.

    Returns
    -------
    tuple of lists
        Time series lists for (N, C, R, B).
    """
    N = N0; C = C0; R = R0; B = B0
    N_iter, C_iter, R_iter, B_iter = [], [], [], []
    for _ in range(steps):
        k1 = _rhs(N, C, R, B, delta, Ni)
        k2 = _rhs(N + 0.5*dt*k1[0], C + 0.5*dt*k1[1], R + 0.5*dt*k1[2], B + 0.5*dt*k1[3], delta, Ni)
        k3 = _rhs(N + 0.5*dt*k2[0], C + 0.5*dt*k2[1], R + 0.5*dt*k2[2], B + 0.5*dt*k2[3], delta, Ni)
        k4 = _rhs(N + dt*k3[0], C + dt*k3[1], R + dt*k3[2], B + dt*k3[3], delta, Ni)
        N += (dt/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
        C += (dt/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
        R += (dt/6.0)*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
        B += (dt/6.0)*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
        N_iter.append(N)
        C_iter.append(C)
        B_iter.append(B)
        R_iter.append(R)
    return N_iter, C_iter, R_iter, B_iter

if NUMBA_AVAILABLE:
    @njit(cache=True)
    def _rhs_jit(N, C, R, B, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb):
        """Numba-jitted RHS function matching `_rhs` but with explicit params.

        This version takes all model parameters explicitly to be compatible
        with Numba's no-global-variable requirement.
        """
        Fc = bc * N / (Kc + N)
        Fb = bb * C / (Kb + C)
        dN = delta * (Ni - N) - Fc * C
        dC = Fc * C - Fb * B / eps - delta * C
        dR = Fb * R - (delta + m + lamb) * R
        dB = Fb * R - (delta + m) * B
        return dN, dC, dR, dB

    @njit
    def _sim_rk4_jit(N0, C0, R0, B0, dt, steps, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb):
        """Numba-jitted 4th-order Runge-Kutta integrator.

        Parameters mirror `_sim_rk4_py`, but all model parameters must be
        supplied explicitly so the function can be JIT-compiled.
        """
        N = N0; C = C0; R = R0; B = B0
        N_out = []
        C_out = []
        R_out = []
        B_out = []
        for i in range(steps):
            k1 = _rhs_jit(N, C, R, B, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
            k2 = _rhs_jit(N + 0.5*dt*k1[0], C + 0.5*dt*k1[1], R + 0.5*dt*k1[2], B + 0.5*dt*k1[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
            k3 = _rhs_jit(N + 0.5*dt*k2[0], C + 0.5*dt*k2[1], R + 0.5*dt*k2[2], B + 0.5*dt*k2[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
            k4 = _rhs_jit(N + dt*k3[0], C + dt*k3[1], R + dt*k3[2], B + dt*k3[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
            N += (dt/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            C += (dt/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            R += (dt/6.0)*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
            B += (dt/6.0)*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
            N_out.append(N)
            C_out.append(C)
            R_out.append(R)
            B_out.append(B)
        return N_out, C_out, R_out, B_out

def sim(N0, C0, R0, B0, dt = 0.01, iter = 100000, delta = 0.50, Ni = 50, use_numba: bool = True):
    """Fast integrator for the continuous-time submodel.

    Uses a 4th-order Runge-Kutta integrator. If Numba is available and
    `use_numba` is True, a JIT-compiled version will be used for performance.
    """
    if use_numba and NUMBA_AVAILABLE:
        return _sim_rk4_jit(N0, C0, R0, B0, dt, iter, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
    else:
        return _sim_rk4_py(N0, C0, R0, B0, dt, iter, delta, Ni)

if NUMBA_AVAILABLE:
    @njit(cache=True)
    def _sim_rk4_final_jit(N0, C0, R0, B0, dt, steps, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb):
        """Same RK4 integration as `_sim_rk4_jit`, but returns only the final
        state (no per-step lists). Numerically identical end point, much faster."""
        N = N0; C = C0; R = R0; B = B0
        for i in range(steps):
            k1 = _rhs_jit(N, C, R, B, delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
            k2 = _rhs_jit(N + 0.5*dt*k1[0], C + 0.5*dt*k1[1], R + 0.5*dt*k1[2], B + 0.5*dt*k1[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
            k3 = _rhs_jit(N + 0.5*dt*k2[0], C + 0.5*dt*k2[1], R + 0.5*dt*k2[2], B + 0.5*dt*k2[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
            k4 = _rhs_jit(N + dt*k3[0], C + dt*k3[1], R + dt*k3[2], B + dt*k3[3], delta, Ni, Kc, Kb, bc, bb, eps, m, lamb)
            N += (dt/6.0)*(k1[0] + 2*k2[0] + 2*k3[0] + k4[0])
            C += (dt/6.0)*(k1[1] + 2*k2[1] + 2*k3[1] + k4[1])
            R += (dt/6.0)*(k1[2] + 2*k2[2] + 2*k3[2] + k4[2])
            B += (dt/6.0)*(k1[3] + 2*k2[3] + 2*k3[3] + k4[3])
        return N, C, R, B


def sim_final(N0, C0, R0, B0, dt=0.01, iter=100000, delta=0.50, Ni=50):
    """End state of `sim(...)` without storing the trajectory."""
    if NUMBA_AVAILABLE:
        return _sim_rk4_final_jit(float(N0), float(C0), float(R0), float(B0), dt, iter, float(delta), float(Ni), Kc, Kb, bc, bb, eps, m, lamb)
    out = _sim_rk4_py(N0, C0, R0, B0, dt, iter, delta, Ni)
    return out[0][-1], out[1][-1], out[2][-1], out[3][-1]


def _hanski_step(present, other_present, e_i, A_i, x_i, alpha_i, y_i, beta_i, A_j, d_ij):
    """One discrete extinction/colonization draw for one species in one flask.

    present        : 0/1 occupancy of this species in this (target) flask
    other_present  : 0/1 occupancy of the same species in the other (source) flask
    Returns (next_occupancy, number_of_immigrants).
    """
    E = min(1.0, e_i / (A_i ** x_i))                       # Extinction probability
    # FIX: connectivity uses exp() (was e**, with e the extinction constant)
    # FIX: connectivity uses the SOURCE flask's area A_j (was the target's own area)
    S = other_present * math.exp(-alpha_i * d_ij) * A_j
    Cp = 0.0 if S == 0 else 1.0 / (1.0 + (y_i / S) ** 2)  # Colonization probability
    M = beta_i * S                                         # Number of immigrants
    if present == 1:
        nxt = 0 if random.random() < E else 1
    else:
        nxt = 1 if random.random() < Cp else 0
    return nxt, M


def sim_run(
        Ni,
        N1_0, C1_0, R1_0, B1_0, N2_0, C2_0, R2_0, B2_0,
        initial_state: Annotated[dict, "should be in the format [(state00, state01), (state10, state11)]"],
        iter: int = 10,
        delta: float = 0.50,
        record_densities: bool = False,
        ):
    """Run the two-flask simulation including stochastic colonization/extinction.

    Same model as before; bugs fixed (see comments marked FIX). `delta` is now
    passed through to the continuous submodel (it was fixed at 0.5).
    If `record_densities` is True, also returns the end-of-interval (N, C, R, B)
    for each flask.
    """
    STATE_1_HISTORY.clear()
    STATE_2_HISTORY.clear()
    dens1, dens2 = [], []

    present_state = [tuple(initial_state[0]), tuple(initial_state[1])]

    C1_0, R1_0, B1_0, C2_0, R2_0, B2_0 = (
        C1_0 * initial_state[0][0],
        R1_0 * initial_state[0][1],
        B1_0 * initial_state[0][1],
        C2_0 * initial_state[1][0],
        R2_0 * initial_state[1][1],
        B2_0 * initial_state[1][1],
    )

    for i in range(iter):

        STATE_1_HISTORY.append(present_state[0])
        STATE_2_HISTORY.append(present_state[1])

        # CELL-1 (targets flask 1, sources flask 2)
        nex00, M00 = _hanski_step(present_state[0][0], present_state[1][0], e1, A1, x1, alpha1, y1, beta1, A2, d12)
        nex01, M01 = _hanski_step(present_state[0][1], present_state[1][1], e1, A1, x1, alpha1, y1, beta1, A2, d12)
        # CELL-2 (targets flask 2, sources flask 1)
        nex10, M10 = _hanski_step(present_state[1][0], present_state[0][0], e2, A2, x2, alpha2, y2, beta2, A1, d21)
        nex11, M11 = _hanski_step(present_state[1][1], present_state[0][1], e2, A2, x2, alpha2, y2, beta2, A1, d21)

        # Run the continuous-time submodel for each flask
        # FIX: Brachionus immigrants are added to R (fertile) as well as B (total);
        # previously R stayed 0 after a recolonization, so recolonists could never reproduce.
        N1f, C1f, R1f, B1f = sim_final(N1_0, C1_0, R1_0, B1_0, Ni=Ni, delta=delta)
        N1_0, C1_0, R1_0, B1_0 = N1f, (C1f+M00)*nex00, (R1f+M01)*nex01, (B1f+M01)*nex01

        N2f, C2f, R2f, B2f = sim_final(N2_0, C2_0, R2_0, B2_0, Ni=Ni, delta=delta)
        N2_0, C2_0, R2_0, B2_0 = N2f, (C2f+M10)*nex10, (R2f+M11)*nex11, (B2f+M11)*nex11

        if record_densities:
            dens1.append((N1f, C1f, R1f, B1f))
            dens2.append((N2f, C2f, R2f, B2f))

        present_state[0] = (nex00, nex01)
        present_state[1] = (nex10, nex11)

    if record_densities:
        return [list(STATE_1_HISTORY), list(STATE_2_HISTORY)], (dens1, dens2)
    return [list(STATE_1_HISTORY), list(STATE_2_HISTORY)]

def _state_label(tup):
    """Return a compact human-readable label for a state tuple (chl, br)."""
    return f"{'Chl' if tup[0] else '--'}/{'Br' if tup[1] else '--'}"

def _tabulate_histories(histories, limit=None):
    """Print histories (STATE_1_HISTORY, STATE_2_HISTORY) as a table.

    Parameters
    ----------
    histories : list
        A two-element list [hist1, hist2] where each history is a sequence
        of (int,int) presence/absence tuples.
    limit : int or None
        If provided, limit output to the first `limit` rows.
    """
    hist1, hist2 = histories
    n = min(len(hist1), len(hist2))
    if limit is not None:
        n = min(n, limit)

    # Column widths
    w_step = 6
    w_s = 12

    header = f"{'Step':<{w_step}} {'Flask1':<{w_s}} {'Flask2':<{w_s}}"
    sep = '-' * len(header)
    print(header)
    print(sep)
    for i in range(n):
        s1 = _state_label(hist1[i])
        s2 = _state_label(hist2[i])
        print(f"{i:<{w_step}} {s1:<{w_s}} {s2:<{w_s}}")



# =============================================================================
# MODEL 2: connectivity and immigrants from the actual source populations
# =============================================================================
#
# Model 1 (Hanski):   S_i = sum_j p_j exp(-alpha_i d_ij) A_j ,   M_i = beta_i S_i
# Model 2 (here):     S_i = sum_j p_j exp(-alpha_i d_ij) X_j ,   M_i = beta2 * S_i
# where X_j is the population of that species in source flask j at the END of the
# chemostat interval (C for Chlorella, B for Brachionus). Area A_j no longer enters
# connectivity; extinction is unchanged (E_i = e_i / A_i^x_i).
#
# Order of operations per step (changed so that the sources' current populations
# are known when migration happens):
#   1. integrate the chemostat in every flask for one interval
#   2. compute S_i from end-of-interval populations, draw extinction/colonization
#   3. zero absent species, add immigrants: each class moves in proportion,
#      i.e. Chlorella  += kernel * C_j, fertile R += kernel * R_j, total B += kernel * B_j
#
# beta2 is now a dimensionless fraction (default 1): a fraction exp(-alpha d) of the
# source population arrives. Sources are NOT depleted (as in Model 1).

BETA2 = 1.0


def _draw(present, S, E, y):
    Cp = 0.0 if S <= 0 else S * S / (S * S + y * y)
    if present == 1:
        return 0 if random.random() < E else 1
    return 1 if random.random() < Cp else 0


def sim_run_pop(
        Ni,
        N1_0, C1_0, R1_0, B1_0, N2_0, C2_0, R2_0, B2_0,
        initial_state,
        iter: int = 10,
        delta: float = 0.50,
        beta2: float = BETA2,
        record_densities: bool = False,
        ):
    """Two-flask Model 2. Same call signature/return as `sim_run`."""
    h1, h2, dens1, dens2 = [], [], [], []
    st = [tuple(initial_state[0]), tuple(initial_state[1])]
    s1 = [N1_0, C1_0 * st[0][0], R1_0 * st[0][1], B1_0 * st[0][1]]
    s2 = [N2_0, C2_0 * st[1][0], R2_0 * st[1][1], B2_0 * st[1][1]]
    E_1 = min(1.0, e1 / (A1 ** x1))
    E_2 = min(1.0, e2 / (A2 ** x2))
    k12 = math.exp(-alpha1 * d12)   # kernel for flow 2 -> 1 (target 1)
    k21 = math.exp(-alpha2 * d21)   # kernel for flow 1 -> 2 (target 2)

    for t in range(iter):
        h1.append(st[0]); h2.append(st[1])
        # 1. chemostat interval
        f1 = list(sim_final(*s1, Ni=Ni, delta=delta))
        f2 = list(sim_final(*s2, Ni=Ni, delta=delta))
        if record_densities:
            dens1.append(tuple(f1)); dens2.append(tuple(f2))
        # 2. connectivity from source populations (C index 1, R 2, B 3)
        S1c, S1b = k12 * st[1][0] * f2[1], k12 * st[1][1] * f2[3]
        S2c, S2b = k21 * st[0][0] * f1[1], k21 * st[0][1] * f1[3]
        n00 = _draw(st[0][0], S1c, E_1, y1); n01 = _draw(st[0][1], S1b, E_1, y1)
        n10 = _draw(st[1][0], S2c, E_2, y2); n11 = _draw(st[1][1], S2b, E_2, y2)
        # 3. mask + immigrants (proportional to each source class)
        s1 = [f1[0],
              (f1[1] + beta2 * k12 * st[1][0] * f2[1]) * n00,
              (f1[2] + beta2 * k12 * st[1][1] * f2[2]) * n01,
              (f1[3] + beta2 * k12 * st[1][1] * f2[3]) * n01]
        s2 = [f2[0],
              (f2[1] + beta2 * k21 * st[0][0] * f1[1]) * n10,
              (f2[2] + beta2 * k21 * st[0][1] * f1[2]) * n11,
              (f2[3] + beta2 * k21 * st[0][1] * f1[3]) * n11]
        st = [(n00, n01), (n10, n11)]
    if record_densities:
        return [h1, h2], (dens1, dens2)
    return [h1, h2]