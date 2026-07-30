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
e, A1, x, alpha, y, beta = 10, 10, 1.5, 0.8, 2, 20                      # Hanski parameters
d12 = 1                                                                 # Distance parameters

STATE_1_HISTORY = []


# CELL-2

eps, m, lamb, Kc, Kb, bc, bb = 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25     # Fussmann parameters 
e, A2, x, alpha, y, beta = 3, 2, 2.4, 0.1, 2, 10                        # Hanski parameters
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
    @njit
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

def sim_run(
        Ni,
        N1_0, C1_0, R1_0, B1_0, N2_0, C2_0, R2_0, B2_0,
        initial_state: Annotated[dict, "should be in the format [(state00, state01), (state10, state11)]"],
        iter: int = 10, 
        ):
    """Run the two-flask simulation including stochastic colonization/extinction.

    Parameters
    ----------
    N1_0, C1_0, R1_0, B1_0 : float
        Initial conditions for flask 1.
    N2_0, C2_0, R2_0, B2_0 : float
        Initial conditions for flask 2.
    initial_state : sequence
        A sequence of two tuples describing presence/absence of the two
        species in each flask: `[(s00, s01), (s10, s11)]`. Each entry must be
        `0` (absent) or `1` (present).
    iter : int
        Number of discrete migration/observation steps to run.

    Returns
    -------
    list
        A list containing the histories `[STATE_1_HISTORY, STATE_2_HISTORY]`.
    """
    STATE_1_HISTORY.clear()
    STATE_2_HISTORY.clear()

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

        # Extinctions, if presently occupied

        # CELL-1
        E00 = min(1.0, e/(A1**x))                                                # Extinction probability        
        S00 = present_state[1][0]*(e**(-alpha*d12))*A1                           # Distance metric
        if S00 == 0:
            C00 = 0
        else:
            C00 = 1/(1 + (y/S00)**2)                                             # Colonization probability
        M00 = beta*S00                                                           # Number of immigrants
        

        E01 = min(1.0, e/(A1**x))                                                # Extinction probability
        S01 = present_state[1][1]*(e**(-alpha*d12))*A1                           # Distance metric
        if S01 == 0:
            C01 = 0
        else:
            C01 = 1/(1 + (y/S01)**2)                                             # Colonization probability
        M01 = beta*S01                                                           # Number of immigrants

        if present_state[0][0] == 1:
            if random.random() < E00:
                nex00 = 0
            else:
                nex00 = 1
        elif present_state[0][0] == 0:
            if random.random() < C00:
                nex00 = 1
            else: 
                nex00 = 0
        if present_state[0][1] == 1:
            if random.random() < E01:
                nex01 = 0
            else:
                nex01 = 1
        elif present_state[0][1] == 0:
            if random.random() < C01:
                nex01 = 1
            else: 
                nex01 = 0


        # CELL-2
        E10 = min(1.0, e/(A2**x))                                                # Extinction probability
        S10 = present_state[0][0]*(e**(-alpha*d21))*A2                           # Distance metric
        if S10 == 0:
            C10 = 0
        else:
            C10 = 1/(1 + (y/S10)**2)                                             # Colonization probability
        M10 = beta*S10   
        
        E11 = min(1.0, e/(A2**x))                                                # Extinction probability
        S11 = present_state[0][1]*(e**(-alpha*d21))*A2                           # Distance metric
        if S11 == 0:
            C11 = 0
        else:
            C11 = 1/(1 + (y/S11)**2)                                             # Colonization probability
        M11 = beta*S11  

        if present_state[1][0] == 1:
            if random.random() < E10:
                nex10 = 0
            else:
                nex10 = 1
        elif present_state[1][0] == 0:
            if random.random() < C10:
                nex10 = 1
            else: 
                nex10 = 0
        if present_state[1][1] == 1:
            if random.random() < E11:
                nex11 = 0
            else:
                nex11 = 1
        elif present_state[1][1] == 0:
            if random.random() < C11:
                nex11 = 1
            else: 
                nex11 = 0

        # Run the continuous-time submodel for each flask

        N1_iter, C1_iter, R1_iter, B1_iter = sim(N1_0, C1_0, R1_0, B1_0, Ni=Ni)
        N1_0, C1_0, R1_0, B1_0 = N1_iter[-1], (C1_iter[-1]+M00)*nex00, R1_iter[-1]*nex01, (B1_iter[-1]+M01)*nex01    # either one goes extinct in flask 1


        N2_iter, C2_iter, R2_iter, B2_iter = sim(N2_0, C2_0, R2_0, B2_0, Ni = Ni)
        N2_0, C2_0, R2_0, B2_0 = N2_iter[-1], (C2_iter[-1]+M10)*nex10, R2_iter[-1]*nex11, (B2_iter[-1]+M11)*nex11     # either one goes extinct in flask 2

        present_state[0] = (nex00, nex01)
        present_state[1] = (nex10, nex11)

    return [STATE_1_HISTORY, STATE_2_HISTORY]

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

if NUMBA_AVAILABLE:
    print('NUMBA AVAILABLE')