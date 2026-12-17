"""Model 2.2: Model 2.1 with extinction depending on the population, not on the area.

Model 2.1:  E_i = e_i / A_i^{x_i}                       (area only)
Model 2.2:  E_{i,s} = min(1, E_ref,i * (X_ref,s / X_{i,s})^{x_i})
              = min(1, e_{i,s} / X_{i,s}^{x_i}),  e_{i,s} = E_ref,i * X_ref,s^{x_i}

X_{i,s} : population of species s (C for Chlorella, B for Brachionus) in flask i at
          the end of the chemostat interval (the same values used for connectivity).
          X = 0 gives E = 1, so a flag cannot outlive its population.
Calibration: E_ref,i and x_i are Model 2's per-flask values (flask 1: 0.316, 1.5;
          flask 2: 0.568, 2.4), and X_ref,s is the coexistence equilibrium at
          delta = 0.5, Ni = 50 (C* = 11.0618, B* = 4.2613). So at that reference
          state every extinction probability equals Model 2.1's, and any difference
          comes from populations departing from it. Area no longer enters anything.

Everything else (connectivity and immigrants from source populations, order of
operations, T = 1000) is unchanged from Model 2.1 (eco_model_2_1.py), which this
file imports.
"""

import math
import random

from eco_model_2_1 import (sim_final, e1, A1, x1, alpha1, y1, e2, A2, x2, alpha2, y2,
                           d12, d21)

E_REF = (min(1.0, e1 / A1 ** x1), min(1.0, e2 / A2 ** x2))   # (0.316, 0.568)
X_EXP = (x1, x2)                                             # (1.5, 2.4)
X_REF = {"C": 11.061776, "B": 4.261311}                      # coexistence eq., delta=0.5, Ni=50


def ext_prob(X, flask, species, E_ref=E_REF, X_ref=X_REF, x_exp=X_EXP):
    """Population-dependent extinction probability (flask 0 or 1, species 'C' or 'B')."""
    # E reaches 1 once X <= X_ref * E_ref^(1/x); checking this first also avoids
    # overflow for vanishing populations (e.g. starved rotifers, X ~ 1e-300).
    if X <= X_ref[species] * E_ref[flask] ** (1.0 / x_exp[flask]):
        return 1.0
    return E_ref[flask] * (X_ref[species] / X) ** x_exp[flask]


def _draw(present, S, E, y):
    Cp = 0.0 if S <= 0 else S * S / (S * S + y * y)
    if present == 1:
        return 0 if random.random() < E else 1
    return 1 if random.random() < Cp else 0


def sim_run_22(
        Ni,
        N1_0, C1_0, R1_0, B1_0, N2_0, C2_0, R2_0, B2_0,
        initial_state,
        iter: int = 10,
        delta: float = 0.50,
        beta2: float = 1.0,
        record_densities: bool = False,
        T: float = 1000.0,
        dt: float = 0.01,
        ):
    """Two-flask Model 2.2. Same call signature/return as sim_run_pop (Model 2.1).

    T  : length of the chemostat (Fussmann) phase between migration events
         (default 1000, as before). Integrated with RK4 in round(T/dt) steps.
    dt : RK4 step (automatically reduced to T/10 if T < 10*dt).
    """
    dt = min(dt, T / 10.0)
    n_steps = max(1, int(round(T / dt)))
    h1, h2, dens1, dens2 = [], [], [], []
    st = [tuple(initial_state[0]), tuple(initial_state[1])]
    s1 = [N1_0, C1_0 * st[0][0], R1_0 * st[0][1], B1_0 * st[0][1]]
    s2 = [N2_0, C2_0 * st[1][0], R2_0 * st[1][1], B2_0 * st[1][1]]
    k12 = math.exp(-alpha1 * d12)   # into flask 1 from flask 2
    k21 = math.exp(-alpha2 * d21)   # into flask 2 from flask 1

    for t in range(iter):
        h1.append(st[0]); h2.append(st[1])
        # 1. chemostat interval
        f1 = list(sim_final(*s1, dt=dt, iter=n_steps, Ni=Ni, delta=delta))
        f2 = list(sim_final(*s2, dt=dt, iter=n_steps, Ni=Ni, delta=delta))
        if record_densities:
            dens1.append(tuple(f1)); dens2.append(tuple(f2))
        # 2. connectivity (as Model 2.1) and population-dependent extinction (new)
        S1c, S1b = k12 * st[1][0] * f2[1], k12 * st[1][1] * f2[3]
        S2c, S2b = k21 * st[0][0] * f1[1], k21 * st[0][1] * f1[3]
        n00 = _draw(st[0][0], S1c, ext_prob(f1[1], 0, "C"), y1)
        n01 = _draw(st[0][1], S1b, ext_prob(f1[3], 0, "B"), y1)
        n10 = _draw(st[1][0], S2c, ext_prob(f2[1], 1, "C"), y2)
        n11 = _draw(st[1][1], S2b, ext_prob(f2[3], 1, "B"), y2)
        # 3. mask + immigrants (as Model 2.1)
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
