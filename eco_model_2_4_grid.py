"""Model 2.4 (network version): Model 2.3 with STOCHASTIC dispersal.

How much leaves a flask at each transfer is deterministic (a fixed fraction mu of each
species); WHERE it goes is random, by Hanski's rules:

  * destination: each flask's emigrants of a species form one migrant group (or
    n_packets groups), which lands in ONE other flask i drawn with probability
        p(j -> i) = exp(-alpha d_ji) / sum_{l != j} exp(-alpha d_jl),   alpha = 0.8,
    d = shortest-path distance on the network (Manhattan on the open grid, wrapped on
    the torus). Algae and rotifers draw their destinations independently; the
    nutrient does not move unless mu_N > 0.
  * colonization: arrivals into a flask WITHOUT the species establish with Hanski's
    probability S^2 / (S^2 + y^2), y = 2, S = total amount that landed there, and are
    lost otherwise; arrivals into a flask that already has the species always join it.

Everything else is Model 2.3: extinction as a rate (hazard h_ref, a free parameter),
mass-conserving transfers, topology as an input, T variable from T << tau to T >> tau.

The implementation lives in eco_model_2_3_grid.py (point 3 of its docstring), which this
file imports, as eco_model_2_2 imports eco_model_2_1. Model 2.3 is the same code with
dispersal="flow" (deterministic); Model 2.4 is dispersal="hanski". With n_packets large
and colonize="always", Model 2.4 tends to deterministic kernel dispersal.
"""

from eco_model_2_3_grid import (  # noqa: F401  (re-exported for the sweep scripts)
    EPS, M, LAMB, KC, KB, BC, BB, E_REF, X_EXP, T_CAL, H_REF, X_REF_C, X_REF_B,
    SUMMARY_KEYS, equilibria, jacobian_eigs, build_network, graph_distances,
    laplacian_spectrum, block_layout, _flow, sim_run_23)


def sim_run_24(A, Ni, delta, T, total_time, init_state, dispersal="hanski", n_packets=1,
               together=False, alpha=0.8, colonize="hanski", y=2.0, **kw):
    """One run of Model 2.4 on network A. Same arguments and return value as
    eco_model_2_3_grid.sim_run_23 (see its docstring), with Hanski dispersal by default."""
    return sim_run_23(A, Ni, delta, T, total_time, init_state, dispersal=dispersal,
                      n_packets=n_packets, together=together, alpha=alpha,
                      colonize=colonize, y=y, **kw)
