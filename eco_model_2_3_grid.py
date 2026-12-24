"""Model 2.3 (network version): Model 2.2 with time made consistent, so that the
interval T between dispersal events can be varied from T << tau to T >> tau.

Model 2.3 = extinction as a rate (point 1) + deterministic, mass-conserving dispersal
(dispersal="flow", the default here). The random, Hanski-style dispersal described in
point 3 is Model 2.4 (eco_model_2_4_grid.py, which uses this file's code with
dispersal="hanski"); it is kept here so both models share one implementation.

What changes from Model 2.2
---------------------------
1. Extinction is a RATE (hazard), not one draw per event.
       h_s(X) = h_ref * (X_ref,s / X)^x          per day, for species s in a flask
   integrated along the trajectory inside each interval. Each species in each flask
   carries an exponential clock: it goes extinct the moment its cumulative hazard
   int h_s(X(t)) dt exceeds -ln(U), U ~ Uniform(0,1) (exact for a time-varying rate).
   h_ref is a FREE parameter (per day): a flask held at the reference state has mean
   time to extinction 1/h_ref. Its physical size is not known (see the report), so
   results should be shown across a range of h_ref. The default, H_REF =
   -ln(1 - E_ref) / T_cal with E_ref = e / A^x = 0.316 and T_cal = 1000 (about
   3.8e-4 per day, mean time 7 years), only reproduces Model 2.2's calibration.
   Changing T no longer changes how often flasks go extinct per day.
   (ext_mode="event" restores Model 2.2's one-draw-per-event rule, E = min(1,
   E_ref (X_ref/X_end)^x), so the artefact can be shown side by side.)

2. Colonization is not drawn. It is immigrants arriving by dispersal and surviving:
   a small immigrant group has a high hazard (X small) and usually dies out unless it
   grows. "Occupied" simply means density > 0.

3. How much disperses is deterministic; WHERE it goes is random (Hanski's rules).
   At each event a fixed fraction leaves every flask: mu_C of the algae, mu_B of the
   rotifers (R moves with B), mu_N of the nutrient (0 by default: organisms migrate,
   the medium does not). Each flask's emigrants of a species are split into n_packets
   equal packets, and each packet lands in ONE flask drawn at random:
     dispersal="hanski" (Model 2.4): any other flask i, with probability
                  proportional to exp(-alpha d_ji), d = shortest-path distance on the
                  network (Manhattan distance on the open grid, wrapped on the torus).
                  This is the distance rule of Hanski's connectivity.
     dispersal="packets": a neighbour only, with probability proportional to A_ji.
     dispersal="flow"   : deterministic symmetric flow along every link (Model 2.3),
                  X <- X - (mu / k_max) L X (the mean-field reference: no randomness).
   Arrivals into a flask that does NOT have the species establish with Hanski's
   colonization probability, computed from the total amount S that landed there:
       P(establish) = S^2 / (S^2 + y^2)          (colonize="hanski", default in random modes)
   and are lost otherwise (dispersal mortality). Arrivals into a flask that already has
   the species always join it (rescue). colonize="always" lets every arrival establish.
   together=False (default): each species draws its own destinations (organisms move on
   their own); together=True: one destination per packet for all species, as when a
   volume of medium is pipetted.
   n_packets = 1 is the most random (all emigrants of a species from a flask land in one
   flask); as n_packets grows, the scatter tends to the deterministic kernel average.
   Note: the colonization rule and the extinction hazard both penalise small arriving
   groups; run colonize="always" as a check of how much the rule itself does.

4. Topology is an input: build_network(kind, n_side) returns an adjacency matrix
   ("torus", "grid", or any networkx generator name with kwargs).

The Fussmann flow inside each interval is unchanged (RK4 with the adaptive step of
eco_model_2_2_grid._rk4_grid_track, so large densities do not make it unstable).
Needs numpy and numba.
"""

import math

import numpy as np
from numba import njit

# Fussmann parameters (per day)
EPS, M, LAMB, KC, KB, BC, BB = 0.25, 0.055, 0.4, 4.3, 15.0, 3.3, 2.25
# Model 2.2 extinction calibration (grid parameters e = 10, A = 10, x = 1.5)
E_REF = min(1.0, 10.0 / 10.0 ** 1.5)          # 0.316 per event of length T_CAL
X_EXP = 1.5
T_CAL = 1000.0
H_REF = -math.log(1.0 - E_REF) / T_CAL        # hazard at the reference state, per day
X_REF_C, X_REF_B = 11.061776, 4.261311        # coexistence equilibrium, Ni = 50, delta = 0.5


# ----------------------------------------------------------------------------- equilibria
def equilibria(Ni, delta):
    """Closed-form single-flask equilibria.
    Returns (algae_only, coexistence): algae_only = (N, C) or None,
    coexistence = (N, C, R, B) or None."""
    if delta <= 0 or delta >= BC:
        return None, None
    Na = delta * KC / (BC - delta)
    if Ni <= Na:
        return None, None
    alg = (Na, Ni - Na)
    g = delta + M + LAMB
    if BB <= g:
        return alg, None
    Cs = KB * g / (BB - g)
    if Cs >= alg[1]:
        return alg, None
    a, b, c = delta, delta * KC - delta * Ni + BC * Cs, -delta * Ni * KC
    N = (-b + math.sqrt(b * b - 4 * a * c)) / (2 * a)
    Fc, Fb = BC * N / (KC + N), BB * Cs / (KB + Cs)
    B = EPS * Cs * (Fc - delta) / Fb
    R = B * (delta + M) / g
    return alg, (N, Cs, R, B)


def jacobian_eigs(Ni, delta):
    """Eigenvalues of the flow at the coexistence equilibrium (None if absent)."""
    _, co = equilibria(Ni, delta)
    if co is None:
        return None
    x = np.array(co, float)

    def f(v):
        N, C, R, B = v
        Fc, Fb = BC * N / (KC + N), BB * C / (KB + C)
        return np.array([delta * (Ni - N) - Fc * C, Fc * C - Fb * B / EPS - delta * C,
                         Fb * R - (delta + M + LAMB) * R, Fb * R - (delta + M) * B])
    J = np.zeros((4, 4)); h = 1e-7
    for i in range(4):
        xp = x.copy(); xp[i] += h
        J[:, i] = (f(xp) - f(x)) / h
    return np.linalg.eigvals(J)


# ----------------------------------------------------------------------------- networks
def build_network(kind="torus", n_side=10, seed=None, **kw):
    """Adjacency matrix (float, symmetric, zero diagonal).
    kind: "torus" (n_side x n_side, periodic), "grid" (open), or the name of a networkx
    generator (e.g. "random_regular_graph", "watts_strogatz_graph",
    "barabasi_albert_graph"), called with kw (and seed where it takes one).
    Returns (A, coords) where coords is a list of (i, j) for grids, else None."""
    if kind in ("torus", "grid"):
        n = n_side * n_side
        A = np.zeros((n, n))
        for i in range(n_side):
            for j in range(n_side):
                p = i * n_side + j
                for di, dj in ((1, 0), (0, 1)):
                    ii, jj = i + di, j + dj
                    if kind == "torus":
                        ii, jj = ii % n_side, jj % n_side
                    elif ii >= n_side or jj >= n_side:
                        continue
                    q = ii * n_side + jj
                    A[p, q] = A[q, p] = 1.0
        return A, [(i, j) for i in range(n_side) for j in range(n_side)]
    import networkx as nx
    gen = getattr(nx, kind)
    try:
        G = gen(seed=seed, **kw)
    except TypeError:
        G = gen(**kw)
    G = G.subgraph(max(nx.connected_components(G), key=len)).copy()
    return nx.to_numpy_array(G), None


def graph_distances(A):
    """All-pairs shortest-path distances (number of links) on network A."""
    P = A.shape[0]
    D = np.where(A > 0, 1.0, np.inf); np.fill_diagonal(D, 0.0)
    for k in range(P):
        D = np.minimum(D, D[:, k:k + 1] + D[k:k + 1, :])
    return D


def laplacian_spectrum(A):
    k = A.sum(1)
    ev = np.sort(np.linalg.eigvalsh(np.diag(k) - A))
    return ev


# ----------------------------------------------------------------------------- flow + hazard
@njit(cache=True)
def _flow(Nv, Cv, Rv, Bv, Hc, Hb, thrC, thrB, T, dt, delta, Ni, x_min, hazard_on, h_ref):
    """Integrate every flask for time T (RK4, adaptive step h = min(dt, 1/L)).
    Hc, Hb: cumulative hazards; thrC, thrB: -ln(U) thresholds. A species whose
    cumulative hazard passes its threshold is removed at that moment (C = 0, or
    R = B = 0). Returns per-flask counts of extinctions and minima over the interval."""
    P = Nv.shape[0]
    extC = np.zeros(P, np.int64); extB = np.zeros(P, np.int64)
    minC = np.empty(P); minB = np.empty(P)
    for p in range(P):
        N = Nv[p]; C = Cv[p]; R = Rv[p]; B = Bv[p]
        mc = C; mb = B
        t = 0.0
        while t < T - 1e-12:
            L = delta + M + LAMB + BC + BB + BC * C / KC + BB * B / (EPS * KB)
            h = dt
            if 1.0 / L < h:
                h = 1.0 / L
            if t + h > T:
                h = T - t
            # hazards at the start of the step (left-point rule)
            if hazard_on:
                if C > 0.0:
                    Hc[p] += h * h_ref * (X_REF_C / C) ** X_EXP if C > 1e-150 else 1e300
                if B > 0.0:
                    Hb[p] += h * h_ref * (X_REF_B / B) ** X_EXP if B > 1e-150 else 1e300
            t += h
            Fc = BC * N / (KC + N); Fb = BB * C / (KB + C)
            k1N = delta * (Ni - N) - Fc * C; k1C = Fc * C - Fb * B / EPS - delta * C
            k1R = Fb * R - (delta + M + LAMB) * R; k1B = Fb * R - (delta + M) * B
            N2 = N + 0.5 * h * k1N; C2 = C + 0.5 * h * k1C; R2 = R + 0.5 * h * k1R; B2 = B + 0.5 * h * k1B
            Fc = BC * N2 / (KC + N2); Fb = BB * C2 / (KB + C2)
            k2N = delta * (Ni - N2) - Fc * C2; k2C = Fc * C2 - Fb * B2 / EPS - delta * C2
            k2R = Fb * R2 - (delta + M + LAMB) * R2; k2B = Fb * R2 - (delta + M) * B2
            N3 = N + 0.5 * h * k2N; C3 = C + 0.5 * h * k2C; R3 = R + 0.5 * h * k2R; B3 = B + 0.5 * h * k2B
            Fc = BC * N3 / (KC + N3); Fb = BB * C3 / (KB + C3)
            k3N = delta * (Ni - N3) - Fc * C3; k3C = Fc * C3 - Fb * B3 / EPS - delta * C3
            k3R = Fb * R3 - (delta + M + LAMB) * R3; k3B = Fb * R3 - (delta + M) * B3
            N4 = N + h * k3N; C4 = C + h * k3C; R4 = R + h * k3R; B4 = B + h * k3B
            Fc = BC * N4 / (KC + N4); Fb = BB * C4 / (KB + C4)
            k4N = delta * (Ni - N4) - Fc * C4; k4C = Fc * C4 - Fb * B4 / EPS - delta * C4
            k4R = Fb * R4 - (delta + M + LAMB) * R4; k4B = Fb * R4 - (delta + M) * B4
            N += h / 6.0 * (k1N + 2 * k2N + 2 * k3N + k4N)
            C += h / 6.0 * (k1C + 2 * k2C + 2 * k3C + k4C)
            R += h / 6.0 * (k1R + 2 * k2R + 2 * k3R + k4R)
            B += h / 6.0 * (k1B + 2 * k2B + 2 * k3B + k4B)
            if C < 0.0: C = 0.0
            if R < 0.0: R = 0.0
            if B < 0.0: B = 0.0
            if x_min > 0.0:
                if 0.0 < C < x_min:
                    Hc[p] = 1e300
                if 0.0 < B < x_min:
                    Hb[p] = 1e300
            if C > 0.0 and Hc[p] >= thrC[p]:
                C = 0.0; extC[p] += 1
            if B > 0.0 and Hb[p] >= thrB[p]:
                B = 0.0; R = 0.0; extB[p] += 1
            if C < mc: mc = C
            if B < mb: mb = B
        Nv[p] = N; Cv[p] = C; Rv[p] = R; Bv[p] = B
        minC[p] = mc; minB[p] = mb
    return extC, extB, minC, minB


# ----------------------------------------------------------------------------- one run
def sim_run_23(A, Ni, delta, T, total_time, init_state, mu=(0.1, 0.1, 0.1),
               dispersal="flow", n_packets=1, together=False, alpha=0.8,
               colonize="hanski", y=2.0,
               ext_mode="hazard", h_ref=H_REF, dt=0.01, x_min=0.0, rng_seed=None,
               record_every=None, runaway=1e4):
    """One run of Model 2.3 on network A.

    init_state : array (P, 2) of 0/1 flags (algae, rotifer) per flask; flasks start at
                 the matching single-flask equilibrium for (Ni, delta).
    mu         : (mu_N, mu_C, mu_B), fraction moved per event (R moves with B).
    dispersal  : "flow" (deterministic; Model 2.3, default), "hanski" (random destination,
                 any flask, weight exp(-alpha d); Model 2.4) or "packets" (random neighbour).
    n_packets  : packets per flask per species per event; 1 = most random.
    together   : one destination per packet for all species (medium transfer).
    alpha      : distance decay of the Hanski kernel (Model 2.2's grid value 0.8).
    colonize   : "hanski" (arrivals into a flask without the species establish with
                 probability S^2/(S^2+y^2), S = amount that landed) or "always".
    y          : Hanski's colonization constant (Model 2.2's value 2).
    ext_mode   : "hazard" (Model 2.3) or "event" (Model 2.2's one draw per event).
    h_ref      : extinction hazard at the reference state, per day (hazard mode only).
    x_min      : densities below this count as extinct at once (0 = off), e.g. 1 / Omega.
    total_time : events = max(1, round(total_time / T)); every T covers the same time.
    Returns a dict of summary measures (see SUMMARY_KEYS) and, if record_every is set,
    a time series of (time, frac with C, frac with B, mean C, mean B, sync R).
    """
    rng = np.random.default_rng(rng_seed)
    P = A.shape[0]
    k = A.sum(1); kmax = k.max()
    Lap = np.diag(k) - A
    # destination weights: Hanski kernel over all other flasks, or neighbours only
    if dispersal == "hanski":
        Wd = np.exp(-alpha * graph_distances(A)); np.fill_diagonal(Wd, 0.0)
    else:
        Wd = A.copy()
    cw = np.cumsum(Wd, 1); cw /= cw[:, -1:]
    def destinations(n):
        # n random destinations per flask, shape (P, n), drawn with weights Wd[j, :]
        u = rng.random((P, n))
        idx = (u[:, :, None] > cw[:, None, :]).sum(2)
        return np.minimum(idx, P - 1)
    col_C = 0; col_B = 0; fail_C = 0; fail_B = 0
    mu_N, mu_C, mu_B = mu
    alg, co = equilibria(Ni, delta)
    if alg is None:
        raise ValueError("no algae equilibrium at this (Ni, delta)")
    fc = init_state[:, 0].astype(bool); fb = init_state[:, 1].astype(bool) & fc
    Nv = np.full(P, alg[0]); Cv = np.where(fc, alg[1], 0.0); Rv = np.zeros(P); Bv = np.zeros(P)
    if co is not None:
        Nv[fb] = co[0]; Cv[fb] = co[1]; Rv[fb] = co[2]; Bv[fb] = co[3]
    else:   # rotifers cannot persist here: start them at a small density on the algae state
        Rv[fb] = 1.0; Bv[fb] = 1.0
    Nv[~fc] = Ni
    n_ev = max(1, int(round(total_time / T)))
    Hc = np.zeros(P); Hb = np.zeros(P)
    thrC = -np.log(rng.random(P)); thrB = -np.log(rng.random(P))
    hazard_on = ext_mode == "hazard"
    ext_C = 0; ext_B = 0
    t_reg_C = total_time; t_reg_B = total_time
    ever_B = Bv > 0
    min_B_occ = np.inf
    series = []
    occ_acc = []   # (frac C, frac B, mean C occ, mean B occ, sync R) over the 2nd half
    ref = co if co is not None else None
    runaway_flag = False
    for ev in range(n_ev):
        t_now = ev * T
        hadC = Cv > 0; hadB = Bv > 0
        eC, eB, mnC, mnB = _flow(Nv, Cv, Rv, Bv, Hc, Hb, thrC, thrB, T, dt, delta, Ni,
                                 x_min, hazard_on, float(h_ref))
        if not hazard_on:   # Model 2.2 rule: one draw per event on end-of-interval density
            for X, Xr, kill in ((Cv, X_REF_C, "C"), (Bv, X_REF_B, "B")):
                pos = X > 0
                E = np.ones(P)
                E[pos] = np.minimum(1.0, E_REF * (Xr / X[pos]) ** X_EXP)
                die = pos & (rng.random(P) < E)
                if kill == "C":
                    Cv[die] = 0.0; eC = eC + die
                else:
                    Bv[die] = 0.0; Rv[die] = 0.0; eB = eB + die
        # renew clocks of species that died (a later recolonization starts a fresh clock)
        dC = (Cv == 0) & hadC; dB = (Bv == 0) & hadB
        thrC[dC] = -np.log(rng.random(dC.sum())); Hc[dC] = 0.0
        thrB[dB] = -np.log(rng.random(dB.sum())); Hb[dB] = 0.0
        ext_C += int(eC.sum()); ext_B += int(eB.sum())
        survB = hadB & (Bv > 0)          # rotifers present through the whole interval
        if survB.any():
            min_B_occ = min(min_B_occ, float(mnB[survB].min()))
        # dispersal (mass-conserving)
        if dispersal == "flow":   # deterministic symmetric flow along every link
            Nv -= (mu_N / kmax) * (Lap @ Nv)
            Cv -= (mu_C / kmax) * (Lap @ Cv)
            Rv -= (mu_B / kmax) * (Lap @ Rv)
            Bv -= (mu_B / kmax) * (Lap @ Bv)
        else:                     # fixed amount leaves; random flask(s) receive it
            m = n_packets
            outs = [mu_N * Nv, mu_C * Cv, mu_B * Rv, mu_B * Bv]
            Nv -= outs[0]; Cv -= outs[1]; Rv -= outs[2]; Bv -= outs[3]
            if together:
                dN = dC = dB = destinations(m)
            else:
                dN, dC, dB = destinations(m), destinations(m), destinations(m)
            arr = [np.zeros(P) for _ in range(4)]
            for a_, out_, d in zip(arr, outs, (dN, dC, dB, dB)):
                np.add.at(a_, d.ravel(), np.repeat(out_ / m, m))
            Nv += arr[0]
            if colonize == "hanski":
                # arrivals into a flask without the species establish with P = S^2/(S^2+y^2)
                for X, A_ in ((Cv, arr[1]), (Bv, arr[3])):
                    new = (X <= 0) & (A_ > 0)
                    ok = rng.random(P) < A_ * A_ / (A_ * A_ + y * y)
                    lost = new & ~ok
                    if X is Cv:
                        col_C += int((new & ok).sum()); fail_C += int(lost.sum())
                        arr[1][lost] = 0.0
                    else:
                        col_B += int((new & ok).sum()); fail_B += int(lost.sum())
                        arr[2][lost] = 0.0; arr[3][lost] = 0.0
            else:
                col_C += int(((Cv <= 0) & (arr[1] > 0)).sum()); col_B += int(((Bv <= 0) & (arr[3] > 0)).sum())
            Cv += arr[1]; Rv += arr[2]; Bv += arr[3]
        np.maximum(Cv, 0.0, out=Cv); np.maximum(Rv, 0.0, out=Rv); np.maximum(Bv, 0.0, out=Bv)
        # (a species arriving in an empty flask uses the fresh clock drawn when it last died)
        ever_B |= Bv > 0
        t_end = t_now + T
        if t_reg_C == total_time and not (Cv > 0).any():
            t_reg_C = t_end
        if t_reg_B == total_time and not (Bv > 0).any():
            t_reg_B = t_end
        if max(Cv.max(), Bv.max()) > runaway:
            runaway_flag = True
        # synchrony: phase of (C - C*, B - B*) in flasks with both species
        both = (Cv > 0) & (Bv > 0)
        if ref is not None and both.sum() >= 2:
            ph = np.arctan2(Bv[both] - ref[3], Cv[both] - ref[1])
            Rsync = float(np.abs(np.exp(1j * ph).mean()))
        else:
            Rsync = np.nan
        row = ((Cv > 0).mean(), (Bv > 0).mean(),
               Cv[Cv > 0].mean() if (Cv > 0).any() else 0.0,
               Bv[Bv > 0].mean() if (Bv > 0).any() else 0.0, Rsync)
        if t_end >= total_time / 2:
            occ_acc.append(row)
        if record_every and (ev % record_every == 0):
            series.append((t_end,) + row)
        if t_reg_C < total_time:   # nothing left to do
            break
    acc = np.array(occ_acc, float) if occ_acc else np.full((1, 5), np.nan)
    out = dict(Ni=Ni, delta=delta, T=T, total_time=total_time, events=n_ev, ext_mode=ext_mode,
               h_ref=float(h_ref) if hazard_on else float("nan"), x_min=x_min,
               dispersal=dispersal, n_packets=n_packets if dispersal != "flow" else 0,
               together=int(together), alpha=alpha if dispersal == "hanski" else float("nan"),
               colonize=colonize if dispersal != "flow" else "flow", y=y,
               col_C_per_flask_per_100d=100.0 * col_C / (P * total_time),
               col_B_per_flask_per_100d=100.0 * col_B / (P * total_time),
               failed_col_B_per_flask_per_100d=100.0 * fail_B / (P * total_time),
               mu_N=mu_N, mu_C=mu_C, mu_B=mu_B, P=P,
               ext_C_per_flask_per_100d=100.0 * ext_C / (P * total_time),
               ext_B_per_flask_per_100d=100.0 * ext_B / (P * total_time),
               t_regional_C=t_reg_C, t_regional_B=t_reg_B,
               surv_C=int(t_reg_C >= total_time), surv_B=int(t_reg_B >= total_time),
               frac_ever_B=float(ever_B.mean()),
               occ_C=float(np.nanmean(acc[:, 0])), occ_B=float(np.nanmean(acc[:, 1])),
               meanC_occ=float(np.nanmean(acc[:, 2])), meanB_occ=float(np.nanmean(acc[:, 3])),
               sync_R=float(np.nanmean(acc[:, 4])) if np.isfinite(acc[:, 4]).any() else np.nan,
               final_meanC=float(Cv.mean()), final_meanB=float(Bv.mean()),
               min_B_while_present=float(min_B_occ) if np.isfinite(min_B_occ) else np.nan,
               runaway=int(runaway_flag))
    if record_every:
        return out, np.array(series)
    return out


SUMMARY_KEYS = ["ext_C_per_flask_per_100d", "ext_B_per_flask_per_100d",
                "col_C_per_flask_per_100d", "col_B_per_flask_per_100d",
                "failed_col_B_per_flask_per_100d", "t_regional_C",
                "t_regional_B", "surv_C", "surv_B", "frac_ever_B", "occ_C", "occ_B",
                "meanC_occ", "meanB_occ", "sync_R", "final_meanC", "final_meanB",
                "min_B_while_present", "runaway"]


def block_layout(n_side=10, block=4):
    """Middle block x block flasks with both species, the rest algae only."""
    st = np.zeros((n_side * n_side, 2), int)
    st[:, 0] = 1
    lo = (n_side - block) // 2
    for i in range(lo, lo + block):
        for j in range(lo, lo + block):
            st[i * n_side + j, 1] = 1
    return st
