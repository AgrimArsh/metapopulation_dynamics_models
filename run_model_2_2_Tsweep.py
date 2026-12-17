"""Model 2.2: sweep over the length T of the chemostat (Fussmann) phase between
migration events, from short intervals up to T = 1000 (where every interval ends
on the attractor).

Usage
-----
    python run_model_2_2_Tsweep.py --quick                 # smoke test
    python run_model_2_2_Tsweep.py                         # Ni=50, delta=0.5 (stable equilibrium)
    python run_model_2_2_Tsweep.py --ni 80 --delta 0.5 --out results_Tsweep_Ni80   # cycling regime
    python run_model_2_2_Tsweep.py --total-time 2000       # same elapsed time for every T
    python run_model_2_2_Tsweep.py --with-grid             # also a few grid runs per T (slow at large T)

Options
-------
--T-values a:b:n   n values log-spaced between a and b (default 0.1:1000:25)
--iter             migration events per run (default 50). With --total-time, the number
                   of events is instead round(total_time / T), so every T covers the same
                   elapsed time (short T then means many events).
--init equilibrium (default) starts each flask at its chemostat equilibrium for the
                   given Ni, delta: coexistence equilibrium where both species start, algae-only
                   equilibrium where only algae start, N = Ni in an empty flask. Use --init default
                   for the starting densities of the earlier runs, (N,C,R,B) = (150,50,10,20).
                   With those, rotifers crash the algae within ~2 time units and algae recover
                   only after ~15, so for 1 <~ T <~ 10 the first extinction draw always finds C ~ 0
                   (an artefact of the start, not of T).
Runs where a density exceeds --runaway (default 1e4; Ni is at most a few hundred)
are flagged as immigration-dominated ("runaway"): at short T immigrants accumulate
faster than the chemostat washes them out. They are kept in the CSV, counted in the
plots, and excluded from the persistence averages.

Outputs (in --out, default ./results_model_2_2_Tsweep/):
  Tsweep_raw.csv           one row per run
  Tsweep_persistence.png   regional persistence (steps and time) and P(survive to end) vs T
  Tsweep_densities.png     densities while present vs T, and fraction of runaway runs
  Tsweep_grid.png / Tsweep_grid.csv   (with --with-grid)
Needs eco_model_2_1.py, eco_model_2_2.py (and eco_model_2_1_grid.py, eco_model_2_2_grid.py
for --with-grid) and run_all.py in the same folder.
"""

import argparse
import csv
import os
import random
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_all import SETUPS, INIT, permanent_extinction_time  # noqa: E402

SPECIES = ["Chlorella", "Brachionus"]
EPS, M, LAMB, KC, KB, BC, BB = 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25


def equilibria(Ni, delta):
    """(N, C, R, B) for the algae-only and coexistence equilibria (None if absent)."""
    Na = delta * KC / (BC - delta) if delta < BC else np.inf
    alg = (Na, Ni - Na, 0.0, 0.0) if Na < Ni else (Ni, 0.0, 0.0, 0.0)
    g = delta + M + LAMB
    if g >= BB or alg[1] <= 0:
        return alg, None
    C = KB * g / (BB - g)
    if C >= Ni:
        return alg, None
    f = lambda N: delta * (Ni - N) - BC * N / (KC + N) * C     # decreasing in N; root in (0, Ni)
    lo, hi = 0.0, Ni
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    N = 0.5 * (lo + hi)
    B = EPS * delta * (Ni - N - C) / g
    if B <= 0:
        return alg, None
    R = B * (delta + M) / g
    return alg, (N, C, R, B)


def initial_densities(mode, setup, Ni, delta):
    if mode == "default":
        return dict(INIT)
    alg, coex = equilibria(Ni, delta)
    out = {}
    for f, occ in zip((1, 2), SETUPS[setup]):
        if occ == (1, 1):
            x = coex if coex is not None else (alg[0], alg[1], INIT["R1_0"], INIT["B1_0"])
        elif occ == (1, 0):
            x = alg
        else:
            x = (Ni, 0.0, 0.0, 0.0)
        out.update({f"N{f}_0": x[0], f"C{f}_0": x[1], f"R{f}_0": x[2], f"B{f}_0": x[3]})
    return out


def regional_time(h1, h2, s):
    both = [h1[t][s] or h2[t][s] for t in range(len(h1))]
    return permanent_extinction_time([(b,) for b in both], 0)


def two_flask_task(args):
    T, setup, n_runs, n_iter, seed, Ni, delta, runaway, init_mode = args
    warnings.simplefilter("ignore")
    import eco_model_2_2 as m
    random.seed(seed)
    rows = []
    init = initial_densities(init_mode, setup, Ni, delta)
    for r in range(n_runs):
        (h1, h2), (d1, d2) = m.sim_run_22(Ni, **init, initial_state=SETUPS[setup], iter=n_iter,
                                          delta=delta, record_densities=True, T=T)
        D = np.array(d1 + d2, dtype=float)
        bad = int((~np.isfinite(D)).any() or np.nanmax(D) > runaway)
        reg = [regional_time(h1, h2, 0), regional_time(h1, h2, 1)]
        d1 = np.array(d1); d2 = np.array(d2)
        f1c = np.array([s[0] for s in h1]); f1b = np.array([s[1] for s in h1])
        f2c = np.array([s[0] for s in h2]); f2b = np.array([s[1] for s in h2])
        C_sum = d1[:, 1][f1c == 1].sum() + d2[:, 1][f2c == 1].sum()
        B_sum = d1[:, 3][f1b == 1].sum() + d2[:, 3][f2b == 1].sum()
        C_n = int(f1c.sum() + f2c.sum()); B_n = int(f1b.sum() + f2b.sum())
        rows.append([T, setup, r, n_iter, bad, reg[0], reg[1], reg[0] * T, reg[1] * T,
                     int(reg[0] >= n_iter), int(reg[1] >= n_iter), C_sum, C_n, B_sum, B_n])
    return rows


def grid_task(args):
    T, seed, n_iter, Ni, delta, runaway, init_mode = args
    warnings.simplefilter("ignore")
    import eco_model_2_2_grid as g
    N = 10
    st = [[(1, 0) for _ in range(N)] for _ in range(N)]
    for i in range(3, 7):
        for j in range(3, 7):
            st[i][j] = (1, 1)
    dt = min(0.01, T / 10.0); steps = max(1, int(round(T / dt)))
    # grid model takes one set of starting densities for all flasks (masked by occupancy)
    if init_mode == "equilibrium":
        alg, coex = equilibria(Ni, delta)
        x0 = coex if coex is not None else (alg[0], alg[1], 10.0, 20.0)
    else:
        x0 = (150, 50, 10, 20)
    hc, hb, stats = g.sim_run_grid_22(N, Ni, 10, 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25, 10, 1.5, 0.8, 2, delta,
                                      x0[0], x0[1], x0[2], x0[3], st, iter=n_iter, dt=dt, steps=steps,
                                      rng_seed=seed, record_densities=True)
    S = np.array(stats, dtype=float)
    bad = int((~np.isfinite(S[:, :2])).any() or np.nanmax(S[:, :2]) > runaway)
    half = n_iter // 2   # average over the second half of the run
    return [T, seed, bad, hc[half:].mean(), hb[half:].mean(), S[half:, 2].mean(),
            S[half:, 0].mean(), S[half:, 1].mean(), int(hc[-1].any()), int(hb[-1].any())]


def _dispatch(task):
    kind, args = task
    return (kind, two_flask_task(args) if kind == "two" else grid_task(args))


def plot_two(out, rows, total_time):
    import matplotlib.pyplot as plt
    a = np.array([[r[0], r[4], r[5], r[6], r[7], r[8], r[9], r[10], r[11], r[12], r[13], r[14]]
                  for r in rows], dtype=float)
    setups = [r[1] for r in rows]
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    fig2, ax2 = plt.subplots(1, 3, figsize=(17, 4.5))
    for row, setup in enumerate(SETUPS):
        b = a[np.array(setups) == setup]
        Ts = np.unique(b[:, 0])
        ok = b[:, 1] == 0
        for k, sp in enumerate(SPECIES):
            ms = [b[(b[:, 0] == T) & ok][:, 2 + k] for T in Ts]
            mt = [b[(b[:, 0] == T) & ok][:, 4 + k] for T in Ts]
            sv = [b[(b[:, 0] == T) & ok][:, 6 + k] for T in Ts]
            f = lambda L: np.array([x.mean() if len(x) else np.nan for x in L])
            ax[row, 0].plot(Ts, f(ms), "o-", ms=3, label=sp)
            ax[row, 1].plot(Ts, f(mt), "o-", ms=3, label=sp)
            ax[row, 2].plot(Ts, f(sv), "o-", ms=3, label=sp)
        ax[row, 0].set_title(f"{setup}: regional persistence (migration events)")
        ax[row, 1].set_title(f"{setup}: regional persistence (time = events x T)")
        ax[row, 2].set_title(f"{setup}: P(species present somewhere at end)")
        ax[row, 1].set_yscale("log"); ax[row, 2].set_ylim(-0.02, 1.02)
        for c in range(3):
            ax[row, c].set_xscale("log"); ax[row, c].grid(alpha=0.4, which="both"); ax[row, c].legend(fontsize=8)
            ax[row, c].set_xlabel("T (length of chemostat phase)")
        # densities and runaway fraction
        dC = [b[(b[:, 0] == T) & ok] for T in Ts]
        C = [x[:, 8].sum() / x[:, 9].sum() if len(x) and x[:, 9].sum() > 0 else np.nan for x in dC]
        B = [x[:, 10].sum() / x[:, 11].sum() if len(x) and x[:, 11].sum() > 0 else np.nan for x in dC]
        ax2[0].plot(Ts, C, "o-", ms=3, label=setup); ax2[1].plot(Ts, B, "o-", ms=3, label=setup)
        ax2[2].plot(Ts, [b[b[:, 0] == T][:, 1].mean() for T in Ts], "o-", ms=3, label=setup)
    for c, t in enumerate(["Chlorella C while present", "Brachionus B while present", "fraction of runaway runs"]):
        ax2[c].set_xscale("log"); ax2[c].set_title(t); ax2[c].set_xlabel("T"); ax2[c].grid(alpha=0.4, which="both")
        ax2[c].legend(fontsize=8)
    note = f" (same elapsed time {total_time:g} for every T)" if total_time else ""
    fig.suptitle("Model 2.2: sweep over the chemostat-phase length T" + note)
    fig.tight_layout(); fig.savefig(os.path.join(out, "Tsweep_persistence.png"), dpi=150); plt.close(fig)
    fig2.tight_layout(); fig2.savefig(os.path.join(out, "Tsweep_densities.png"), dpi=150); plt.close(fig2)


def plot_grid(out, grows):
    import matplotlib.pyplot as plt
    g = np.array(grows, dtype=float)
    Ts = np.unique(g[:, 0])
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ok = g[:, 2] == 0
    sel = lambda T, c: g[(g[:, 0] == T) & ok][:, c]
    m = lambda T, c: sel(T, c).mean() if len(sel(T, c)) else np.nan
    ax[0].plot(Ts, [m(T, 3) for T in Ts], "o-", label="Chlorella")
    ax[0].plot(Ts, [m(T, 4) for T in Ts], "o-", label="Brachionus")
    ax[0].plot(Ts, [m(T, 5) for T in Ts], "o-", label="Brachionus without Chlorella")
    ax[0].set_title("grid: occupied fraction (2nd half of run)"); ax[0].set_ylim(0, 1)
    ax[1].plot(Ts, [m(T, 6) for T in Ts], "o-", label="C"); ax[1].plot(Ts, [m(T, 7) for T in Ts], "o-", label="B")
    ax[1].set_title("grid: densities in occupied flasks"); ax[1].set_yscale("log")
    ax[2].plot(Ts, [g[g[:, 0] == T][:, 2].mean() for T in Ts], "o-", label="runaway")
    ax[2].plot(Ts, [m(T, 9) for T in Ts], "o-", label="P(Brachionus present at end)")
    ax[2].set_title("grid: runaway fraction / rotifer persistence"); ax[2].set_ylim(-0.02, 1.02)
    for c in range(3):
        ax[c].set_xscale("log"); ax[c].set_xlabel("T"); ax[c].grid(alpha=0.4, which="both"); ax[c].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "Tsweep_grid.png"), dpi=150); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=os.path.join(HERE, "results_model_2_2_Tsweep"))
    p.add_argument("--T-values", default="0.1:1000:25")
    p.add_argument("--ni", type=float, default=50.0)
    p.add_argument("--delta", type=float, default=0.5)
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--iter", type=int, default=50)
    p.add_argument("--total-time", type=float, default=None)
    p.add_argument("--runaway", type=float, default=1e4)
    p.add_argument("--init", choices=["equilibrium", "default"], default="equilibrium")
    p.add_argument("--with-grid", action="store_true")
    p.add_argument("--grid-T-values", default="0.3,1,3,10,30,100,300,1000")
    p.add_argument("--grid-runs", type=int, default=4)
    p.add_argument("--grid-iter", type=int, default=100)
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.T_values, a.runs, a.iter, a.grid_T_values, a.grid_runs, a.grid_iter = "0.1:1000:4", 5, 20, "1,1000", 1, 4
    os.makedirs(a.out, exist_ok=True)
    lo, hi, n = a.T_values.split(":")
    Ts = list(np.geomspace(float(lo), float(hi), int(n)))

    tasks, k = [], 0
    for T in sorted(Ts, reverse=True):            # longest first: keeps all cores busy
        n_iter = max(1, int(round(a.total_time / T))) if a.total_time else a.iter
        for setup in SETUPS:
            tasks.append(("two", (float(T), setup, a.runs, n_iter, a.seed + k, a.ni, a.delta, a.runaway, a.init)))
            k += 1
    if a.with_grid:
        for T in [float(x) for x in a.grid_T_values.split(",")]:
            for s in range(a.grid_runs):
                tasks.append(("grid", (T, a.seed + 90000 + 100 * s + int(T * 10) % 97, a.grid_iter, a.ni, a.delta, a.runaway, a.init)))
        tasks.sort(key=lambda t: -(t[1][0] * (1000 if t[0] == "grid" else 1)))

    t0 = time.time(); rows, grows = [], []
    print(f"{len(tasks)} tasks on {a.workers} workers (Ni={a.ni}, delta={a.delta}, init={a.init})", flush=True)
    with Pool(a.workers) as pool:
        for n_done, (kind, res) in enumerate(pool.imap_unordered(_dispatch, tasks), 1):
            (rows.extend(res) if kind == "two" else grows.append(res))
            print(f"  [{n_done}/{len(tasks)}] elapsed {(time.time()-t0)/60:.1f} min", flush=True)

    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    with open(os.path.join(a.out, "Tsweep_raw.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["T", "setup", "run", "n_events", "runaway", "regional_events_chl", "regional_events_bra",
                    "regional_time_chl", "regional_time_bra", "chl_survived", "bra_survived",
                    "sumC_present", "n_chl_present", "sumB_present", "n_bra_present"])
        w.writerows(rows)
    plot_two(a.out, rows, a.total_time)
    if grows:
        grows.sort()
        with open(os.path.join(a.out, "Tsweep_grid.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["T", "seed", "runaway", "occ_chl", "occ_bra", "bra_without_chl", "C_occupied", "B_occupied",
                        "chl_present_end", "bra_present_end"])
            w.writerows(grows)
        plot_grid(a.out, grows)
    with open(os.path.join(a.out, "run_info.txt"), "w") as fh:
        fh.write(f"{time.ctime()}\nsettings {vars(a)}\ntotal {(time.time()-t0)/60:.1f} min\n")
    print(f"done in {(time.time()-t0)/60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
