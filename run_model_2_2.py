"""Run Model 2.2 (population-dependent extinction) in parallel.

Usage
-----
    python run_model_2_2.py --quick      # smoke test (~1 min)
    python run_model_2_2.py              # Ni and delta sweeps + short grid runs
    python run_model_2_2.py --only ni,delta

Outputs in ./results_model_2_2/:
  model_2_2_{ni,delta}_raw.csv          one row per run (see header)
  two_flask_model_2_2_{ni,delta}_sweep.png    per-flask extinction times / counts (as before)
  model_2_2_{ni,delta}_regional.png     regional persistence time and P(survive to end)
  model_2_2_{ni,delta}_densities.png    densities while present (conditional on the flag)
  model_2_2_grid.png, model_2_2_grid_*.npy
Needs run_all.py, eco_model_2_1.py, eco_model_2_1_grid.py, eco_model_2_2.py,
eco_model_2_2_grid.py in the same folder.
"""

import argparse
import csv
import os
import random
import sys
import time
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_all import SETUPS, INIT, permanent_extinction_time, plot_sweep  # noqa: E402

SPECIES = ["Chlorella", "Brachionus"]


def regional_extinction_time(h1, h2, s):
    """First step after which species s is absent from both flasks (len if alive at end)."""
    both = [h1[t][s] or h2[t][s] for t in range(len(h1))]
    return permanent_extinction_time([(b,) for b in both], 0)


def sweep_task(args):
    sweep, value, setup, n_runs, n_iter, seed, Ni_fixed, delta_fixed, beta2 = args
    import eco_model_2_2 as m
    random.seed(seed)
    Ni = value if sweep == "ni" else Ni_fixed
    delta = value if sweep == "delta" else delta_fixed
    rows = []
    for r in range(n_runs):
        (h1, h2), (d1, d2) = m.sim_run_22(Ni, **INIT, initial_state=SETUPS[setup], iter=n_iter,
                                          delta=delta, beta2=beta2, record_densities=True)
        times = [permanent_extinction_time(h1, 0), permanent_extinction_time(h1, 1),
                 permanent_extinction_time(h2, 0), permanent_extinction_time(h2, 1)]
        n_ext = sum(1 for t in times if 0 < t < n_iter)
        reg = [regional_extinction_time(h1, h2, 0), regional_extinction_time(h1, h2, 1)]
        d1 = np.array(d1); d2 = np.array(d2)
        f1c = np.array([s[0] for s in h1]); f1b = np.array([s[1] for s in h1])
        f2c = np.array([s[0] for s in h2]); f2b = np.array([s[1] for s in h2])
        # densities while flagged present (summed; divided by counts when aggregating)
        sums = [d1[:, 1][f1c == 1].sum(), d1[:, 3][f1b == 1].sum(), d2[:, 1][f2c == 1].sum(), d2[:, 3][f2b == 1].sum()]
        cnts = [f1c.sum(), f1b.sum(), f2c.sum(), f2b.sum()]
        rows.append([value, r] + times + [n_ext] + reg + sums + cnts)
    return sweep, setup, value, rows


def grid_task(args):
    seed, n_iter, dt, steps, beta2 = args
    import eco_model_2_2_grid as g
    N = 10
    st = [[(1, 0) for _ in range(N)] for _ in range(N)]
    for i in range(3, 7):
        for j in range(3, 7):
            st[i][j] = (1, 1)
    hc, hb, stats = g.sim_run_grid_22(N, 50, 10, 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25, 10, 1.5, 0.8, 2, 0.5,
                                      150, 50, 10, 20, st, iter=n_iter, dt=dt, steps=steps, beta2=beta2,
                                      rng_seed=seed, record_densities=True)
    return dict(frac_chl=hc.mean(axis=(1, 2)), frac_bra=hb.mean(axis=(1, 2)), stats=stats,
                both=(hc[-1] * hb[-1]).astype(float))


def _dispatch(task):
    kind, args = task
    return ("grid", grid_task(args)) if kind == "grid" else ("two",) + sweep_task(args)


def plot_regional(out, sweep, data, n_iter, xlabel):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for col, setup in enumerate(SETUPS):
        a = np.array(data[setup], dtype=float)
        xs = np.unique(a[:, 0])
        for k, sp in enumerate(SPECIES):
            T = [a[a[:, 0] == x][:, 7 + k] for x in xs]
            mu = np.array([t.mean() for t in T]); se = np.array([t.std() / np.sqrt(len(t)) for t in T])
            axes[0, col].plot(xs, mu, "o-", ms=3, label=sp)
            axes[0, col].fill_between(xs, mu - 1.96 * se, mu + 1.96 * se, alpha=0.2)
            surv = np.array([(t >= n_iter).mean() for t in T])
            axes[1, col].plot(xs, surv, "o-", ms=3, label=sp)
        axes[0, col].set_title(f"{setup}: regional persistence time (gone from both flasks)\ncapped at {n_iter} steps")
        axes[0, col].set_ylabel("steps"); axes[0, col].grid(alpha=0.4); axes[0, col].legend(fontsize=8)
        axes[1, col].set_title(f"{setup}: P(species still present somewhere at step {n_iter})")
        axes[1, col].set_ylim(-0.02, 1.02); axes[1, col].set_xlabel(xlabel); axes[1, col].grid(alpha=0.4)
        axes[1, col].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"model_2_2_{sweep}_regional.png"), dpi=150); plt.close(fig)


def plot_densities(out, sweep, data, xlabel):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    labs = ["Chl Flask1", "Bra Flask1", "Chl Flask2", "Bra Flask2"]
    for col, setup in enumerate(SETUPS):
        a = np.array(data[setup], dtype=float)
        xs = np.unique(a[:, 0])
        for k in range(4):
            mu = []
            for x in xs:
                b = a[a[:, 0] == x]
                n = b[:, 13 + k].sum()
                mu.append(b[:, 9 + k].sum() / n if n > 0 else np.nan)
            axes[col].plot(xs, mu, "o-", ms=3, label=labs[k])
        axes[col].set_title(f"{setup}: mean end-of-interval density while flagged present")
        axes[col].set_xlabel(xlabel); axes[col].set_ylabel("density"); axes[col].grid(alpha=0.4)
        axes[col].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"model_2_2_{sweep}_densities.png"), dpi=150); plt.close(fig)


def plot_grid(out, res, n_iter, T):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    sc = np.array([r["frac_chl"] for r in res]); sb = np.array([r["frac_bra"] for r in res])
    St = np.array([r["stats"] for r in res])   # runs x time x 3
    t = np.arange(n_iter)
    ax[0].plot(t, sc.mean(0), label="Chlorella"); ax[0].plot(t, sb.mean(0), label="Brachionus")
    ax[0].plot(t, St[:, :, 2].mean(0), label="Brachionus without Chlorella")
    ax[0].set_ylim(0, 1); ax[0].set_xlabel("step"); ax[0].set_title("fraction of 100 flasks (mean over runs)")
    ax[0].legend(fontsize=8)
    ax[1].plot(t, St[:, :, 0].mean(0), label="Chlorella C"); ax[1].plot(t, St[:, :, 1].mean(0), label="Brachionus B")
    ax[1].set_xlabel("step"); ax[1].set_title("mean density in occupied flasks"); ax[1].legend()
    im = ax[2].imshow(np.mean([r["both"] for r in res], 0), vmin=0, vmax=1); fig.colorbar(im, ax=ax[2], fraction=0.046)
    ax[2].set_title("P(both species present) at final step")
    fig.suptitle(f"Model 2.2 grid: {len(res)} runs x {n_iter} steps, interval T = {T:g}")
    fig.tight_layout(); fig.savefig(os.path.join(out, "model_2_2_grid.png"), dpi=150); plt.close(fig)
    np.save(os.path.join(out, "model_2_2_grid_frac_chl.npy"), sc); np.save(os.path.join(out, "model_2_2_grid_frac_bra.npy"), sb)
    np.save(os.path.join(out, "model_2_2_grid_stats.npy"), St)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=os.path.join(HERE, "results_model_2_2"))
    p.add_argument("--only", default="ni,delta,grid")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--iter", type=int, default=50)
    p.add_argument("--ni-values", default="0:50:26")
    p.add_argument("--delta-values", default="0:1.8:37")
    p.add_argument("--ni-fixed", type=float, default=50.0)
    p.add_argument("--delta-fixed", type=float, default=0.5)
    p.add_argument("--beta2", type=float, default=1.0)
    p.add_argument("--grid-runs", type=int, default=8)
    p.add_argument("--grid-iter", type=int, default=200)
    p.add_argument("--grid-T", type=float, default=1000.0)
    p.add_argument("--seed", type=int, default=2025)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.runs, a.iter, a.grid_runs, a.grid_iter = 5, 20, 1, 5
        a.ni_values, a.delta_values = "0:50:3", "0:1.8:3"
    only = set(a.only.split(","))
    os.makedirs(a.out, exist_ok=True)
    lin = lambda s: list(np.linspace(*map(float, s.split(":")[:2]), int(s.split(":")[2])))

    sweeps = {}
    if "ni" in only: sweeps["ni"] = lin(a.ni_values)
    if "delta" in only: sweeps["delta"] = lin(a.delta_values)
    tasks, k = [], 0
    if "grid" in only:
        steps = int(round(a.grid_T / 0.01))
        for s in range(a.grid_runs):
            tasks.append(("grid", (a.seed + 50000 + s, a.grid_iter, 0.01, steps, a.beta2)))
    for sweep, vals in sweeps.items():
        for setup in SETUPS:
            for v in vals:
                tasks.append(("two", (sweep, float(v), setup, a.runs, a.iter, a.seed + k, a.ni_fixed, a.delta_fixed, a.beta2)))
                k += 1

    t0 = time.time()
    data = {s: {u: [] for u in SETUPS} for s in sweeps}
    gres = []
    print(f"{len(tasks)} tasks on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        for n, res in enumerate(pool.imap_unordered(_dispatch, tasks), 1):
            if res[0] == "grid":
                gres.append(res[1])
            else:
                _, sweep, setup, value, rows = res
                data[sweep][setup].extend(rows)
            print(f"  [{n}/{len(tasks)}] elapsed {(time.time()-t0)/60:.1f} min", flush=True)

    labels = {"ni": "Ni (inflow nutrient concentration)", "delta": "delta (dilution rate)"}
    header = ["setup", "value", "run", "t_chl1", "t_bra1", "t_chl2", "t_bra2", "n_ext",
              "regional_t_chl", "regional_t_bra",
              "sumC1_present", "sumB1_present", "sumC2_present", "sumB2_present",
              "steps_chl1_present", "steps_bra1_present", "steps_chl2_present", "steps_bra2_present"]
    for sweep in sweeps:
        with open(os.path.join(a.out, f"model_2_2_{sweep}_raw.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(header)
            for setup in SETUPS:
                for r in sorted(data[sweep][setup], key=lambda r: (r[0], r[1])):
                    w.writerow([setup] + r)
        plot_sweep(a.out, "model_2_2_" + sweep, {u: [r[:7] for r in data[sweep][u]] for u in SETUPS}, a.iter, labels[sweep])
        plot_regional(a.out, sweep, data[sweep], a.iter, labels[sweep])
        plot_densities(a.out, sweep, data[sweep], labels[sweep])
    if gres:
        plot_grid(a.out, gres, a.grid_iter, a.grid_T)
    with open(os.path.join(a.out, "run_info.txt"), "w") as fh:
        fh.write(f"{time.ctime()}\nsettings {vars(a)}\ntotal {(time.time()-t0)/60:.1f} min\n")
    print(f"done in {(time.time()-t0)/60:.1f} min -> {a.out}")


if __name__ == "__main__":
    main()
