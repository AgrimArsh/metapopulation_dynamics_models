"""Run Model 2.1 (connectivity and immigrants from the actual source populations).

Usage
-----
    python run_model_2_1.py                   # two-flask Ni and delta sweeps + short grid runs
    python run_model_2_1.py --only ni,delta   # skip the grid
    python run_model_2_1.py --quick           # smoke test

Outputs go to ./results_model_2_1/ : raw CSVs, sweep plots (extinction statistics
and mean end-of-interval densities), grid plots, run_info.txt.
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
from run_all import SETUPS, INIT, POP_LABELS, permanent_extinction_time, plot_sweep  # noqa: E402


def sweep_task(args):
    sweep, value, setup, n_runs, n_iter, seed, Ni_fixed, delta_fixed, beta2 = args
    import eco_model_2_1 as eco
    random.seed(seed)
    Ni = value if sweep == "ni" else Ni_fixed
    delta = value if sweep == "delta" else delta_fixed
    rows, dens_rows = [], []
    for r in range(n_runs):
        (h1, h2), (d1, d2) = eco.sim_run_pop(Ni, **INIT, initial_state=SETUPS[setup], iter=n_iter,
                                             delta=delta, beta2=beta2, record_densities=True)
        times = [permanent_extinction_time(h1, 0), permanent_extinction_time(h1, 1),
                 permanent_extinction_time(h2, 0), permanent_extinction_time(h2, 1)]
        n_ext = sum(1 for t in times if 0 < t < n_iter)
        rows.append([value, r] + times + [n_ext])
        d1 = np.array(d1); d2 = np.array(d2)
        # time-averaged end-of-interval densities (zeros included): C1, B1, C2, B2
        dens_rows.append([value, r, d1[:, 1].mean(), d1[:, 3].mean(), d2[:, 1].mean(), d2[:, 3].mean()])
    return sweep, setup, value, rows, dens_rows


def grid_task(args):
    seed, n_iter, dt, steps, beta2 = args
    import eco_model_2_1_grid as g
    N = 10
    st = [[(1, 0) for _ in range(N)] for _ in range(N)]
    for i in range(3, 7):
        for j in range(3, 7):
            st[i][j] = (1, 1)
    hc, hb, dens = g.sim_run_grid_pop(N, 50, 10, 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25, 10, 1.5, 0.8, 2, 0.5,
                                      150, 50, 10, 20, st, iter=n_iter, dt=dt, steps=steps, beta2=beta2,
                                      rng_seed=seed, record_densities=True)
    return dict(frac_chl=hc.mean(axis=(1, 2)), frac_bra=hb.mean(axis=(1, 2)), dens=dens,
                final_chl=hc[-1].astype(float), final_bra=hb[-1].astype(float))


def plot_densities(out, sweep, dens, xlabel):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for col, setup in enumerate(SETUPS):
        a = np.array(dens[setup], dtype=float)
        xs = np.unique(a[:, 0])
        for k, lab in enumerate(["Chl Flask1", "Bra Flask1", "Chl Flask2", "Bra Flask2"]):
            mu = np.array([a[a[:, 0] == x][:, 2 + k].mean() for x in xs])
            axes[col].plot(xs, mu, "o-", ms=3, label=lab)
        axes[col].set_title(f"{setup}: time-averaged end-of-interval density (zeros included)")
        axes[col].set_xlabel(xlabel); axes[col].set_ylabel("density"); axes[col].grid(alpha=0.4)
        axes[col].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"model_2_1_{sweep}_densities.png"), dpi=150); plt.close(fig)


def plot_grid(out, res, n_iter, T):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    sc = np.array([r["frac_chl"] for r in res]); sb = np.array([r["frac_bra"] for r in res])
    t = np.arange(n_iter)
    ax[0].plot(t, sc.mean(0), label="Chlorella"); ax[0].plot(t, sb.mean(0), label="Brachionus")
    ax[0].set_ylim(0, 1); ax[0].set_xlabel("step"); ax[0].set_title("fraction of 100 flasks occupied (mean over runs)")
    ax[0].legend()
    D = np.array([r["dens"] for r in res])  # runs x time x 2
    ax[1].plot(t, D[:, :, 0].mean(0), label="Chlorella C"); ax[1].plot(t, D[:, :, 1].mean(0), label="Brachionus B")
    ax[1].set_xlabel("step"); ax[1].set_title("mean density in occupied flasks"); ax[1].legend()
    fc = np.mean([r["final_chl"] for r in res], 0); fb = np.mean([r["final_bra"] for r in res], 0)
    both = np.mean([r["final_chl"] * r["final_bra"] for r in res], 0)
    im = ax[2].imshow(both, vmin=0, vmax=1); fig.colorbar(im, ax=ax[2], fraction=0.046)
    ax[2].set_title("P(both species present) at final step")
    fig.suptitle(f"Model 2.1 grid: {len(res)} runs x {n_iter} steps, interval T = {T:g}")
    fig.tight_layout(); fig.savefig(os.path.join(out, "model_2_1_grid.png"), dpi=150); plt.close(fig)
    np.save(os.path.join(out, "model_2_1_grid_frac_chl.npy"), sc); np.save(os.path.join(out, "model_2_1_grid_frac_bra.npy"), sb)
    np.save(os.path.join(out, "model_2_1_grid_densities.npy"), D)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=os.path.join(HERE, "results_model_2_1"))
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
    p.add_argument("--grid-T", type=float, default=1000.0, help="chemostat time per step in the grid")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.runs, a.iter, a.grid_runs, a.grid_iter = 5, 20, 1, 5
        a.ni_values, a.delta_values = "0:50:3", "0:1.8:3"
    only = set(a.only.split(","))
    os.makedirs(a.out, exist_ok=True)
    lin = lambda s: list(np.linspace(float(s.split(":")[0]), float(s.split(":")[1]), int(s.split(":")[2])))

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
    dens = {s: {u: [] for u in SETUPS} for s in sweeps}
    gres = []
    print(f"{len(tasks)} tasks on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        it = pool.imap_unordered(_dispatch, tasks)
        for n, res in enumerate(it, 1):
            if res[0] == "grid":
                gres.append(res[1])
            else:
                _, sweep, setup, value, rows, drows = res
                data[sweep][setup].extend(rows); dens[sweep][setup].extend(drows)
            print(f"  [{n}/{len(tasks)}] elapsed {(time.time()-t0)/60:.1f} min", flush=True)

    labels = {"ni": "Ni (inflow nutrient concentration)", "delta": "delta (dilution rate)"}
    for sweep in sweeps:
        with open(os.path.join(a.out, f"model_2_1_{sweep}_raw.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["setup", sweep, "run", "t_chl1", "t_bra1", "t_chl2", "t_bra2", "n_ext",
                        "meanC1", "meanB1", "meanC2", "meanB2"])
            for setup in SETUPS:
                R = sorted(data[sweep][setup], key=lambda r: (r[0], r[1]))
                Dd = {(d[0], d[1]): d[2:] for d in dens[sweep][setup]}
                for r in R:
                    w.writerow([setup] + r + list(Dd[(r[0], r[1])]))
        plot_sweep(a.out, "model_2_1_" + sweep, data[sweep], a.iter, labels[sweep])
        plot_densities(a.out, sweep, dens[sweep], labels[sweep])
    if gres:
        plot_grid(a.out, gres, a.grid_iter, a.grid_T)
    with open(os.path.join(a.out, "run_info.txt"), "w") as fh:
        fh.write(f"{time.ctime()}\nsettings {vars(a)}\ntotal {(time.time()-t0)/60:.1f} min\n")
    print(f"done in {(time.time()-t0)/60:.1f} min -> {a.out}")


def _dispatch(task):
    kind, args = task
    if kind == "grid":
        return ("grid", grid_task(args))
    return ("two",) + sweep_task(args)


if __name__ == "__main__":
    main()
