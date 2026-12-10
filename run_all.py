"""Run every analysis for the (bug-fixed) models in parallel and save results.

Usage
-----
    pip install numpy matplotlib numba
    python run_all.py                 # Ni sweep, delta sweep and grid, all CPU cores
    python run_all.py --quick         # 1-2 minute smoke test first
    python run_all.py --workers 6     # limit the number of cores
    python run_all.py --only ni,grid  # run a subset (ni, delta, grid; hopf is off by default)

Everything is written to ./results/ (or --out): raw CSV / .npy data, PNG
plots, and run_info.txt with the settings and timings.

What is run
-----------
ni     Two-flask model, sweep of Ni (inflow nutrient concentration),
       for both starting setups. Mean time to permanent extinction and number
       of permanent extinctions per run.
delta  Same, sweeping the dilution rate delta.
grid   10x10 grid model (middle 4x4 block starts with both species, the rest
       with Chlorella only); averages over many seeds.
hopf   Single-flask bifurcation diagram over delta (eco_hopf_sim.py, vectorised).

--skip-ode replaces the continuous submodel with a no-op. Occupancy statistics
(ni, delta, grid) are unaffected by this in the current model, because the
extinction/colonization step never reads the densities, so it gives the same
extinction results much faster. Use it only as a preview.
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

SETUPS = {
    "both_full": [(1, 1), (1, 1)],          # both species in both flasks
    "flask2_empty": [(1, 1), (0, 0)],       # both species in flask 1, flask 2 empty
}
INIT = dict(N1_0=150, C1_0=50, R1_0=10, B1_0=20, N2_0=150, C2_0=50, R2_0=10, B2_0=20)
POP_LABELS = ["Chl Flask1", "Bra Flask1", "Chl Flask2", "Bra Flask2"]


# ----------------------------------------------------------------------------
# helpers usable inside worker processes
# ----------------------------------------------------------------------------

def _maybe_skip_ode(skip):
    if not skip:
        return
    import eco_model_2 as eco
    import eco_model_grid as g
    eco.sim_final = lambda N0, C0, R0, B0, **k: (N0, C0, R0, B0)
    g._sim_rk4_single_jit = lambda N0, C0, R0, B0, *a: (N0, C0, R0, B0)
    g._sim_rk4_single = lambda N0, C0, R0, B0, *a: (N0, C0, R0, B0)


def permanent_extinction_time(history, species):
    """First step after which the species is never seen again.
    len(history) if present at the end; 0 if never present."""
    last_alive = -1
    for t, state in enumerate(history):
        if state[species]:
            last_alive = t
    if last_alive == -1:
        return 0
    if last_alive == len(history) - 1:
        return len(history)
    return last_alive + 1


def two_flask_task(args):
    sweep, value, setup, n_runs, n_iter, seed, Ni_fixed, delta_fixed, skip = args
    _maybe_skip_ode(skip)
    import eco_model_2 as eco
    random.seed(seed)
    Ni = value if sweep == "ni" else Ni_fixed
    delta = value if sweep == "delta" else delta_fixed
    rows = []
    for r in range(n_runs):
        h1, h2 = eco.sim_run(Ni, **INIT, initial_state=SETUPS[setup], iter=n_iter, delta=delta)
        times = [permanent_extinction_time(h1, 0), permanent_extinction_time(h1, 1),
                 permanent_extinction_time(h2, 0), permanent_extinction_time(h2, 1)]
        # permanent extinction = present at some point, absent at the end
        n_ext = sum(1 for t in times if 0 < t < n_iter)
        rows.append([value, r] + times + [n_ext])
    return sweep, setup, value, rows


def grid_task(args):
    seed, n_iter, dt, steps, skip, save_full = args
    _maybe_skip_ode(skip)
    import eco_model_grid as g
    N = 10
    start = [[(1, 0) for _ in range(N)] for _ in range(N)]
    for i in range(3, 7):
        for j in range(3, 7):
            start[i][j] = (1, 1)
    hc, hb = g.sim_run_grid(
        N, 50, 10, 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25, 10, 1.5, 0.8, 2, 20, 0.5,
        150, 50, 10, 20, initial_state=start, iter=n_iter, dt=dt, steps=steps, rng_seed=seed)
    out = dict(seed=seed, final_chl=hc[-1].astype(float), final_bra=hb[-1].astype(float),
               frac_chl=hc.mean(axis=(1, 2)), frac_bra=hb.mean(axis=(1, 2)),
               mean_chl=hc.mean(axis=0), mean_bra=hb.mean(axis=0))
    if save_full:
        out["hist_chl"] = hc.astype(np.uint8)
        out["hist_bra"] = hb.astype(np.uint8)
    return out


# ----------------------------------------------------------------------------
# single-flask bifurcation (vectorised version of eco_hopf_sim.py)
# ----------------------------------------------------------------------------

def hopf(out, n_delta, n_steps, dt=0.005, Ni=80.0):
    eps, m, lamb, Kc, Kb, bc, bb = 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25
    delta = np.linspace(0, 1.8, n_delta, endpoint=False)
    N = np.full(n_delta, 150.0); C = np.full(n_delta, 20.0)
    R = np.full(n_delta, 10.0); B = np.full(n_delta, 20.0)
    burn = int(0.8 * n_steps)
    Cmax = np.full(n_delta, -np.inf); Cmin = np.full(n_delta, np.inf)
    Bmax = np.full(n_delta, -np.inf); Bmin = np.full(n_delta, np.inf)
    traj = []
    for k in range(n_steps):
        Fc = bc * N / (Kc + N)
        Fb = bb * C / (Kb + C)
        dN = delta * (Ni - N) - Fc * C
        dC = Fc * C - Fb * B / eps - delta * C
        dR = Fb * R - (delta + m + lamb) * R
        dB = Fb * R - (delta + m) * B
        N = N + dN * dt; C = C + dC * dt; R = R + dR * dt; B = B + dB * dt
        if k >= burn:
            np.maximum(Cmax, C, out=Cmax); np.minimum(Cmin, C, out=Cmin)
            np.maximum(Bmax, B, out=Bmax); np.minimum(Bmin, B, out=Bmin)
            if k % 10 == 0:
                traj.append((C.copy(), B.copy()))
    with open(os.path.join(out, "hopf_bifurcation.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["delta", "C_min", "C_max", "B_min", "B_max"])
        for row in zip(delta, Cmin, Cmax, Bmin, Bmax):
            w.writerow([f"{v:.6g}" for v in row])
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    ax[0].plot(delta, Cmax, ".", ms=3, color="tab:green", label="Chlorella max/min")
    ax[0].plot(delta, Cmin, ".", ms=3, color="tab:green")
    ax[0].plot(delta, Bmax * 5, ".", ms=3, color="tab:red", label="Brachionus x5 max/min")
    ax[0].plot(delta, Bmin * 5, ".", ms=3, color="tab:red")
    ax[0].set_xlabel("delta (dilution rate)"); ax[0].set_ylabel("density (last 20% of run)")
    ax[0].set_title(f"Single flask, Ni = {Ni:g}: min/max after transient"); ax[0].legend()
    # phase portraits for a few deltas
    for d in (0.3, 0.6, 0.9, 1.2):
        i = int(np.argmin(np.abs(delta - d)))
        ax[1].plot([t[0][i] for t in traj], [t[1][i] for t in traj], lw=1, label=f"delta={delta[i]:.2f}")
    ax[1].set_xlabel("Chlorella C"); ax[1].set_ylabel("Brachionus B"); ax[1].set_title("Phase portraits (last 20%)")
    ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "hopf_bifurcation.png"), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------
# plotting
# ----------------------------------------------------------------------------

def plot_sweep(out, sweep, data, n_iter, xlabel):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for col, setup in enumerate(SETUPS):
        rows = np.array(sorted(data[setup], key=lambda r: (r[0], r[1])), dtype=float)
        xs = np.unique(rows[:, 0])
        times = np.array([rows[rows[:, 0] == x][:, 2:6] for x in xs])     # (nx, runs, 4)
        n_ext = np.array([rows[rows[:, 0] == x][:, 6] for x in xs])       # (nx, runs)
        n_runs = times.shape[1]
        ax = axes[0, col]
        for k in range(4):
            mu = times[:, :, k].mean(1); se = times[:, :, k].std(1) / np.sqrt(n_runs)
            ax.plot(xs, mu, "o-", ms=3, label=POP_LABELS[k])
            ax.fill_between(xs, mu - 1.96 * se, mu + 1.96 * se, alpha=0.2)
        ax.set_title(f"{setup}: mean time to permanent extinction\n(capped at {n_iter} steps; band = 95% CI of mean)")
        ax.set_ylabel("steps"); ax.grid(alpha=0.4); ax.legend(fontsize=8)
        ax = axes[1, col]
        mu = n_ext.mean(1); se = n_ext.std(1) / np.sqrt(n_runs)
        ax.plot(xs, mu, "o-", ms=3)
        ax.fill_between(xs, mu - 1.96 * se, mu + 1.96 * se, alpha=0.2)
        ax.set_title(f"{setup}: permanent extinctions per run (of 4 populations)")
        ax.set_xlabel(xlabel); ax.set_ylabel("count"); ax.grid(alpha=0.4)
    fig.tight_layout(); fig.savefig(os.path.join(out, f"two_flask_{sweep}_sweep.png"), dpi=150); plt.close(fig)


def plot_grid(out, results, n_iter):
    import matplotlib.pyplot as plt
    fc = np.mean([r["final_chl"] for r in results], axis=0)
    fb = np.mean([r["final_bra"] for r in results], axis=0)
    mc = np.mean([r["mean_chl"] for r in results], axis=0)
    mb = np.mean([r["mean_bra"] for r in results], axis=0)
    sc = np.array([r["frac_chl"] for r in results]); sb = np.array([r["frac_bra"] for r in results])
    np.save(os.path.join(out, "grid_avg_final_chl.npy"), fc)
    np.save(os.path.join(out, "grid_avg_final_bra.npy"), fb)
    np.save(os.path.join(out, "grid_frac_occupied_chl_runs_x_time.npy"), sc.astype(np.float32))
    np.save(os.path.join(out, "grid_frac_occupied_bra_runs_x_time.npy"), sb.astype(np.float32))
    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    for a, M, t in ((ax[0, 0], fc, "Chlorella: P(occupied) at final step"),
                    (ax[1, 0], fb, "Brachionus: P(occupied) at final step"),
                    (ax[0, 1], mc, "Chlorella: fraction of time occupied"),
                    (ax[1, 1], mb, "Brachionus: fraction of time occupied")):
        im = a.imshow(M, vmin=0, vmax=1, cmap="viridis"); a.set_title(t)
        a.add_patch(plt.Rectangle((2.5, 2.5), 4, 4, fill=False, ec="w", lw=1.5, ls="--"))
        fig.colorbar(im, ax=a, fraction=0.046)
    t = np.arange(sc.shape[1])
    for a, S, name in ((ax[0, 2], sc, "Chlorella"), (ax[1, 2], sb, "Brachionus")):
        a.plot(t, S.mean(0), lw=1, label="mean over runs")
        a.fill_between(t, np.percentile(S, 10, 0), np.percentile(S, 90, 0), alpha=0.3, label="10-90%")
        a.set_ylim(0, 1); a.set_xscale("symlog", linthresh=10); a.set_xlabel("step")
        a.set_title(f"{name}: fraction of 100 flasks occupied"); a.legend(fontsize=8)
    fig.suptitle(f"10x10 grid, {len(results)} runs x {n_iter} steps (dashed: block that starts with both species)")
    fig.tight_layout(); fig.savefig(os.path.join(out, "grid_results.png"), dpi=150); plt.close(fig)


# ----------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=os.path.join(HERE, "results"))
    p.add_argument("--only", default="ni,delta,grid", help="any of ni,delta,grid,hopf")
    p.add_argument("--runs", type=int, default=200, help="replicates per sweep value")
    p.add_argument("--iter", type=int, default=25, help="discrete steps per two-flask run")
    p.add_argument("--ni-values", default="0:50:51", help="start:stop:count")
    p.add_argument("--delta-values", default="0:1.8:51", help="start:stop:count")
    p.add_argument("--ni-fixed", type=float, default=50.0, help="Ni used in the delta sweep")
    p.add_argument("--delta-fixed", type=float, default=0.5, help="delta used in the Ni sweep")
    p.add_argument("--grid-runs", type=int, default=200)
    p.add_argument("--grid-iter", type=int, default=10000)
    p.add_argument("--seed", type=int, default=12345)
    p.add_argument("--quick", action="store_true", help="tiny settings to check everything works")
    p.add_argument("--skip-ode", action="store_true", help="preview only, see docstring")
    a = p.parse_args()

    if a.quick:
        a.runs, a.iter, a.grid_runs, a.grid_iter = 10, 25, 2, 300
        a.ni_values, a.delta_values = "0:50:3", "0:1.8:3"
    only = set(a.only.split(","))
    os.makedirs(a.out, exist_ok=True)

    def lin(spec):
        s, e, n = spec.split(":")
        return list(np.linspace(float(s), float(e), int(n)))

    tasks = []
    sweeps = {}
    if "ni" in only:
        sweeps["ni"] = lin(a.ni_values)
    if "delta" in only:
        sweeps["delta"] = lin(a.delta_values)
    k = 0
    for sweep, values in sweeps.items():
        for setup in SETUPS:
            for v in values:
                tasks.append(("two", (sweep, float(v), setup, a.runs, a.iter, a.seed + k,
                                      a.ni_fixed, a.delta_fixed, a.skip_ode)))
                k += 1
    if "grid" in only:
        for s in range(a.grid_runs):
            tasks.append(("grid", (a.seed + 100000 + s, a.grid_iter, 0.001, 200, a.skip_ode, s == 0)))

    info = [f"started {time.ctime()}", f"workers {a.workers}", f"settings {vars(a)}", ""]
    t0 = time.time()
    two_data = {s: {setup: [] for setup in SETUPS} for s in sweeps}
    grid_results = []

    if tasks:
        # grid tasks are the longest: start them first so the cores stay busy
        tasks.sort(key=lambda t: t[0] != "grid")
        print(f"{len(tasks)} tasks on {a.workers} workers ...", flush=True)
        with Pool(a.workers) as pool:
            jobs = [pool.apply_async(two_flask_task if kind == "two" else grid_task, (args,)) for kind, args in tasks]
            done = 0
            for (kind, _), job in zip(tasks, jobs):
                res = job.get()
                done += 1
                if kind == "two":
                    sweep, setup, value, rows = res
                    two_data[sweep][setup].extend(rows)
                else:
                    if "hist_chl" in res:
                        np.save(os.path.join(a.out, f"grid_single_run_seed{res['seed']}_hist_chl.npy"), res.pop("hist_chl"))
                        np.save(os.path.join(a.out, f"grid_single_run_seed{res['seed']}_hist_bra.npy"), res.pop("hist_bra"))
                    grid_results.append(res)
                el = time.time() - t0
                print(f"  [{done}/{len(tasks)}] {kind} done | elapsed {el/60:.1f} min", flush=True)

    labels = {"ni": "Ni (inflow nutrient concentration)", "delta": "delta (dilution rate)"}
    for sweep in sweeps:
        with open(os.path.join(a.out, f"two_flask_{sweep}_raw.csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["setup", sweep, "run", "t_chl_flask1", "t_bra_flask1", "t_chl_flask2", "t_bra_flask2", "n_permanent_extinctions"])
            for setup in SETUPS:
                for r in sorted(two_data[sweep][setup], key=lambda r: (r[0], r[1])):
                    w.writerow([setup] + r)
        plot_sweep(a.out, sweep, two_data[sweep], a.iter, labels[sweep])
        info.append(f"{sweep} sweep: done")
    if grid_results:
        plot_grid(a.out, grid_results, a.grid_iter)
        info.append(f"grid: {len(grid_results)} runs")
    if "hopf" in only:
        t1 = time.time()
        print("hopf bifurcation ...", flush=True)
        hopf(a.out, 100 if a.quick else 1000, 10000 if a.quick else 100000)
        info.append(f"hopf: {time.time()-t1:.0f} s")

    info.append(f"total {(time.time()-t0)/60:.1f} min" + ("  [SKIP-ODE PREVIEW]" if a.skip_ode else ""))
    with open(os.path.join(a.out, "run_info.txt"), "w") as fh:
        fh.write("\n".join(info) + "\n")
    print("\n".join(info))
    print(f"Results in {a.out}")


if __name__ == "__main__":
    main()