"""Model 2.2, 10x10 grid: two-parameter sweep over Ni (inflow nutrient) and delta
(dilution rate), with checkpointing.

Usage
-----
    python sweep2d_model_2_2_grid.py --estimate       # time a few steps here, print projected run time
    python sweep2d_model_2_2_grid.py --quick          # smoke test (~2 min)
    python sweep2d_model_2_2_grid.py                  # full sweep (resumable: just rerun after a stop)
    python sweep2d_model_2_2_grid.py --plot-only      # redraw the maps from the saved CSV
    python sweep2d_model_2_2_grid.py --x-min 1e-3 --out results_sweep2d_xmin   # with a cutoff (see below)

Defaults
--------
  Ni in [0, 500], 21 values (step 25);  delta in [0, 1.75], 15 values (step 0.125)
  4 independent runs per point, 200 migration events per run, T = 1000 per interval
  every flask starts with both species at its chemostat equilibrium (--layout all);
  --layout block = middle 4x4 both species, the rest Chlorella only (as earlier runs)

Model
-----
Exactly Model 2.2 (eco_model_2_2_grid.sim_run_grid_22), with the minimum density reached
during each interval recorded. --x-min > 0 adds a rule: a species whose density falls
below x_min at ANY time during an interval is set to zero (not Model 2.2 any more; the
default 0 keeps it off). Large-amplitude cycles at high Ni send densities to 1e-24 or
lower and back within an interval, which end-of-interval checks miss.

Measured per run (CSV columns; counts are out of 100 flasks)
---------------------------------------------------------
  occ_chl, occ_bra, occ_both, bra_wo_chl : mean fraction of flasks (second half of the run)
  reg_t_chl, reg_t_bra    : events until the species is gone from the whole grid (= steps if it survives)
  surv_chl, surv_bra      : 1 if the species is still somewhere at the end
  lost_chl, lost_bra      : flasks that lost the species at least once (absent after having it)
  empty_end_chl/_bra      : flasks without the species at the final step
  below{k}_chl/_bra       : flasks where the density fell below 10^-k during some interval
                            while the species was present (k = 1, 3, 6)
  meanC, meanB            : mean end-of-interval density in occupied flasks (second half)
Note: with recolonization, almost every flask loses a species at some point over 200 events
(local extinction risk is >= 0.03 per event), so lost_* tends to saturate near 100. The
occupancy, regional survival and below-threshold counts carry more of the signal.

Outputs (in --out, default ./results_sweep2d/)
  sweep2d_runs.csv           one row per (Ni, delta, run), appended as tasks finish
  sweep2d_maps.png           heat maps of the run-averaged measures over (Ni, delta), with
                             the single-flask chemostat regions outlined
  sweep2d_maps_counts.png    flask counts (lost, empty at end, below thresholds)
Needs eco_model_2_1_grid.py, eco_model_2_2_grid.py (with sim_run_grid_22_track),
run_model_2_2_Tsweep.py, run_all.py, numba.
"""

import argparse
import csv
import os
import sys
import time
import warnings
from multiprocessing import Pool

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from run_model_2_2_Tsweep import equilibria  # noqa: E402

EPS, M, LAMB, KC, KB, BC, BB = 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25
GRID = dict(A=10, e=10, x=1.5, alpha=0.8, y=2)       # grid Hanski / Model 2.2 parameters
THRESH = (1, 3, 6)                                    # below 10^-k
COLS = (["Ni", "delta", "run", "seed", "steps", "occ_chl", "occ_bra", "occ_both", "bra_wo_chl",
         "reg_t_chl", "reg_t_bra", "surv_chl", "surv_bra", "lost_chl", "lost_bra",
         "empty_end_chl", "empty_end_bra"]
        + [f"below{k}_{s}" for k in THRESH for s in ("chl", "bra")] + ["meanC", "meanB"])


def start_densities(Ni, delta):
    alg, coex = equilibria(Ni, delta)
    if coex is not None:
        return coex
    N = alg[0] if np.isfinite(alg[0]) else Ni
    C = alg[1] if alg[1] > 0 else 50.0
    return (min(N, Ni), C, 10.0, 20.0)


def run_task(args):
    Ni, delta, run, seed, steps, T, layout, x_min = args
    warnings.simplefilter("ignore")
    import eco_model_2_2_grid as g
    N = 10
    if layout == "all":
        st = [[(1, 1)] * N for _ in range(N)]
    else:
        st = [[(1, 0)] * N for _ in range(N)]
        for i in range(3, 7):
            for j in range(3, 7):
                st[i][j] = (1, 1)
    x0 = start_densities(Ni, delta)
    dt = min(0.01, T / 10.0); n = max(1, int(round(T / dt)))
    hc, hb, minC, minB, dens = g.sim_run_grid_22_track(
        N, Ni, GRID["A"], EPS, M, LAMB, KC, KB, BC, BB, GRID["e"], GRID["x"], GRID["alpha"], GRID["y"],
        delta, x0[0], x0[1], x0[2], x0[3], st, iter=steps, dt=dt, steps=n, rng_seed=seed, x_min=x_min)
    c = hc.reshape(steps, -1).astype(bool); b = hb.reshape(steps, -1).astype(bool)
    h = steps // 2
    reg = lambda X: next((t for t in range(steps) if not X[t:].any()), steps)
    lost = lambda X: int(((X[:-1] & ~X[1:]).any(axis=0)).sum())     # had it, then lost it
    below = lambda Mn, k: int((np.nan_to_num(Mn, nan=np.inf) < 10.0 ** (-k)).any(axis=0).sum())
    row = [Ni, delta, run, seed, steps,
           c[h:].mean(), b[h:].mean(), (c & b)[h:].mean(), (b & ~c)[h:].mean(),
           reg(c), reg(b), int(c[-1].any()), int(b[-1].any()), lost(c), lost(b),
           int((~c[-1]).sum()), int((~b[-1]).sum())]
    for k in THRESH:
        row += [below(minC, k), below(minB, k)]
    row += [float(np.nanmean(dens[h:, 0])), float(np.nanmean(dens[h:, 1]))]
    return row


# ----------------------------------------------------------------------------- theory overlay
def chemostat_regions(Ni_vals, d_vals):
    """0 = no algae, 1 = algae only, 2 = stable coexistence, 3 = cycles (single flask)."""
    def rhs(x, d, Ni):
        N, C, R, B = x
        Fc = BC * N / (KC + N); Fb = BB * C / (KB + C)
        return np.array([d * (Ni - N) - Fc * C, Fc * C - Fb * B / EPS - d * C,
                         Fb * R - (d + M + LAMB) * R, Fb * R - (d + M) * B])
    Z = np.zeros((len(d_vals), len(Ni_vals)))
    for i, d in enumerate(d_vals):
        for j, Ni in enumerate(Ni_vals):
            alg, co = equilibria(Ni, d)
            if alg[1] <= 0:
                Z[i, j] = 0; continue
            if co is None:
                Z[i, j] = 1; continue
            x = np.array(co); h = 1e-7
            J = np.array([(rhs(x + h * e, d, Ni) - rhs(x - h * e, d, Ni)) / (2 * h) for e in np.eye(4)]).T
            Z[i, j] = 3 if np.max(np.linalg.eigvals(J).real) > 0 else 2
    return Z


def rotifer_window(Ni_vals, d_vals):
    """Where Model 2.2's equilibrium extinction probabilities are < 1 for both species
    (B* > 1.98 and C* > 5.13 for the grid's E_ref = 0.316, x = 1.5)."""
    Bth = 4.261311 * 0.316228 ** (1 / 1.5); Cth = 11.061776 * 0.316228 ** (1 / 1.5)
    Z = np.zeros((len(d_vals), len(Ni_vals)))
    for i, d in enumerate(d_vals):
        for j, Ni in enumerate(Ni_vals):
            _, co = equilibria(Ni, d)
            Z[i, j] = 1.0 if (co is not None and co[3] > Bth and co[1] > Cth) else 0.0
    return Z


# ----------------------------------------------------------------------------- plotting
def load_rows(path):
    with open(path) as fh:
        return [{k: float(v) for k, v in r.items()} for r in csv.DictReader(fh)]


def aggregate(rows, key):
    Ni = sorted({r["Ni"] for r in rows}); dl = sorted({r["delta"] for r in rows})
    Z = np.full((len(dl), len(Ni)), np.nan)
    for i, d in enumerate(dl):
        for j, n in enumerate(Ni):
            v = [r[key] for r in rows if r["Ni"] == n and r["delta"] == d]
            if v:
                Z[i, j] = np.mean(v)
    return np.array(Ni), np.array(dl), Z


def edges(v):
    v = np.asarray(v, float)
    if len(v) == 1:
        return np.array([v[0] - 0.5, v[0] + 0.5])
    mid = (v[:-1] + v[1:]) / 2
    return np.concatenate([[v[0] - (mid[0] - v[0])], mid, [v[-1] + (v[-1] - mid[-1])]])


def plot_maps(out, rows, title_extra=""):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    Ni, dl, _ = aggregate(rows, "occ_chl")
    fNi = np.linspace(max(Ni.min(), 0.5), Ni.max(), 160); fd = np.linspace(max(dl.min(), 0.005), dl.max(), 120)
    R = chemostat_regions(fNi, fd); W = rotifer_window(fNi, fd)

    def overlay(ax):
        ax.contour(fNi, fd, R, levels=[0.5, 1.5, 2.5], colors=["k", "k", "k"], linewidths=[1.4, 1.0, 1.0],
                   linestyles=["solid", "dashed", "dotted"])
        ax.contour(fNi, fd, W, levels=[0.5], colors="m", linewidths=1.2)

    sets = [
        ("sweep2d_maps.png", [
            ("occ_chl", "Chlorella: fraction of flasks occupied", (0, 1)),
            ("occ_bra", "Brachionus: fraction of flasks occupied", (0, 1)),
            ("occ_both", "both species in the same flask", (0, 1)),
            ("surv_chl", "P(Chlorella survives regionally)", (0, 1)),
            ("surv_bra", "P(Brachionus survives regionally)", (0, 1)),
            ("bra_wo_chl", "Brachionus without Chlorella", (0, 0.3)),
            ("reg_t_bra", "Brachionus: events to regional extinction", None),
            ("meanC", "mean C in occupied flasks", None),
            ("meanB", "mean B in occupied flasks", None)]),
        ("sweep2d_maps_counts.png", [
            ("lost_chl", "flasks that ever lost Chlorella", (0, 100)),
            ("lost_bra", "flasks that ever lost Brachionus", (0, 100)),
            ("empty_end_chl", "flasks without Chlorella at the end", (0, 100)),
            ("empty_end_bra", "flasks without Brachionus at the end", (0, 100)),
            ("below1_chl", "flasks where C < 0.1 during an interval", (0, 100)),
            ("below1_bra", "flasks where B < 0.1 during an interval", (0, 100)),
            ("below3_chl", "flasks where C < 1e-3 during an interval", (0, 100)),
            ("below3_bra", "flasks where B < 1e-3 during an interval", (0, 100)),
            ("below6_bra", "flasks where B < 1e-6 during an interval", (0, 100))]),
    ]
    for fname, panels in sets:
        fig, axes = plt.subplots(3, 3, figsize=(17, 13))
        for ax, (key, title, lim) in zip(axes.ravel(), panels):
            _, _, Z = aggregate(rows, key)
            kw = dict(vmin=lim[0], vmax=lim[1]) if lim else {}
            im = ax.pcolormesh(edges(Ni), edges(dl), Z, shading="flat", cmap="viridis", **kw)
            overlay(ax)
            fig.colorbar(im, ax=ax, fraction=0.046)
            ax.set_title(title, fontsize=10); ax.set_xlabel("Ni"); ax.set_ylabel("delta")
        fig.suptitle("Model 2.2 grid sweep" + title_extra + "\nblack: single-flask regions - solid: algae washout, "
                     "dashed: rotifer coexistence limit, dotted: cycles (Hopf);  magenta: Model 2.2 rotifer window "
                     "(equilibrium extinction risk < 1 for both species)", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        fig.savefig(os.path.join(out, fname), dpi=130); plt.close(fig)


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=os.path.join(HERE, "results_sweep2d"))
    p.add_argument("--ni-values", default="0:500:21")
    p.add_argument("--delta-values", default="0:1.75:15")
    p.add_argument("--runs", type=int, default=4)
    p.add_argument("--steps", type=int, default=200, help="migration events per run")
    p.add_argument("--T", type=float, default=1000.0)
    p.add_argument("--layout", choices=["all", "block"], default="all")
    p.add_argument("--x-min", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=31)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--estimate", action="store_true")
    p.add_argument("--plot-only", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.ni_values, a.delta_values, a.runs, a.steps = "0:500:3", "0:1.75:3", 1, 6
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "sweep2d_runs.csv")
    extra = f" (T={a.T:g}, layout={a.layout}" + (f", x_min={a.x_min:g})" if a.x_min > 0 else ")")

    if a.plot_only:
        plot_maps(a.out, load_rows(csv_path), extra); print("maps redrawn"); return

    lin = lambda s: [round(v, 6) for v in np.linspace(*map(float, s.split(":")[:2]), int(s.split(":")[2]))]
    Nis, dls = lin(a.ni_values), lin(a.delta_values)
    tasks = [(n, d, r, a.seed + 1000 * i + 37 * j + r, a.steps, a.T, a.layout, a.x_min)
             for i, d in enumerate(dls) for j, n in enumerate(Nis) for r in range(a.runs)]

    if a.estimate:
        pts = ((50, 0.5), (500, 0.25), (250, 1.5))
        probe = [(pts[i % 3][0], pts[i % 3][1], 0, 1 + i, 3, a.T, a.layout, a.x_min) for i in range(a.workers)]
        warnings.simplefilter("ignore")
        with Pool(a.workers) as pool:
            pool.map(run_task, [t[:4] + (1,) + t[5:] for t in probe])   # compile numba in every worker
            t0 = time.time()
            pool.map(run_task, probe)                                  # one 3-step run per worker, all busy
        per_step = (time.time() - t0) / 3                              # s per grid step per worker, under full load
        total = len(tasks) * a.steps * per_step / a.workers
        print(f"{len(tasks)} runs x {a.steps} events = {len(tasks) * a.steps} grid steps")
        print(f"measured {per_step:.2f} s per grid step per worker -> about {total/3600:.1f} h on {a.workers} workers")
        return

    done = set()
    if os.path.exists(csv_path):
        for r in load_rows(csv_path):
            done.add((round(r["Ni"], 6), round(r["delta"], 6), int(r["run"])))
    todo = [t for t in tasks if (t[0], t[1], t[2]) not in done]
    todo.sort(key=lambda t: (t[2], t[1], t[0]))   # all points once before second runs: early maps are complete
    print(f"{len(tasks)} runs in total, {len(done)} already done, {len(todo)} to go, on {a.workers} workers", flush=True)
    new = not os.path.exists(csv_path)
    t0 = time.time()
    with open(csv_path, "a", newline="") as fh, Pool(a.workers) as pool:
        w = csv.writer(fh)
        if new:
            w.writerow(COLS)
        for k, row in enumerate(pool.imap_unordered(run_task, todo), 1):
            w.writerow(row); fh.flush()
            el = time.time() - t0
            eta = el / k * (len(todo) - k)
            if k % max(1, a.workers) == 0 or k == len(todo):
                print(f"  [{k}/{len(todo)}] elapsed {el/3600:.2f} h, remaining ~{eta/3600:.2f} h", flush=True)
            if k % (10 * a.workers) == 0:       # refresh maps now and then
                try:
                    plot_maps(a.out, load_rows(csv_path), extra)
                except Exception as exc:      # plotting must never stop the run
                    print("  (map refresh failed:", exc, ")")
    plot_maps(a.out, load_rows(csv_path), extra)
    with open(os.path.join(a.out, "run_info.txt"), "a") as fh:
        fh.write(f"{time.ctime()}  settings {vars(a)}  this session {(time.time()-t0)/3600:.2f} h\n")
    print(f"done -> {a.out}")


if __name__ == "__main__":
    main()
