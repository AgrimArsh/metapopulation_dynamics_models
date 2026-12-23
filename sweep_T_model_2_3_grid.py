"""Model 2.3 on a 10x10 network: sweep of the interval T between dispersal events
(T << tau to T >> tau) and of the extinction hazard h_ref, which is a free parameter.

Usage
-----
    python sweep_T_model_2_3_grid.py --quick                  # smoke test (~2 min)
    python sweep_T_model_2_3_grid.py                          # full sweep (resumable: rerun after a stop)
    python sweep_T_model_2_3_grid.py --plot-only              # redraw from the saved CSV
    python sweep_T_model_2_3_grid.py --ext-mode both          # also Model 2.2's per-event rule (once, no h_ref)
    python sweep_T_model_2_3_grid.py --hold rate --rate 0.01  # same mixing per day for every T (see below)

Defaults
--------
  network torus 10x10; layout block (middle 4x4 both species, the rest algae only)
  T in [0.1, 1000], 17 log-spaced values; total time 10000 days for every T
  h_ref in {1e-5, 1e-4, 1e-3, 1e-2, 1e-1} per day: mean time to extinction of a flask
        held at the reference state = 1/h_ref, i.e. from about 270 years down to 10 days
        (Model 2.2's calibration corresponds to about 3.8e-4)
  Ni = 50 (stable equilibrium) and 80 (cycles), delta = 0.5; 8 runs per point
  mu = 0.1 for nutrient, algae and rotifers (medium transfer)
  That is 2 x 17 x 5 x 8 = 1360 runs; about 30-60 min on 16 cores by the smoke test.

What h_ref means
----------------
  A species in a flask goes extinct at rate h(X) = h_ref (X_ref / X)^1.5 per day, X its
  density, X_ref its reference equilibrium density. Its size is not known for real
  chemostats (it should come from the number of individuals per flask), so the sweep
  shows how every result depends on it. A result that holds across the whole range is
  robust; one that appears only for some h_ref needs that range justified.

What is held fixed when T changes (--hold)
------------------------------------------
  fraction (default): every transfer moves the same fraction mu; shorter T then also
           means more mixing per day (mu / T).
  rate   : mu = rate * T (capped at --mu-max), so the mixing per day is the same for
           every T and only how pulsed it is changes. With rate 0.01 and mu-max 0.5 the
           rate is constant up to T = 50 days.

Measured per run: see eco_model_2_3_grid.SUMMARY_KEYS (local extinctions per flask per
100 days, time to regional extinction, spread of the rotifer from the seed, occupancy,
densities, synchrony R of the flasks' cycles, minimum density, runaway flag).

Outputs (in --out, default ./results_Tsweep_model_2_3/)
  Tsweep_runs.csv            one row per run, appended as tasks finish
  Tsweep_lines_Ni<Ni>.png    measures against T, one line per h_ref (median, IQR band);
                             Model 2.2's per-event rule dashed black if run; tau and the
                             cycle period P marked
  Tsweep_maps.png            heat maps over (T, h_ref) for each Ni: P(rotifer survives
                             regionally), rotifer occupancy, synchrony R
  run_info.txt               settings and timings
Needs eco_model_2_3_grid.py in the same folder, numpy, numba, pandas, matplotlib.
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
import eco_model_2_3_grid as m23  # noqa: E402

COLS = (["Ni", "delta", "T", "total_time", "events", "ext_mode", "h_ref", "x_min", "hold",
         "mu_N", "mu_C", "mu_B", "network", "layout", "run", "seed", "P"]
        + m23.SUMMARY_KEYS + ["seconds"])


def parse_logrange(s):
    a, b, n = s.split(":")
    return np.logspace(np.log10(float(a)), np.log10(float(b)), int(n))


def parse_list(s):
    return parse_logrange(s) if ":" in s else np.array([float(v) for v in s.split(",")])


def run_task(args):
    (Ni, delta, T, total_time, ext_mode, h_ref, x_min, hold, mu, rate, mu_max,
     network, layout, run, seed) = args
    warnings.simplefilter("ignore")
    A, _ = m23.build_network(network, 10)
    st = m23.block_layout(10, 4) if layout == "block" else np.ones((A.shape[0], 2), int)
    mus = (min(mu_max, rate * T),) * 3 if hold == "rate" else mu
    t0 = time.time()
    res = m23.sim_run_23(A, Ni, delta, T, total_time, st, mu=mus, ext_mode=ext_mode,
                         h_ref=(h_ref if ext_mode == "hazard" else 0.0), x_min=x_min, rng_seed=seed)
    return ([Ni, delta, T, total_time, res["events"], ext_mode, res["h_ref"], x_min, hold,
             mus[0], mus[1], mus[2], network, layout, run, seed, res["P"]]
            + [res[k] for k in m23.SUMMARY_KEYS] + [time.time() - t0])


def cycle_period(Ni, delta, t_burn=2000.0, t_obs=1000.0, step=0.05):
    """Period of the single-flask cycle (nan if it settles to an equilibrium)."""
    _, co = m23.equilibria(Ni, delta)
    if co is None:
        return np.nan
    Nv, Cv, Rv, Bv = [np.array([v * f]) for v, f in zip(co, (1.0, 1.3, 1.0, 1.0))]
    z = np.zeros(1); big = np.full(1, np.inf)
    m23._flow(Nv, Cv, Rv, Bv, z.copy(), z.copy(), big, big, t_burn, 0.01, delta, Ni, 0.0, False, 0.0)
    cs = []
    for _ in range(int(t_obs / step)):
        m23._flow(Nv, Cv, Rv, Bv, z.copy(), z.copy(), big, big, step, 0.01, delta, Ni, 0.0, False, 0.0)
        cs.append(Cv[0])
    cs = np.array(cs)
    if cs.max() - cs.min() < 1e-3 * cs.mean():
        return np.nan
    pk = np.where((cs[1:-1] > cs[:-2]) & (cs[1:-1] > cs[2:]))[0]
    return float(np.mean(np.diff(pk)) * step) if len(pk) > 2 else np.nan


def timescales(Ni, delta):
    ev = m23.jacobian_eigs(Ni, delta)
    tau = 1.0 / abs(ev.real.max()) if ev is not None else np.nan
    return tau, cycle_period(Ni, delta)


PANELS = [("surv_B", "P(rotifer survives regionally)"),
          ("occ_B", "rotifer: fraction of flasks occupied"),
          ("frac_ever_B", "rotifer: fraction of flasks ever reached"),
          ("ext_B_per_flask_per_100d", "rotifer: local extinctions / flask / 100 d"),
          ("ext_C_per_flask_per_100d", "algae: local extinctions / flask / 100 d"),
          ("meanB_occ", "mean B in occupied flasks"),
          ("meanC_occ", "mean C in occupied flasks"),
          ("sync_R", "synchrony R (1 = in step)"),
          ("t_regional_B", "days until rotifer gone everywhere")]


def plot(csv_path, out_dir, delta):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    df = pd.read_csv(csv_path)
    hold_note = ", ".join(sorted(df.hold.unique()))
    ts = {Ni: timescales(Ni, delta) for Ni in sorted(df.Ni.unique())}
    cmap = plt.get_cmap("viridis")
    for Ni, dN in df.groupby("Ni"):
        tau, Pc = ts[Ni]
        hz = dN[dN.ext_mode == "hazard"]; ev = dN[dN.ext_mode == "event"]
        hs = sorted(hz.h_ref.unique())
        fig, axes = plt.subplots(3, 3, figsize=(15, 11), constrained_layout=True)
        for ax, (col, title) in zip(axes.flat, PANELS):
            for i, h in enumerate(hs):
                q = hz[hz.h_ref == h].groupby("T")[col].quantile([0.25, 0.5, 0.75]).unstack()
                c = cmap(i / max(1, len(hs) - 1))
                ax.plot(q.index, q[0.5], "-o", ms=3, color=c, label=f"h_ref = {h:.0e} /d")
                ax.fill_between(q.index, q[0.25], q[0.75], color=c, alpha=0.15, lw=0)
            if len(ev):
                q = ev.groupby("T")[col].median()
                ax.plot(q.index, q.values, "--", color="k", lw=1, label="Model 2.2 rule (per event)")
            if np.isfinite(tau):
                ax.axvline(tau, color="0.5", lw=0.8, ls=":")
            if np.isfinite(Pc):
                ax.axvline(Pc, color="0.5", lw=0.8, ls="-.")
            ax.set_xscale("log"); ax.set_xlabel("T, days between dispersal events")
            ax.set_title(title, fontsize=10)
        axes.flat[0].legend(fontsize=8)
        sub = f"tau = {tau:.2f} d (dotted)" + (f", cycle period P = {Pc:.1f} d (dash-dot)" if np.isfinite(Pc) else ", no cycles")
        fig.suptitle(f"Model 2.3 T sweep, Ni = {Ni:g}, delta = {delta:g}, hold {hold_note}; "
                     f"median and interquartile range over runs\n{sub}", fontsize=11)
        out = os.path.join(out_dir, f"Tsweep_lines_Ni{Ni:g}.png")
        fig.savefig(out, dpi=130); plt.close(fig); print("wrote", out)
    # heat maps over (T, h_ref)
    hz = df[df.ext_mode == "hazard"]
    nis = sorted(hz.Ni.unique())
    maps = [("surv_B", "P(rotifer survives regionally)", (0, 1)),
            ("occ_B", "rotifer occupancy", (0, 1)),
            ("sync_R", "synchrony R", (0, 1))]
    fig, axes = plt.subplots(len(nis), len(maps), figsize=(5 * len(maps), 4 * len(nis)),
                             constrained_layout=True, squeeze=False)
    for r, Ni in enumerate(nis):
        tau, Pc = ts[Ni]
        for c, (col, title, lim) in enumerate(maps):
            ax = axes[r, c]
            g = hz[hz.Ni == Ni].groupby(["h_ref", "T"])[col].mean().unstack()
            # cells drawn in log10 coordinates so every (T, h_ref) value gets an equal cell
            lx, ly = np.log10(g.columns.values), np.log10(g.index.values)
            im = ax.pcolormesh(lx, ly, g.values, shading="nearest", vmin=lim[0], vmax=lim[1], cmap="viridis")
            xt = np.arange(np.ceil(lx.min()), np.floor(lx.max()) + 1)
            ax.set_xticks(xt, [f"{10 ** v:g}" for v in xt])
            ax.set_yticks(ly, [f"{10 ** v:.0e}" for v in ly])
            if np.isfinite(tau):
                ax.axvline(np.log10(tau), color="w", lw=0.8, ls=":")
            if np.isfinite(Pc):
                ax.axvline(np.log10(Pc), color="w", lw=0.8, ls="-.")
            ax.set_xlabel("T, days between dispersal events"); ax.set_ylabel("h_ref, per day")
            ax.set_title(f"Ni = {Ni:g}: {title}", fontsize=10)
            fig.colorbar(im, ax=ax)
    fig.suptitle(f"Model 2.3: mean over runs; white dotted = tau, dash-dot = cycle period (hold {hold_note})",
                 fontsize=11)
    out = os.path.join(out_dir, "Tsweep_maps.png")
    fig.savefig(out, dpi=130); plt.close(fig); print("wrote", out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--T-values", default="0.1:1000:17", help="a:b:n log-spaced")
    ap.add_argument("--h-ref-list", default="1e-5,1e-4,1e-3,1e-2,1e-1",
                    help="comma list, or a:b:n log-spaced (per day)")
    ap.add_argument("--x-min", type=float, default=0.0, help="densities below this are extinct at once (0 = off)")
    ap.add_argument("--total-time", type=float, default=10000.0)
    ap.add_argument("--ni-list", default="50,80")
    ap.add_argument("--delta", type=float, default=0.5)
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--mu", type=float, default=0.1, help="fraction moved per event (all species)")
    ap.add_argument("--mu-C", type=float, default=None, help="override for algae")
    ap.add_argument("--mu-B", type=float, default=None, help="override for rotifers")
    ap.add_argument("--hold", choices=["fraction", "rate"], default="fraction")
    ap.add_argument("--rate", type=float, default=0.01, help="mixing per day when --hold rate")
    ap.add_argument("--mu-max", type=float, default=0.5)
    ap.add_argument("--ext-mode", choices=["hazard", "event", "both"], default="hazard")
    ap.add_argument("--network", default="torus", help="torus or grid")
    ap.add_argument("--layout", choices=["block", "all"], default="block")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--seed", type=int, default=23)
    ap.add_argument("--out", default=None, help="default ./results_Tsweep_model_2_3_<hold>/")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()

    if a.out is None:
        a.out = os.path.join(HERE, f"results_Tsweep_model_2_3_{a.hold}")
    if a.quick:
        a.T_values, a.h_ref_list, a.total_time, a.runs = "0.3:300:5", "1e-4,1e-2", 1500.0, 2
        a.out = a.out + "_quick"
    os.makedirs(a.out, exist_ok=True)
    csv_path = os.path.join(a.out, "Tsweep_runs.csv")
    if a.plot_only:
        plot(csv_path, a.out, a.delta)
        return

    Ts = parse_logrange(a.T_values)
    hrefs = parse_list(a.h_ref_list)
    ni_list = [float(v) for v in a.ni_list.split(",")]
    modes = ["hazard", "event"] if a.ext_mode == "both" else [a.ext_mode]
    mu = (a.mu, a.mu if a.mu_C is None else a.mu_C, a.mu if a.mu_B is None else a.mu_B)

    def key(Ni, T, mode, h, run):
        return (float(Ni), round(float(T), 10), mode, "nan" if mode == "event" else f"{float(h):.6g}", int(run))

    done = set()
    if os.path.exists(csv_path):
        with open(csv_path) as fh:
            for r in csv.DictReader(fh):
                done.add(key(r["Ni"], r["T"], r["ext_mode"], r["h_ref"] if r["ext_mode"] == "hazard" else 0, r["run"]))
    else:
        with open(csv_path, "w", newline="") as fh:
            csv.writer(fh).writerow(COLS)
    rng = np.random.default_rng(a.seed)
    tasks = []
    for Ni in ni_list:
        for T in Ts:
            for mode in modes:
                for h in (hrefs if mode == "hazard" else [np.nan]):
                    for run in range(a.runs):
                        seed = int(rng.integers(1, 2**31 - 1))
                        if key(Ni, T, mode, h, run) in done:
                            continue
                        tasks.append((Ni, a.delta, float(T), a.total_time, mode, float(h), a.x_min,
                                      a.hold, mu, a.rate, a.mu_max, a.network, a.layout, run, seed))
    tasks.sort(key=lambda t: t[2])      # shortest T (most events) first
    print(f"{len(tasks)} runs to do ({len(done)} already in {csv_path}); workers {a.workers}")
    for Ni in ni_list:
        tau, Pc = timescales(Ni, a.delta)
        print(f"  Ni={Ni:g}, delta={a.delta:g}: tau = {tau:.2f} d, cycle period = {Pc:.2f} d")
    t0 = time.time()
    with open(os.path.join(a.out, "run_info.txt"), "a") as fh:
        fh.write(f"{time.ctime()}  settings {vars(a)}\n")
    with Pool(a.workers) as pool, open(csv_path, "a", newline="") as fh:
        w = csv.writer(fh)
        for i, row in enumerate(pool.imap_unordered(run_task, tasks), 1):
            w.writerow(row); fh.flush()
            if i % max(1, len(tasks) // 20) == 0 or i == len(tasks):
                print(f"  {i}/{len(tasks)} done, {(time.time() - t0) / 60:.1f} min")
    with open(os.path.join(a.out, "run_info.txt"), "a") as fh:
        fh.write(f"  this session {(time.time() - t0) / 3600:.2f} h\n")
    plot(csv_path, a.out, a.delta)


if __name__ == "__main__":
    main()
