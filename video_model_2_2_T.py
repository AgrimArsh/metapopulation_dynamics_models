"""Model 2.2: videos of the Ni sweep and the delta sweep, animated over the length T
of the chemostat (Fussmann) phase between migration events.

Each frame is one value of T (log-spaced, short to long); each frame shows, against
Ni (or delta), for both starting set-ups:
  - P(species still present somewhere after the last migration event)
  - regional persistence (migration events until gone from both flasks)
  - densities while present (both species, log scale)
The yellow band marks where the single-flask chemostat cycles (Hopf region);
the dashed grey curve is the fraction of runaway (immigration-dominated) runs.

Usage
-----
    python video_model_2_2_T.py --param ni       # Ni sweep video (delta fixed, default 0.5)
    python video_model_2_2_T.py --param delta    # delta sweep video (Ni fixed, default 80)
    python video_model_2_2_T.py --param ni --quick                    # smoke test
    python video_model_2_2_T.py --param ni --render-only results_video_ni/video_ni_data.csv
                                                  # re-render from saved data, no simulation

Defaults (chosen so that both sweeps cross the cycling region, where T should matter):
  --param ni    : Ni in [0, 100] (26 values), delta = 0.5   (cycles for Ni > 57.3)
  --param delta : delta in [0, 1.8] (37 values), Ni = 80    (cycles for 0.151 < delta < 0.971)
  T in [0.3, 1000], 30 log-spaced frames; 200 runs per point; 50 migration events per run;
  flasks start at their chemostat equilibrium (--init equilibrium).
Use e.g. --ni-values 0:50:26 --delta-fixed 0.5 to match the earlier Model 2.2 runs.

Output (in --out, default ./results_video_<param>/):
  video_<param>_data.csv         aggregated results per (T, value, setup)
  video_<param>_over_T.mp4       (or .gif if ffmpeg is not available)
  frames/                        PNG of every frame (with --save-frames)
Needs eco_model_2_1.py, eco_model_2_2.py, run_all.py, run_model_2_2_Tsweep.py in the same
folder; ffmpeg for mp4 (otherwise a GIF is written with Pillow).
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
from run_model_2_2_Tsweep import SETUPS, regional_time, initial_densities, equilibria  # noqa: E402

EPS, M, LAMB, KC, KB, BC, BB = 0.25, 0.055, 0.4, 4.3, 15, 3.3, 2.25
FIELDS = ["T", "value", "setup", "n_runs", "n_runaway",
          "reg_chl_mean", "reg_chl_se", "reg_bra_mean", "reg_bra_se",
          "surv_chl", "surv_bra", "C_present", "B_present"]


# ----------------------------------------------------------------------------- simulation
def task(args):
    param, value, T, setup, n_runs, n_iter, seed, ni_fixed, delta_fixed, runaway, init_mode = args
    warnings.simplefilter("ignore")
    import eco_model_2_2 as m
    random.seed(seed)
    Ni = value if param == "ni" else ni_fixed
    delta = value if param == "delta" else delta_fixed
    init = initial_densities(init_mode, setup, Ni, delta)
    reg_c, reg_b, sv_c, sv_b = [], [], [], []
    C_sum = C_n = B_sum = B_n = 0.0
    n_bad = 0
    for _ in range(n_runs):
        (h1, h2), (d1, d2) = m.sim_run_22(Ni, **init, initial_state=SETUPS[setup], iter=n_iter,
                                          delta=delta, record_densities=True, T=T)
        D = np.array(d1 + d2, dtype=float)
        if (~np.isfinite(D)).any() or np.nanmax(D) > runaway:
            n_bad += 1
            continue
        rc, rb = regional_time(h1, h2, 0), regional_time(h1, h2, 1)
        reg_c.append(rc); reg_b.append(rb); sv_c.append(rc >= n_iter); sv_b.append(rb >= n_iter)
        d1 = np.array(d1); d2 = np.array(d2)
        for d, h in ((d1, h1), (d2, h2)):
            pc = np.array([s[0] for s in h]) == 1; pb = np.array([s[1] for s in h]) == 1
            C_sum += d[:, 1][pc].sum(); C_n += pc.sum(); B_sum += d[:, 3][pb].sum(); B_n += pb.sum()
    mean = lambda x: float(np.mean(x)) if len(x) else np.nan
    se = lambda x: float(np.std(x) / np.sqrt(len(x))) if len(x) > 1 else np.nan
    return [T, value, setup, n_runs, n_bad, mean(reg_c), se(reg_c), mean(reg_b), se(reg_b),
            mean(sv_c), mean(sv_b), C_sum / C_n if C_n else np.nan, B_sum / B_n if B_n else np.nan]


def simulate(a, Ts, values):
    tasks, k = [], 0
    for T in Ts:
        for v in values:
            for setup in SETUPS:
                tasks.append((a.param, float(v), float(T), setup, a.runs, a.iter, a.seed + k,
                              a.ni_fixed, a.delta_fixed, a.runaway, a.init))
                k += 1
    tasks.sort(key=lambda t: -t[2])            # longest T first keeps all cores busy
    rows, t0 = [], time.time()
    print(f"{len(tasks)} tasks ({len(Ts)} T values x {len(values)} {a.param} values x 2 set-ups) "
          f"on {a.workers} workers", flush=True)
    with Pool(a.workers) as pool:
        for n, r in enumerate(pool.imap_unordered(task, tasks), 1):
            rows.append(r)
            if n % 20 == 0 or n == len(tasks):
                el = time.time() - t0
                print(f"  [{n}/{len(tasks)}] elapsed {el/60:.1f} min", flush=True)
    rows.sort(key=lambda r: (r[0], r[2], r[1]))
    return rows


# ----------------------------------------------------------------------------- theory overlay
def cycling_intervals(param, values, ni_fixed, delta_fixed):
    """Intervals of the swept parameter where the coexistence equilibrium is unstable (cycles)."""
    def rhs(x, d, Ni):
        N, C, R, B = x
        Fc = BC * N / (KC + N); Fb = BB * C / (KB + C)
        return np.array([d * (Ni - N) - Fc * C, Fc * C - Fb * B / EPS - d * C,
                         Fb * R - (d + M + LAMB) * R, Fb * R - (d + M) * B])

    def unstable(v):
        Ni, d = (v, delta_fixed) if param == "ni" else (ni_fixed, v)
        _, x = equilibria(Ni, d)
        if x is None:
            return False
        x = np.array(x); h = 1e-7
        J = np.array([(rhs(x + h * e, d, Ni) - rhs(x - h * e, d, Ni)) / (2 * h) for e in np.eye(4)]).T
        return np.max(np.linalg.eigvals(J).real) > 0

    fine = np.linspace(min(values), max(values), 600)
    flags = [unstable(v) for v in fine]
    out, start = [], None
    for v, f in zip(fine, flags):
        if f and start is None:
            start = v
        if not f and start is not None:
            out.append((start, v)); start = None
    if start is not None:
        out.append((start, fine[-1]))
    return out


# ----------------------------------------------------------------------------- rendering
def load_csv(path):
    with open(path) as fh:
        r = list(csv.DictReader(fh))
    rows = [[float(x["T"]), float(x["value"]), x["setup"], int(x["n_runs"]), int(x["n_runaway"])]
            + [float(x[f]) for f in FIELDS[5:]] for x in r]
    return rows


def render(rows, a, out_path, save_frames_dir=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import animation

    Ts = sorted({r[0] for r in rows}); values = sorted({r[1] for r in rows})
    by = {(r[0], r[2]): [] for r in rows}
    for r in rows:
        by[(r[0], r[2])].append(r)
    for k in by:
        by[k].sort(key=lambda r: r[1])
    xlabel = "Ni (inflow nutrient concentration)" if a.param == "ni" else "delta (dilution rate)"
    fixed = f"delta = {a.delta_fixed:g}" if a.param == "ni" else f"Ni = {a.ni_fixed:g}"
    cyc = cycling_intervals(a.param, values, a.ni_fixed, a.delta_fixed)
    dens = np.array([r[11] for r in rows] + [r[12] for r in rows], dtype=float)
    dens = dens[np.isfinite(dens) & (dens > 0)]
    Dlo = max(0.05, np.nanmin(dens) / 1.5) if dens.size else 0.05
    Dhi = np.nanmax(dens) * 1.5 if dens.size else 100.0
    Pmax = max(a.iter, np.nanmax([r[5] for r in rows] + [1.0])) * 1.03
    col = {"Chlorella": "tab:green", "Brachionus": "tab:red"}

    fig = plt.figure(figsize=(16, 9.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[0.12, 1, 1], hspace=0.45, wspace=0.25,
                          left=0.05, right=0.98, top=0.93, bottom=0.08)
    axT = fig.add_subplot(gs[0, :])
    axes = [[fig.add_subplot(gs[1 + i, j]) for j in range(3)] for i in range(2)]

    def draw(fi):
        T = Ts[fi]
        axT.clear()
        axT.set_xscale("log"); axT.set_xlim(Ts[0] / 1.2, Ts[-1] * 1.2); axT.set_yticks([])
        axT.plot(Ts, np.zeros(len(Ts)), "|", color="grey", ms=10)
        axT.plot([T], [0], "v", color="k", ms=14)
        axT.set_title(f"Model 2.2  |  {xlabel.split(' ')[0]} sweep at {fixed}  |  "
                      f"chemostat phase T = {T:.3g}   (frame {fi + 1}/{len(Ts)})", fontsize=13)
        axT.set_xlabel("T (log scale)")
        for i, setup in enumerate(SETUPS):
            R = np.array([r[:2] + r[3:] for r in by[(T, setup)]], dtype=float)
            x = R[:, 1]
            runaway = R[:, 3] / np.maximum(R[:, 2], 1)
            a0, a1, a2 = axes[i]
            for ax in (a0, a1, a2):
                ax.clear()
            for ax in (a0, a1, a2):
                for lo, hi in cyc:
                    ax.axvspan(lo, hi, color="gold", alpha=0.18, lw=0)
                ax.set_xlim(min(values), max(values)); ax.grid(alpha=0.35)
            a0.plot(x, R[:, 8], "o-", ms=3, color=col["Chlorella"], label="Chlorella")
            a0.plot(x, R[:, 9], "o-", ms=3, color=col["Brachionus"], label="Brachionus")
            a0.plot(x, runaway, "--", color="grey", lw=1.2, label="runaway runs")
            a0.set_ylim(-0.03, 1.03); a0.set_title(f"{setup}: P(present at end, after {a.iter} events)", fontsize=10)
            for k, (sp, j) in enumerate((("Chlorella", 4), ("Brachionus", 6))):
                mu, s = R[:, j], R[:, j + 1]
                a1.plot(x, mu, "o-", ms=3, color=col[sp], label=sp)
                a1.fill_between(x, mu - 1.96 * np.nan_to_num(s), mu + 1.96 * np.nan_to_num(s), color=col[sp], alpha=0.2)
            a1.set_ylim(0, Pmax); a1.set_title(f"{setup}: regional persistence (events)", fontsize=10)
            a2.plot(x, R[:, 10], "o-", ms=3, color=col["Chlorella"], label="Chlorella C")
            a2.plot(x, R[:, 11], "s-", ms=3, color=col["Brachionus"], label="Brachionus B")
            a2.set_yscale("log", nonpositive="mask"); a2.set_ylim(Dlo, Dhi)
            a2.set_title(f"{setup}: densities while present (log)", fontsize=10)
            if i == 0:
                for ax in (a0, a1, a2):
                    ax.legend(fontsize=8, loc="upper left")
            if i == 1:
                for ax in (a0, a1, a2):
                    ax.set_xlabel(xlabel)
        return []

    if cyc:
        fig.text(0.5, 0.015, "yellow band: single-flask chemostat cycles (Hopf region)   |   "
                 "dashed grey: fraction of runaway (immigration-dominated) runs, excluded from averages",
                 ha="center", fontsize=9, color="dimgray")

    if save_frames_dir:
        os.makedirs(save_frames_dir, exist_ok=True)
        for fi in range(len(Ts)):
            draw(fi); fig.savefig(os.path.join(save_frames_dir, f"frame_{fi:03d}.png"), dpi=110)
    anim = animation.FuncAnimation(fig, draw, frames=len(Ts), interval=1000 / a.fps, blit=False)
    if animation.writers.is_available("ffmpeg") and not out_path.endswith(".gif"):
        writer = animation.FFMpegWriter(fps=a.fps, bitrate=2400)
    else:
        out_path = os.path.splitext(out_path)[0] + ".gif"
        writer = animation.PillowWriter(fps=a.fps)
    anim.save(out_path, writer=writer, dpi=a.dpi)
    plt.close(fig)
    return out_path


# ----------------------------------------------------------------------------- main
def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--param", choices=["ni", "delta"], required=True)
    p.add_argument("--workers", type=int, default=os.cpu_count())
    p.add_argument("--out", default=None)
    p.add_argument("--T-values", default="0.3:1000:30", help="a:b:n, log-spaced")
    p.add_argument("--ni-values", default="0:100:26")
    p.add_argument("--delta-values", default="0:1.8:37")
    p.add_argument("--ni-fixed", type=float, default=80.0, help="Ni used in the delta sweep")
    p.add_argument("--delta-fixed", type=float, default=0.5, help="delta used in the Ni sweep")
    p.add_argument("--runs", type=int, default=200)
    p.add_argument("--iter", type=int, default=50)
    p.add_argument("--runaway", type=float, default=1e4)
    p.add_argument("--init", choices=["equilibrium", "default"], default="equilibrium")
    p.add_argument("--fps", type=float, default=3.0)
    p.add_argument("--dpi", type=int, default=110)
    p.add_argument("--save-frames", action="store_true")
    p.add_argument("--render-only", default=None, help="path to a saved video_<param>_data.csv")
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--quick", action="store_true")
    a = p.parse_args()
    if a.quick:
        a.T_values, a.runs, a.iter = "0.3:1000:4", 4, 15
        a.ni_values, a.delta_values = "0:100:6", "0:1.8:6"
    a.out = a.out or os.path.join(HERE, f"results_video_{a.param}")
    os.makedirs(a.out, exist_ok=True)

    if a.render_only:
        rows = load_csv(a.render_only)
    else:
        lo, hi, n = a.T_values.split(":")
        Ts = list(np.geomspace(float(lo), float(hi), int(n)))
        spec = a.ni_values if a.param == "ni" else a.delta_values
        s0, s1, sn = spec.split(":")
        values = list(np.linspace(float(s0), float(s1), int(sn)))
        t0 = time.time()
        rows = simulate(a, Ts, values)
        with open(os.path.join(a.out, f"video_{a.param}_data.csv"), "w", newline="") as fh:
            w = csv.writer(fh); w.writerow(FIELDS); w.writerows(rows)
        with open(os.path.join(a.out, "run_info.txt"), "w") as fh:
            fh.write(f"{time.ctime()}\nsettings {vars(a)}\nsimulation {(time.time()-t0)/60:.1f} min\n")
    path = render(rows, a, os.path.join(a.out, f"video_{a.param}_over_T.mp4"),
                  os.path.join(a.out, "frames") if a.save_frames else None)
    print(f"video written: {path}")


if __name__ == "__main__":
    main()
