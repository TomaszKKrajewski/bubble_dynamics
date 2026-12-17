"""Analyse verification runs: wall velocity, solution type, Fig. 5-style plots.

For every case directory it reads run.py's profiles_step_new<k>.npz (every 500 steps) and
  * tracks the wall: outermost radius where phi crosses v(Tn)/2, v(Tn) = broken-phase minimum;
  * fits the stationary wall velocity xi_w to R_wall(t) over the last part of the run (--fit-from)
    and reports the drift: slope over the second half of that window minus the first half;
  * classifies the solution (a) by xi_w against c_s and c_J (the paper's definition) and (b) from
    the final fluid profile: shock ahead of the wall and/or rarefaction behind it;
  * records v_max and T_max/Tc of the final profile.
Writes summary.csv / summary.json and fig5_reproduction.png in each analysed suite folder.

Usage: python analyze.py runs/<suite> [runs/<suite2> ...] [--fit-from 0.5] [--no-plots]
"""
import argparse
import csv
import glob
import json
import math
import os
import re

import numpy as np

from models import CS, alpha_theta, broken_minimum, c_jouguet, classify, enthalpy, load_case

TYPE_COLOURS = {"deflagration": "#d6409f", "hybrid": "#8e44ad", "detonation": "#2e86de", "unclear": "#7f8c8d"}
REFERENCE_CSV = os.path.join(os.path.dirname(os.path.abspath(__file__)), "reference", "fig5_digitized.csv")


def load_reference():
    """Points of the paper's Fig. 5 (upper row): {model: [(eta/Tc, xi_w, type), ...]} sorted in eta."""
    ref = {}
    if not os.path.exists(REFERENCE_CSV):
        return ref
    with open(REFERENCE_CSV, encoding="utf-8") as fh:
        for row in csv.reader(fh):
            if not row or row[0].startswith("#") or row[0] == "model":
                continue
            ref.setdefault(row[0], []).append((float(row[1]), float(row[2]), row[3]))
    return {m: sorted(v) for m, v in ref.items()}


def paper_value(ref_points, eta):
    """Paper's xi_w at eta: exact grid point, or log-linear interpolation between two neighbours of the
    same solution type (NaN inside the velocity gap or outside the scanned range)."""
    for e, x, k in ref_points:
        if abs(math.log(e / eta)) < 1e-3:
            return x, k
    for (e1, x1, k1), (e2, x2, k2) in zip(ref_points, ref_points[1:]):
        if e1 < eta < e2 and k1 == k2:
            return x1 + (x2 - x1) * math.log(eta / e1) / math.log(e2 / e1), k1
    return float("nan"), "gap"


def snapshots(case_dir):
    files = glob.glob(os.path.join(case_dir, "benchmarks_data", "point_0", "profiles_step_new*.npz"))
    return sorted(files, key=lambda f: int(re.search(r"new(\d+)\.npz$", f).group(1)))


def wall_position(r, phi, level):
    """Outermost radius where phi crosses `level` (linear interpolation); NaN if it never does."""
    above = np.nonzero(phi > level)[0]
    if above.size == 0 or above[-1] + 1 >= r.size:
        return np.nan
    j = above[-1]
    return r[j] + (phi[j] - level) / (phi[j] - phi[j + 1]) * (r[j + 1] - r[j])


def smooth(v, width=6):
    """Box average over `width` cells: removes the grid-scale (odd-even) noise, keeps shells and shocks."""
    kernel = np.ones(width) / width
    return np.convolve(np.pad(v, width, mode="edge"), kernel, mode="same")[width:-width]


def fluid_type(r, v, R_w, t, dr):
    """Solution type from the final, smoothed profile: mean flow in a window just ahead of the wall
    (shock shell) and just behind it (rarefaction). Windows are 0.02 wide in xi, starting 0.01 from
    the wall (hybrid shells and rarefactions are only a few 0.01 wide in xi)."""
    vs = smooth(v)
    xi, xi_w = r / t, R_w / t
    if not np.isfinite(R_w):
        return "unclear", 0.0, 0.0
    vmax = float(np.max(vs[r > 0.5 * R_w]))      # outside the noisy core of the bubble
    if vmax <= 0:
        return "unclear", 0.0, 0.0
    gap = max(0.01, 4 * dr / t)
    ahead = (xi > xi_w + gap) & (xi < xi_w + gap + 0.02)
    behind = (xi < xi_w - gap) & (xi > xi_w - gap - 0.02)
    v_ahead = float(np.mean(vs[ahead])) / vmax if ahead.any() else 0.0
    v_behind = float(np.mean(vs[behind])) / vmax if behind.any() else 0.0
    shock, rarefaction = v_ahead > 0.15, v_behind > 0.15
    kind = {(True, False): "deflagration", (True, True): "hybrid",
            (False, True): "detonation"}.get((shock, rarefaction), "unclear")
    return kind, v_ahead, v_behind


def noise_metrics(r, v, R_w):
    """Grid-scale noise: rms of v - smooth(v) inside the bubble (r < R_w/2), and the largest
    sawtooth amplitude |v_i - (v_{i-1} + v_{i+1})/2| among the first 20 cells (centre of the bubble)."""
    inner = r < 0.5 * R_w if np.isfinite(R_w) else r < 0
    rms = float(np.sqrt(np.mean((v - smooth(v))[inner] ** 2))) if inner.any() else float("nan")
    saw = float(np.max(np.abs(v[1:20] - 0.5 * (v[:19] + v[2:21]))))
    return rms, saw


def analyse_case(case_dir, fit_from):
    case = load_case(os.path.join(case_dir, "case.json"))
    info_path = os.path.join(case_dir, "run_info.json")
    info = {}
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as fh:
            info = json.load(fh)
    files = snapshots(case_dir)
    res = {"name": os.path.basename(os.path.normpath(case_dir)), "model": case["model"],
           "eta_over_Tc": case["eta_over_Tc"], "dr": case["dr"], "dt": case["dt"], "t_max": case["t_max"],
           "status": info.get("status", "missing"),
           "ms_per_step": info.get("time_loop", {}).get("ms_per_step"), "elapsed_s": info.get("elapsed_s")}
    if not files:
        return res, None
    level = 0.5 * broken_minimum(case, case["Tn"])
    alpha = alpha_theta(case)
    t, Rw = [], []
    for f in files:
        d = np.load(f)
        step = int(re.search(r"new(\d+)\.npz$", f).group(1))
        t.append(step * case["dt"])
        Rw.append(wall_position(d["r"], d["phi"], level))
    t, Rw = np.array(t), np.array(Rw)
    last = np.load(files[-1])
    r, v, T = last["r"], last["v"], last["T"]
    ok = np.isfinite(Rw)
    win = ok & (t >= fit_from * t[-1])
    xi_w = drift = np.nan
    if win.sum() >= 3:
        xi_w = float(np.polyfit(t[win], Rw[win], 1)[0])
        tw = t[win]
        mid = 0.5 * (tw[0] + tw[-1])
        a, b = win & (t <= mid), win & (t >= mid)
        if a.sum() >= 2 and b.sum() >= 2:
            drift = float(np.polyfit(t[b], Rw[b], 1)[0] - np.polyfit(t[a], Rw[a], 1)[0])
    kind_fluid, va, vb = fluid_type(r, v, Rw[-1], t[-1], case["dr"])
    noise_rms, sawtooth = noise_metrics(r, v, Rw[-1])
    # v_max, T_max of the fluid shell: outside r < R_w/2, where the grid-scale noise sits
    outer = r > 0.5 * Rw[-1] if np.isfinite(Rw[-1]) else np.ones(r.size, dtype=bool)
    res.update(alpha=round(alpha, 5), c_J=round(c_jouguet(alpha), 4), xi_w=xi_w, drift=drift,
               type_by_xi=classify(xi_w, alpha) if np.isfinite(xi_w) else "unclear",
               type_by_profile=kind_fluid, v_ahead_rel=round(va, 3), v_behind_rel=round(vb, 3),
               v_max=float(np.max(smooth(v)[outer])),
               T_max_over_Tc=float(np.max(smooth(T)[outer]) / case["Tc"]),
               noise_rms=noise_rms, sawtooth_r0=sawtooth, t_final=float(t[-1]), R_wall_final=float(Rw[-1]))
    trace = {"t": t, "R_w": Rw, "xi": r / t[-1], "v": v, "T": T, "type": res["type_by_xi"]}
    return res, trace


def plot_fig5(results, traces, path, title="", reference=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    reference = reference or {}
    models = sorted({r["model"] for r in results})
    fig, axs = plt.subplots(2, len(models), figsize=(5.2 * len(models), 7.2), squeeze=False,
                            constrained_layout=True)
    for col, m in enumerate(models):
        rows = sorted([r for r in results if r["model"] == m and np.isfinite(r.get("xi_w", np.nan))],
                      key=lambda r: r["eta_over_Tc"])
        ax = axs[0, col]
        if m in reference:
            ax.plot([p[0] for p in reference[m]], [p[1] for p in reference[m]], "s", ms=3, mfc="none",
                    mec="#9aa5b1", mew=0.6, label="paper (Fig. 5)", zorder=1)
        for kind in ("deflagration", "hybrid", "detonation"):
            pts = [r for r in rows if r["type_by_xi"] == kind]
            if pts:
                ax.plot([r["eta_over_Tc"] for r in pts], [r["xi_w"] for r in pts], "o", ms=4,
                        color=TYPE_COLOURS[kind], label=f"{kind}s")
        alpha = rows[0]["alpha"] if rows else float("nan")
        if rows:
            ax.axhline(rows[0]["c_J"], ls="--", lw=0.8, color=TYPE_COLOURS["detonation"])
            ax.text(1.0, rows[0]["c_J"] + 0.01, "$c_J$", ha="right", va="bottom",
                    color=TYPE_COLOURS["detonation"])
        ax.axhline(CS, ls="--", lw=0.8, color=TYPE_COLOURS["deflagration"])
        ax.text(1.0, CS - 0.01, "$c_s$", ha="right", va="top", color=TYPE_COLOURS["deflagration"])
        ax.set_xscale("log")
        ax.set_xlim(1e-2, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel(r"$\eta/T_c$")
        ax.set_ylabel(r"$\xi_w$")
        ax.grid(lw=0.4)
        ax.set_title(f"{m}: $\\alpha$ = {alpha:.3f}")
        ax.legend(loc="lower left", fontsize=8)
        ax = axs[1, col]
        for r in rows:
            tr = traces.get(r["name"])
            if tr is not None:     # 6-cell running mean: hides the grid-scale noise inside the bubble
                ax.plot(tr["xi"], smooth(tr["v"]), lw=0.8, color=TYPE_COLOURS[r["type_by_xi"]])
        ax.set_xlim(0, 1)
        ax.set_ylim(bottom=0)
        ax.set_xlabel(r"$\xi = r/t$")
        ax.set_ylabel(r"$v$ (6-cell running mean)")
        ax.grid(lw=0.4)
        ax.set_title(f"{m}: final velocity profiles")
    if title:
        fig.suptitle(title)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_fig6(case_dirs, path, results=None):
    """Time evolution of v(xi) and w(xi)/w_N for a few cases, in the layout of the paper's Fig. 6.
    Coloured curves: 6-cell running mean at successive snapshots (darker = later);
    grey: the raw final profile, which shows the grid-scale noise inside the bubble."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    by_name = {r["name"]: r for r in (results or [])}
    cmap = plt.get_cmap("Blues")
    fig, axs = plt.subplots(len(case_dirs), 2, figsize=(10, 2.7 * len(case_dirs)), squeeze=False,
                            constrained_layout=True)
    for i, d in enumerate(case_dirs):
        case = load_case(os.path.join(d, "case.json"))
        files = snapshots(d)
        if not files:
            continue
        w_n = enthalpy(case, 0.0, case["Tn"])
        steps = [int(re.search(r"new(\d+)\.npz$", f).group(1)) for f in files]
        t_end = steps[-1] * case["dt"]
        for f, k in zip(files, steps):
            z = np.load(f)
            t = k * case["dt"]
            if t < 0.15 * t_end:
                continue
            xi = z["r"] / t
            colour = cmap(0.3 + 0.7 * t / t_end)
            axs[i, 0].plot(xi, smooth(z["v"]), lw=0.8, color=colour)
            axs[i, 1].plot(xi, smooth(enthalpy(case, z["phi"], z["T"])) / w_n, lw=0.8, color=colour)
            if f == files[-1]:
                axs[i, 0].plot(xi, z["v"], lw=0.3, color="0.6", zorder=0)
                axs[i, 1].plot(xi, enthalpy(case, z["phi"], z["T"]) / w_n, lw=0.3, color="0.6", zorder=0)
        name = os.path.basename(os.path.normpath(d))
        r = by_name.get(name, {})
        label = f"{name}: {r.get('type_by_xi', '')}, $\\xi_w$ = {r.get('xi_w', float('nan')):.3f}"
        for j, ylab in enumerate(("$v$", "$w/w_N$")):
            axs[i, j].set_xlim(0.2, 1.0)
            axs[i, j].set_xlabel(r"$\xi$")
            axs[i, j].set_ylabel(ylab)
            axs[i, j].grid(lw=0.3)
            axs[i, j].axvline(CS, ls="--", lw=0.6, color="k")
        axs[i, 0].set_title(label, fontsize=9)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--fit-from", type=float, default=0.5, help="fit xi_w on t >= this fraction of t_final")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()
    reference = load_reference()
    for suite_dir in args.dirs:
        cases = sorted(d for d in glob.glob(os.path.join(suite_dir, "*"))
                       if os.path.exists(os.path.join(d, "case.json")))
        results, traces = [], {}
        for d in cases:
            res, tr = analyse_case(d, args.fit_from)
            if res["model"] in reference:
                res["xi_paper"], res["type_paper"] = paper_value(reference[res["model"]], res["eta_over_Tc"])
                res["dxi_vs_paper"] = res.get("xi_w", np.nan) - res["xi_paper"]
            results.append(res)
            if tr is not None:
                traces[res["name"]] = tr
        keys = ["name", "model", "eta_over_Tc", "dr", "dt", "t_max", "status", "xi_w", "drift", "type_by_xi",
                "type_by_profile", "xi_paper", "type_paper", "dxi_vs_paper", "v_ahead_rel", "v_behind_rel",
                "v_max", "T_max_over_Tc", "noise_rms", "sawtooth_r0", "c_J", "ms_per_step", "elapsed_s"]
        with open(os.path.join(suite_dir, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(results)
        with open(os.path.join(suite_dir, "summary.json"), "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=1, default=float)
        print(f"== {suite_dir}")
        print(f"{'case':26s} {'eta/Tc':>7s} {'xi_w':>7s} {'drift':>7s} {'paper':>6s} {'diff':>7s} "
              f"{'type (xi)':>13s} {'type (profile)':>15s} {'v_max':>7s} {'Tmax/Tc':>8s} {'noise':>7s} "
              f"{'ms/step':>8s} {'run [s]':>8s}")
        for r in results:
            print(f"{r['name']:26s} {r['eta_over_Tc']:7.4f} {r.get('xi_w', np.nan):7.3f} "
                  f"{r.get('drift', np.nan):7.3f} {r.get('xi_paper', np.nan):6.3f} "
                  f"{r.get('dxi_vs_paper', np.nan):7.3f} {r.get('type_by_xi', '-'):>13s} "
                  f"{r.get('type_by_profile', '-'):>15s} {r.get('v_max', np.nan):7.4f} "
                  f"{r.get('T_max_over_Tc', np.nan):8.4f} {r.get('noise_rms', np.nan):7.4f} "
                  f"{r.get('ms_per_step') or float('nan'):8.1f} "
                  f"{r.get('elapsed_s') or float('nan'):8.0f}  {r['status']}")
        if not args.no_plots and traces:
            plot_fig5(results, traces, os.path.join(suite_dir, "fig5_reproduction.png"),
                      title=os.path.basename(os.path.normpath(suite_dir)), reference=reference)


if __name__ == "__main__":
    main()
