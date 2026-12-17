"""Summary and figure of a production run of field_fluid_cuda (or field_fluid).

Reads the snapshots profiles_step_new<k>.npz and run_info.json of one run folder and
  * checks that every array of every snapshot is finite;
  * with --reference DIR, checks that the snapshots the two runs share are bit-identical
    (e.g. the first 10 000 steps against the 10 000-step benchmark run);
  * tracks the wall: outermost radius R_w where phi falls through v_t/2 (v_t = broken minimum at T_n),
    its velocity xi_w = dR_w/dt, Lorentz factor gamma_w and width (phi from 3/4 to 1/4 of v_t) in
    grid points;
  * records the largest |v| and the range of T/T_n of every snapshot, and the time per 10 000 steps
    from the progress lines of log.txt;
  * writes analysis.json and the figure <name>.png / .pdf into the run folder.

Usage (from the project folder):
  python cuda/validation/analyze_production.py cuda/runs/production_100k
      [--reference cpp/validation/runs/compare/production/cuda/benchmarks_data/point_1]
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Broken minimum of the production model at T_n = 1140 GeV, from bubble.py's scan
# (np.linspace(0, 20000, 1000000)); cpp/validation/runs/compare/summary.json, "bounce".
VT_PRODUCTION = 16666.147314998176

plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "axes.linewidth": 0.6,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "lines.linewidth": 1.0,
                     "axes.edgecolor": "#52514e", "xtick.color": "#52514e", "ytick.color": "#52514e",
                     "axes.labelcolor": "#0b0b0b"})
BLUE, INK, GREY, LIGHT = "#2a78d6", "#0b0b0b", "#52514e", "#a3a29c"


def snapshot_steps(d):
    files = glob.glob(os.path.join(d, "profiles_step_new*.npz"))
    return sorted(int(re.search(r"new(\d+)\.npz$", f).group(1)) for f in files)


def load(d, step):
    with np.load(os.path.join(d, f"profiles_step_new{step}.npz")) as z:
        return {k: z[k] for k in z.files}


def crossing(r, phi, level):
    """Outermost radius where phi falls through level (linear interpolation); nan if it never does."""
    above = phi >= level
    idx = np.where(above[:-1] & ~above[1:])[0]
    if idx.size == 0:
        return np.nan
    i = idx[-1]
    return float(r[i] + (phi[i] - level) / (phi[i] - phi[i + 1]) * (r[i + 1] - r[i]))


def style(ax):
    ax.grid(lw=0.3, color="#d9d8d3")
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def log_timing(run_dir, nsteps, total_s):
    """Seconds per block between the progress lines of log.txt (every 10% of the run)."""
    path = os.path.join(run_dir, "log.txt")
    if not os.path.exists(path):
        return []
    with open(path, "rb") as fh:
        raw = fh.read()
    # Windows PowerShell 5.1 writes "> log.txt" as UTF-16
    text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8-sig", errors="replace")
    marks = [(int(m.group(1)), float(m.group(2)))
             for m in re.finditer(rf"step (\d+)/{nsteps}\s+([\d.]+) s elapsed", text)]
    if total_s is not None:
        marks.append((nsteps, total_s))
    out, prev = [], (0, 0.0)
    for step, sec in marks:
        out.append({"from_step": prev[0], "to_step": step, "seconds": round(sec - prev[1], 3),
                    "ms_per_step": round(1e3 * (sec - prev[1]) / (step - prev[0]), 4)})
        prev = (step, sec)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir")
    ap.add_argument("--reference", help="folder of another run of the same case; shared snapshots must be bit-identical")
    ap.add_argument("--vt", type=float, default=VT_PRODUCTION, help="broken minimum at T_n (GeV)")
    ap.add_argument("--curves", type=int, default=10, help="number of profiles drawn")
    ap.add_argument("--name", default=None, help="figure file name (default: name of the run folder)")
    args = ap.parse_args()

    run = os.path.abspath(args.run_dir)
    info = json.load(open(os.path.join(run, "run_info.json"), encoding="utf-8"))
    cfg = info["config"]
    dt, dr, Tn, R = float(cfg["dt"]), float(cfg["dr"]), float(cfg["Tn"]), float(cfg["R"])
    vt = args.vt
    steps = snapshot_steps(run)
    if not steps:
        raise SystemExit(f"no snapshots in {run}")

    res = {"run_dir": run, "status": info.get("status"), "nsteps": info.get("nsteps"), "snapshots": len(steps),
           "vt": vt, "Tn": Tn, "dt": dt, "dr": dr, "R": R,
           "time_loop": info.get("time_loop"), "gpu": info.get("gpu"),
           "timing_blocks": log_timing(run, info.get("nsteps"), info.get("time_loop", {}).get("seconds"))}

    if args.reference:
        ref = os.path.abspath(args.reference)
        shared = [s for s in snapshot_steps(ref) if s in steps]
        identical = all(all(np.array_equal(load(run, s)[k], b[k]) for k in b)
                        for s in shared for b in [load(ref, s)])
        res["reference"] = {"dir": ref, "shared_snapshots": len(shared),
                            "steps": [shared[0], shared[-1]] if shared else [], "bit_identical": bool(identical)}

    rows, nonfinite, prof = [], 0, {}
    draw = set(steps[-1] * (i + 1) // args.curves for i in range(args.curves))
    for s in steps:
        d = load(run, s)
        nonfinite += sum(int((~np.isfinite(d[k])).sum()) for k in d)
        r, phi, v, T = d["r"], d["phi"], d["v"], d["T"]
        rw = crossing(r, phi, 0.5 * vt)
        width = crossing(r, phi, 0.25 * vt) - crossing(r, phi, 0.75 * vt)
        rows.append({"step": s, "t": s * dt, "R_w": rw, "width_dr": width / dr, "v_max": float(np.abs(v).max()),
                     "T_max_over_Tn": float(T.max() / Tn), "T_min_over_Tn": float(T.min() / Tn),
                     "phi_center_over_vt": float(phi[0] / vt)})
        if s in draw:
            prof[s] = (r, phi, v, T)
    t = np.array([x["t"] for x in rows])
    rw = np.array([x["R_w"] for x in rows])
    xi_w = np.gradient(rw, t)
    gam_w = np.where(np.abs(xi_w) < 1, 1 / np.sqrt(np.clip(1 - xi_w ** 2, 1e-300, None)), np.nan)
    for x, a, g in zip(rows, xi_w, gam_w):
        x["xi_w"], x["gamma_w"] = float(a), float(g)
    res["nonfinite_values"] = nonfinite
    res["final"] = rows[-1]
    res["wall"] = rows

    with open(os.path.join(run, "analysis.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)

    # ------------------------------------------------------------------ figure
    fig, axs = plt.subplots(2, 3, figsize=(6.6, 4.1), constrained_layout=True)
    cmap = plt.get_cmap("Blues")
    t_draw = sorted(prof)
    tmin, tmax = t_draw[0] * dt, t_draw[-1] * dt
    norm = matplotlib.colors.Normalize(vmin=tmin, vmax=tmax)
    colour = lambda s: cmap(0.35 + 0.65 * (s * dt - tmin) / (tmax - tmin if tmax > tmin else 1))  # noqa: E731
    for s in t_draw:
        r, phi, v, T = prof[s]
        axs[0, 0].plot(r, phi / vt, color=colour(s), lw=0.8)
        axs[0, 1].plot(r, v / 1e-5, color=colour(s), lw=0.8)
        axs[0, 2].plot(r, (T / Tn - 1) / 1e-4, color=colour(s), lw=0.8)
    axs[0, 0].set_ylabel(r"$\phi/v_t$")
    axs[0, 1].set_ylabel(r"fluid velocity $v$  [$10^{-5}$]")
    axs[0, 2].set_ylabel(r"$T/T_n - 1$  [$10^{-4}$]")
    for ax in axs[0]:
        ax.set_xlabel(r"$r$  [GeV$^{-1}$]")
        ax.set_xlim(0, R)
    sm = matplotlib.cm.ScalarMappable(norm=norm, cmap=matplotlib.colors.LinearSegmentedColormap.from_list(
        "b", [cmap(0.35 + 0.65 * i / 255) for i in range(256)]))
    cb = fig.colorbar(sm, ax=axs[0, :], location="right", shrink=0.9, pad=0.01, aspect=25)
    cb.set_label(r"$t$  [GeV$^{-1}$]")
    cb.ax.tick_params(labelsize=6.5)

    ok = np.isfinite(rw)
    axs[1, 0].plot(t[ok], rw[ok], color=BLUE, lw=1.1)
    axs[1, 0].axhline(R, color=GREY, lw=0.6, ls=":")
    axs[1, 0].text(0.02 * t[-1], R, "lattice edge", va="bottom", ha="left", fontsize=6.5, color=GREY)
    axs[1, 0].set_ylim(0, 1.08 * R)
    axs[1, 0].set_ylabel(r"wall position $R_w$  [GeV$^{-1}$]")

    okg = np.isfinite(gam_w) & (t > 0)
    axs[1, 1].plot(t[okg], gam_w[okg], color=BLUE, lw=1.1)
    axs[1, 1].set_ylabel(r"wall Lorentz factor $\gamma_w$")
    axs[1, 1].set_ylim(bottom=0)
    axs[1, 1].text(0.04, 0.96, rf"$\xi_w$ = {xi_w[-1]:.5f} at the end", transform=axs[1, 1].transAxes,
                   ha="left", va="top", fontsize=6.5, color=INK)

    wd = np.array([x["width_dr"] for x in rows])
    okw = np.isfinite(wd) & okg
    axs[1, 2].plot(t[okw], wd[okw], color=BLUE, lw=1.1, label="wall width")
    if okw.any():
        last = np.where(okw)[0][-1]
        axs[1, 2].plot(t[okw], wd[last] * gam_w[last] / gam_w[okw], color=GREY, lw=0.8, ls="--",
                       label=r"$\propto 1/\gamma_w$")
    axs[1, 2].set_ylabel(r"wall width / $dr$")
    axs[1, 2].set_ylim(bottom=0)
    axs[1, 2].legend(frameon=False, loc="upper right")
    for ax in axs[1]:
        ax.set_xlabel(r"$t$  [GeV$^{-1}$]")
        ax.set_xlim(0, t[-1])
    for ax in axs.flat:
        style(ax)
    for ax, tag in zip(axs.flat, "abcdef"):
        ax.set_title(f"({tag})", loc="left", fontsize=7.5, color=INK)

    name = args.name or os.path.basename(run.rstrip(os.sep))
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(run, f"{name}.{ext}"), dpi=200)
    print(f"wrote {os.path.join(run, name)}.png/.pdf and analysis.json")

    # ------------------------------------------------------------------ text summary
    print(f"{len(steps)} snapshots, steps {steps[0]}..{steps[-1]}; non-finite values: {nonfinite}")
    if args.reference:
        rr = res["reference"]
        print(f"bit-identical to the reference over its {rr['shared_snapshots']} shared snapshots "
              f"(steps {rr['steps'][0]}..{rr['steps'][-1]}): {rr['bit_identical']}")
    f = rows[-1]
    print(f"end (t = {f['t']:.4g} GeV^-1): R_w = {f['R_w']:.5f} GeV^-1 = {f['R_w'] / R:.3f} R, xi_w = {f['xi_w']:.5f}, "
          f"gamma_w = {f['gamma_w']:.1f}, wall width = {f['width_dr']:.1f} dr; |v|max = {f['v_max']:.2e}, "
          f"T/Tn in [{f['T_min_over_Tn']:.6f}, {f['T_max_over_Tn']:.6f}]")
    for b in res["timing_blocks"]:
        print(f"  steps {b['from_step']:6d}-{b['to_step']:6d}: {b['seconds']:6.2f} s ({b['ms_per_step']:.3f} ms/step)")


if __name__ == "__main__":
    main()
