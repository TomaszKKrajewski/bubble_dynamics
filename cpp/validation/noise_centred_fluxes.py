"""Grid-scale noise inside the bubble on the verification set: original fluid step vs centred_fluxes = 1.

Reads two result folders of verify_cpp.py (default: runs/verify, made with the original step, and
runs/verify_centred_fluxes, made with --set centred_fluxes=1). Prints, per case, xi_w, the interior
noise at the end (verification/analyze.py: rms of v minus its 6-cell running mean in r < R_w/2) and
the sawtooth amplitude in the first 20 cells, for both. Plots the final raw v profiles and the
interior noise against time into <centred folder>/noise_comparison.png.

  python cpp/validation/verify_cpp.py --set centred_fluxes=1 --runs-dir cpp/validation/runs/verify_centred_fluxes
  python cpp/validation/noise_centred_fluxes.py [--original DIR] [--centred DIR] [--pdf PATH]
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VERIF = os.path.join(HERE, "..", "..", "verification")
sys.path.insert(0, VERIF)
from analyze import analyse_case, smooth  # noqa: E402

COLOUR = {"original": "#eb6834", "centred": "#2a78d6"}   # categorical slots 2 and 1 (dataviz palette)
LABEL = {"original": "original fluid step (run.py)", "centred": "centred_fluxes = 1"}
SURFACE, INK, INK2, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"


def noise_history(case_dir, trace):
    """Interior noise (rms of v - smooth(v) in r < R_w/2) at every snapshot."""
    files = glob.glob(os.path.join(case_dir, "benchmarks_data", "point_0", "profiles_step_new*.npz"))
    files.sort(key=lambda f: int(re.search(r"new(\d+)\.npz$", f).group(1)))
    out = []
    for f, Rw in zip(files, trace["R_w"]):
        with np.load(f) as z:
            r, v = z["r"], z["v"]
        inner = r < 0.5 * Rw if np.isfinite(Rw) else r < 0
        out.append(float(np.sqrt(np.mean((v - smooth(v))[inner] ** 2))) if inner.sum() > 6 else np.nan)
    return np.array(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--original", default=os.path.join(HERE, "runs", "verify"))
    ap.add_argument("--centred", default=os.path.join(HERE, "runs", "verify_centred_fluxes"))
    ap.add_argument("--pdf", help="also save the figure here (e.g. docs/figures/noise_centred.pdf)")
    args = ap.parse_args()
    with open(os.path.join(VERIF, "expected.json"), encoding="utf-8") as fh:
        expected = json.load(fh)
    names = list(expected["cases"])
    dirs = {"original": args.original, "centred": args.centred}
    data = {}
    print(f"{'case':18s} {'xi_w orig':>9s} {'centred':>8s} {'expected':>8s}   {'noise orig':>10s} {'centred':>9s} "
          f"{'ratio':>6s}   {'sawtooth orig':>13s} {'centred':>9s}")
    for name in names:
        row = {}
        for sc, d in dirs.items():
            res, tr = analyse_case(os.path.join(d, name), fit_from=expected["fit_from"])
            row[sc] = (res, tr, noise_history(os.path.join(d, name), tr))
        data[name] = row
        o, c = row["original"][0], row["centred"][0]
        print(f"{name:18s} {o['xi_w']:9.4f} {c['xi_w']:8.4f} {expected['cases'][name]['xi_w']:8.4f}   "
              f"{o['noise_rms']:10.2e} {c['noise_rms']:9.2e} {o['noise_rms'] / c['noise_rms']:6.0f}   "
              f"{o['sawtooth_r0']:13.2e} {c['sawtooth_r0']:9.2e}")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({
        "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "font.size": 8,
        "axes.titlesize": 8.5, "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})
    fig, axes = plt.subplots(2, len(names), figsize=(13.0, 5.6), constrained_layout=True)
    for j, name in enumerate(names):
        ax_v, ax_n = axes[0, j], axes[1, j]
        for sc in ("original", "centred"):
            res, tr, hist = data[name][sc]
            ax_v.plot(tr["xi"], tr["v"], color=COLOUR[sc], lw=0.8 if sc == "original" else 1.1,
                      zorder=2 if sc == "original" else 3)
            ax_n.plot(tr["t"], hist, color=COLOUR[sc], lw=1.3)
        for ax in (ax_v, ax_n):
            ax.grid(lw=0.4, color=GRID)
            ax.set_axisbelow(True)
            for side in ("top", "right"):
                ax.spines[side].set_visible(False)
        ax_v.set_xlim(0, 1)
        ax_v.set_title(f"{name.replace('_', ' ')}  ($\\eta/T_c$ = {expected['cases'][name]['eta_over_Tc']:g})",
                       loc="left")
        ax_v.set_xlabel(r"$\xi = r/t$ at $t$ = 20")
        ax_n.set_yscale("log")
        ax_n.set_xlabel("$t$")
    axes[0, 0].set_ylabel("fluid velocity $v$ (raw, every node)")
    axes[1, 0].set_ylabel("interior noise: rms of $v$ − 6-cell mean\nin $r < R_w/2$")
    handles = [Line2D([], [], color=COLOUR[sc], lw=1.3, label=LABEL[sc]) for sc in ("original", "centred")]
    axes[0, 1].legend(handles=handles, loc="upper left", frameon=False)
    fig.suptitle("Verification set (C++): grid-scale noise inside the bubble with the original fluid step and with "
                 "centred fluxes; $\\delta r$ = 0.02, $\\delta t$ = 0.002", x=0.005, ha="left", fontsize=10)
    path = os.path.join(args.centred, "noise_comparison.png")
    fig.savefig(path, dpi=150)
    print("wrote", path)
    if args.pdf:  # for a page-wide figure with its own caption: smaller canvas, no title
        fig._suptitle.set_visible(False)
        fig.set_size_inches(10.0, 4.6)
        fig.savefig(args.pdf, dpi=200)
        print("wrote", args.pdf)


if __name__ == "__main__":
    main()
