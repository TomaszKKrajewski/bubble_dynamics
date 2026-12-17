"""Figures of the eta scan of the second benchmark (scan.py): wall speed against eta, v_w(t), final profiles,
with the collaborator's LTE hybrid (alpha = 0.446, v_eq = 0.7408) for comparison.

  python cuda/runs/benchmark_g04_nZp80/plot_scan.py --tag x1_t015 [--extra x2_t010 ...] [--lte DIR]
      [--scheme fct_redesign|upwind_centred]
--lte: folder with 0.74076.csv (rarefaction) and 0.74076_bis.csv (shock wave). --scheme: the fluid step whose
runs are plotted (bench.SCHEMES; default fct_redesign). Reads <scheme folder>/<tag>/ and writes
<scheme folder>/vw_vs_eta_<tag>.png/.pdf: fct_redesign/ for the redesigned flux-corrected transport, this
folder for the upwind step with centred fluxes (the runs before 12 Dec 2026).
"""
import argparse
import json
import math
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402

RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("blue_250_700", RAMP)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ACCENT = "#eb6834"
MARKERS = {"runaway": "^", "detonation": "o", "hybrid": "s", "deflagration": "D", "unclear": "P", "failed": "x",
           "no wall": "P"}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"], "font.size": 8.5,
    "axes.titlesize": 9, "legend.fontsize": 7.5, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
    "xtick.color": INK2, "ytick.color": INK2, "axes.labelcolor": INK, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE})


def style(ax):
    ax.grid(lw=0.4, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def smooth(v, width=6):
    k = np.ones(width) / width
    return np.convolve(np.pad(v, width, mode="edge"), k, mode="same")[width:-width]


def load(scheme_dir, tag):
    root = os.path.join(scheme_dir, tag)
    runs = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "result.json")
        if not os.path.exists(p):
            continue
        with open(p, encoding="utf-8") as fh:
            res = json.load(fh)
        run = {"res": res, "dir": os.path.join(root, d)}
        tp = os.path.join(root, d, "track.json")
        if os.path.exists(tp):
            with open(tp, encoding="utf-8") as fh:
                rows = json.load(fh)["snapshots"]
            run["t"] = np.array([m["t"] for m in rows])
            run["R"] = np.array([m["R_w"] for m in rows])
            run["v"] = np.array([m["v_w"] for m in rows])
        fp = os.path.join(root, d, "final.npz")
        if os.path.exists(fp):
            with np.load(fp) as z:
                run["final"] = {k: z[k] for k in z.files}
        runs.append(run)
    runs.sort(key=lambda r: r["res"]["eta"])
    return runs


def lte_profile(folder):
    rf = np.genfromtxt(os.path.join(folder, "0.74076.csv"), delimiter=",", names=True)
    sh = np.genfromtxt(os.path.join(folder, "0.74076_bis.csv"), delimiter=",", names=True)
    o = np.argsort(sh["xi_bis"])
    xi = np.concatenate([[0.0], rf["xi"], sh["xi_bis"][o], [sh["xi_bis"][o][-1] + 1e-9, 1.0]])
    v = np.concatenate([[0.0], rf["v"], sh["v_bis"][o], [0.0, 0.0]])
    return xi, v


def figure(scheme, tag, extra, lte_dir, path):
    root = bench.results_dir(scheme)
    runs = load(root, tag)
    extras = {t: load(root, t) for t in extra}
    etas = [r["res"]["eta"] for r in runs if r["res"]["eta"] > 0]
    norm = LogNorm(vmin=min(etas), vmax=max(etas))
    colour = lambda eta: CMAP(norm(eta)) if eta > 0 else INK2   # noqa: E731
    x0 = min(etas) / 4
    xpos = lambda eta: eta if eta > 0 else x0                   # noqa: E731
    fig = plt.figure(figsize=(12.0, 12.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.0, 1.0, 1.0])
    ax = fig.add_subplot(gs[0, :])
    style(ax)
    for r in runs:
        res = r["res"]
        if res.get("type") == "failed" or "v_w_end" not in res:
            ax.scatter([xpos(res["eta"])], [res.get("v_w_end", 0.02)], marker="x", color=INK2, s=34, zorder=3)
            continue
        settled = abs(res.get("drift_last20", 0)) < 2e-3
        c = colour(res["eta"])
        ax.scatter([xpos(res["eta"])], [res["v_w_end"]], marker=MARKERS.get(res["type"], "P"), s=44,
                   facecolors=c if settled else SURFACE, edgecolors=c, linewidths=1.2, zorder=3)
    for t, rr in extras.items():
        for r in rr:
            res = r["res"]
            if "v_w_end" in res:
                ax.scatter([xpos(res["eta"])], [res["v_w_end"]], marker=MARKERS.get(res["type"], "P"), s=110,
                           facecolors="none", edgecolors=ACCENT, linewidths=1.1, zorder=4)
    lines = [(bench.CJ_NU, f"$c_J$ = {bench.CJ_NU:.3f} ($\\nu$ model; bag {bench.CJ_BAG:.3f})", ":"),
             (bench.V_EQ, f"LTE hybrid of the collaborator, $v_{{eq}}$ = {bench.V_EQ}", (0, (6, 2))),
             (bench.CS_SYM, "$c_s$ symmetric phase = 1/$\\sqrt{3}$", "--"),
             (bench.CS_BROKEN[1.0], f"$c_s$ broken phase at $T_n$ = {bench.CS_BROKEN[1.0]:.3f}", (0, (1, 1.5)))]
    for (y, lab, ls), dy in zip(lines, (0, 0, 4, -4)):   # the two sound speeds are close: labels apart
        ax.axhline(y, color=MUTED if "LTE" not in lab else ACCENT, lw=0.9, ls=ls, zorder=1)
        ax.annotate(lab, (1.0, y), xycoords=("axes fraction", "data"), xytext=(3, dy), textcoords="offset points",
                    va="center", fontsize=7.5, color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(x0 / 1.8, max(etas) * 1.8)
    ticks = [x0] + [10.0**k for k in range(int(math.floor(math.log10(min(etas)))), int(math.log10(max(etas))) + 1)
                    if min(etas) <= 10.0**k <= max(etas)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"$10^{{{int(round(math.log10(t)))}}}$" for t in ticks[1:]])
    ax.minorticks_off()
    ax.set_ylim(0, 1.03)
    ax.set_xlabel(r"friction $\eta$ [GeV]   (left: $\eta$ = 0, local thermal equilibrium)")
    ax.set_ylabel("wall speed $v_w$ at the end of the run")
    kinds = sorted({r["res"].get("type") for r in runs if r["res"].get("type")})
    handles = [Line2D([], [], ls="", marker=MARKERS.get(k, "P"), color=INK2, ms=5,
                      label=k if k != "failed" else "failed (non-finite value; last v_w)") for k in kinds]
    handles.append(Line2D([], [], ls="", marker="o", mfc=SURFACE, mec=INK2, ms=5, label="not settled (drift > 2e-3)"))
    if extras:
        handles.append(Line2D([], [], ls="", marker="o", mfc="none", mec=ACCENT, ms=8,
                              label="dr, dt halved (" + ", ".join(extras) + "), ring around the x1 point"))
    ax.legend(handles=handles, loc="lower left", frameon=False, ncol=1)
    ax.set_title(f"wall speed against friction ({tag}, run length t = {runs[0]['res']['t_end']:g} GeV$^{{-1}}$)",
                 loc="left", color=INK2)
    # the gap: speeds between the fastest hybrid / deflagration and the slowest detonation
    ok = [r["res"] for r in runs if r["res"].get("type") not in ("failed", None) and "v_w_end" in r["res"]]
    slow = [x["v_w_end"] for x in ok if x["type"] in ("hybrid", "deflagration")]
    fast = [x["v_w_end"] for x in ok if x["type"] in ("detonation", "runaway")]
    gap = (max(slow), min(fast)) if slow and fast else None
    if gap:
        ax.axhspan(*gap, color="#efeee8", zorder=0, lw=0)
        ax.annotate(f"no {tag.split('_')[0]} run ends with $v_w$ between {gap[0]:.3f} and {gap[1]:.3f}",
                    (0.03, 0.5 * (gap[0] + gap[1])),
                    xycoords=("axes fraction", "data"), va="center", fontsize=7.5, color=INK2)
    # zoom on the jump, linear eta
    near = [r for r in runs if 900 <= r["res"]["eta"] <= 1250 and "v_w_end" in r["res"]]
    if near:
        axi = ax.inset_axes([0.42, 0.12, 0.26, 0.31])
        style(axi)
        if gap:
            axi.axhspan(*gap, color="#efeee8", zorder=0, lw=0)
        for r in near:
            res = r["res"]
            c = colour(res["eta"])
            axi.scatter([res["eta"]], [res["v_w_end"]], marker=MARKERS.get(res["type"], "P"), s=30, facecolors=c,
                        edgecolors=c, zorder=3)
        for t, rr in extras.items():
            for r in rr:
                res = r["res"]
                if 900 <= res["eta"] <= 1250 and "v_w_end" in res:
                    axi.scatter([res["eta"]], [res["v_w_end"]], marker=MARKERS.get(res["type"], "P"), s=80,
                                facecolors="none", edgecolors=ACCENT, linewidths=1.1, zorder=4)
        for y, ls, col in ((bench.CJ_NU, ":", MUTED), (bench.CJ_BAG, ":", MUTED), (bench.V_EQ, (0, (6, 2)), ACCENT)):
            axi.axhline(y, color=col, lw=0.8, ls=ls, zorder=1)
        axi.annotate("$c_J$ ($\\nu$, bag)", (1.0, 0.5 * (bench.CJ_NU + bench.CJ_BAG)), xycoords=("axes fraction", "data"),
                     xytext=(2, 0), textcoords="offset points", va="center", fontsize=7, color=INK2)
        axi.annotate("$v_{eq}$", (1.0, bench.V_EQ), xycoords=("axes fraction", "data"), xytext=(2, 0),
                     textcoords="offset points", va="center", fontsize=7, color=INK2)
        e_near = [r["res"]["eta"] for r in near]
        axi.set_xlim(min(e_near) - 15, max(e_near) + 20)
        axi.set_ylim(0.70, 0.95)
        axi.tick_params(labelsize=7)
        axi.set_title(r"zoom on the jump ($\eta$ [GeV], linear)", fontsize=7.5, loc="left", color=INK2)
    # --- v_w(t)
    axv = fig.add_subplot(gs[1, 0])
    style(axv)
    for r in runs:
        if "t" in r:
            axv.plot(r["t"], r["v"], color=colour(r["res"]["eta"]), lw=1.0)
    axv.axhline(bench.V_EQ, color=ACCENT, lw=0.9, ls=(0, (6, 2)))
    axv.axhline(bench.CJ_NU, color=MUTED, lw=0.8, ls=":")
    axv.set_xlabel(r"$t$ [GeV$^{-1}$]")
    axv.set_ylabel("$v_w = dR_w/dt$")
    axv.set_ylim(0, 1.02)
    axv.set_title("wall speed against time (colour: $\\eta$, grey: $\\eta$ = 0)", loc="left", color=INK2)
    # --- final profiles
    axp = fig.add_subplot(gs[1, 1])
    style(axp)
    for r in runs:
        if "final" not in r or "R_w_end" not in r["res"]:
            continue
        f = r["final"]
        xi = f["r"] * r["res"]["xi_w"] / r["res"]["R_w_end"]
        axp.plot(xi, smooth(f["v"]), color=colour(r["res"]["eta"]), lw=1.0)
    if lte_dir:
        xl, vl = lte_profile(lte_dir)
        axp.plot(xl, vl, color=ACCENT, lw=1.4, ls=(0, (6, 2)), label="LTE hybrid ($v_{eq}$ = 0.7408)")
        axp.legend(loc="upper left", frameon=False)
    axp.set_xlim(0, 1.0)
    axp.set_xlabel(r"$\xi = r\,\xi_w/R_w$ (final snapshot)")
    axp.set_ylabel("fluid velocity $v$ (6-cell mean)")
    axp.set_title("final fluid profiles", loc="left", color=INK2)
    # --- eta = 0: the wall outruns its compression wave (early snapshots of the pilot run)
    axe = fig.add_subplot(gs[2, 0])
    style(axe)
    early = os.path.join(root, "early_eta0_x1.npz")   # from a pilot run of this fluid step, if there is one
    have_early = os.path.exists(early)
    if not have_early:
        axe.text(0.5, 0.5, "no early snapshots of $\\eta$ = 0 for this fluid step\n(early_eta0_x1.npz in its folder)",
                 transform=axe.transAxes, ha="center", va="center", fontsize=8, color=INK2)
    if have_early:
        with np.load(early) as z:
            tnorm = plt.Normalize(0, z["t"].max())
            for k, t in enumerate(z["t"]):
                if k in (0, 1, 3, 7):
                    xi = z["r"] / t
                    vs = smooth(z["v"][k])
                    axe.plot(xi, vs, color=CMAP(tnorm(t)), lw=1.0,
                             label=f"$t$ = {t:.4f}: $R_w/t$ = {z['R_w'][k] / t:.2f}")
                    xw = z["R_w"][k] / t                      # wall (phi = v_t/2) on this curve
                    axe.scatter([xw], [np.interp(xw, xi, vs) + 0.012], marker="v", s=22, color=CMAP(tnorm(t)),
                                zorder=4)
            axe.scatter([], [], marker="v", s=22, color=INK2, label=r"wall position ($\phi = v_t/2$)")
    if lte_dir:
        axe.plot(xl, vl, color=ACCENT, lw=1.4, ls=(0, (6, 2)), label="LTE hybrid")
    axe.set_xlim(0, 1.0)
    axe.set_xlabel(r"$\xi = r/t$")
    axe.set_ylabel("fluid velocity $v$")
    axe.legend(loc="upper left", frameon=False, fontsize=7)
    if have_early:  # what the pilot run of the upwind step showed
        axe.set_title("$\\eta$ = 0, early times: the wall passes $v_{eq}$ at $t$ ≈ 0.003 without a shock wave ahead\n"
                      "(ahead, $\\phi < 0.01\\,v_t$: $v$ ≤ 0.003, $T$ ≤ 1.002 $T_n$; LTE hybrid: $v$ = 0.59, $T$ = 1.44 $T_n$)",
                      loc="left", color=INK2)
    else:
        axe.set_title("$\\eta$ = 0, early times", loc="left", color=INK2)
    # --- final temperature profiles, with T_c and the LTE temperature ahead of the wall
    axT = fig.add_subplot(gs[2, 1])
    style(axT)
    for r in runs:
        if "final" not in r or "R_w_end" not in r["res"]:
            continue
        f = r["final"]
        xi = f["r"] * r["res"]["xi_w"] / r["res"]["R_w_end"]
        axT.plot(xi, smooth(f["T"]) / bench.TN, color=colour(r["res"]["eta"]), lw=1.0)
    axT.axhline(bench.TC / bench.TN, color=MUTED, lw=0.9, ls="--")
    axT.annotate(f"$T_c$ = {bench.TC / bench.TN:.3f} $T_n$", (0.99, bench.TC / bench.TN), xycoords=("axes fraction", "data"),
                 xytext=(0, 3), textcoords="offset points", fontsize=7.5, color=INK2, ha="right")
    if lte_dir:
        sh = np.genfromtxt(os.path.join(lte_dir, "0.74076_bis.csv"), delimiter=",", names=True)
        axT.plot(sh["xi_bis"], sh["w_bis"] ** 0.25, color=ACCENT, lw=1.4, ls=(0, (6, 2)),
                 label="LTE hybrid ahead of the wall, $T = (w/w_n)^{1/4} T_n$")
        axT.legend(loc="upper left", bbox_to_anchor=(0.0, 0.92), frameon=False, fontsize=7)
    axT.set_xlim(0, 1.0)
    axT.set_xlabel(r"$\xi = r\,\xi_w/R_w$ (final snapshot)")
    axT.set_ylabel(r"temperature $T/T_n$ (6-cell mean)")
    axT.set_title("final temperature profiles", loc="left", color=INK2)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    cb = fig.colorbar(sm, ax=[axv, axp], location="bottom", shrink=0.5, aspect=40, pad=0.02)
    cb.set_label(r"$\eta$ [GeV]")
    cb.outline.set_visible(False)
    fig.suptitle(r"Conformal B−L, $M$ = 10 TeV, $g_{B-L}$ = 0.4, $n_{Z'}$ = 80, $T_n$ = 2175.7 GeV "
                 f"($\\alpha_\\theta$ = {bench.ALPHA}, $T_c$ = {bench.TC / bench.TN:.3f} $T_n$); consistent EoS, "
                 f"{bench.SCHEMES[scheme]['label']}", x=0.005, ha="left", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=140)
    plt.close(fig)
    print("wrote", path + ".png")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--extra", nargs="*", default=[])
    ap.add_argument("--lte", default=None)
    ap.add_argument("--scheme", choices=sorted(bench.SCHEMES), default=bench.DEFAULT_SCHEME,
                    help=f"fluid step (default {bench.DEFAULT_SCHEME})")
    a = ap.parse_args()
    figure(a.scheme, a.tag, a.extra, a.lte, os.path.join(bench.results_dir(a.scheme), f"vw_vs_eta_{a.tag}"))


if __name__ == "__main__":
    main()
