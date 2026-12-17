"""Figure of the hysteresis test (hysteresis.py): wall speed against eta for runs from the critical bubble
(x1_t015) and for runs in which eta was changed during the run; v_w(t) and the temperature ahead of the
wall after the change.

  python cuda/runs/benchmark_g04_nZp80/plot_hysteresis.py [--out hysteresis_vw] [--scheme fct_redesign|upwind_centred]
Reads x1_t015/ and hysteresis/ of the scheme's folder and writes <out>.png and <out>.pdf there:
fct_redesign/ for the redesigned flux-corrected transport (the default), this folder for the upwind step
with centred fluxes of the runs before 12 Dec 2026 (bench.SCHEMES).
"""
import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402
from plot_scan import ACCENT, AXIS, GRID, INK, INK2, MUTED, SURFACE, style  # noqa: E402,F401

UP = ["#9cc3f2", "#6da7ec", "#3987e5", "#2a78d6", "#1c5cab", "#184f95", "#104281", "#0d366b"]     # blue
DOWN = ["#f0b48f", "#e9935f", "#de7436", "#c75a1f", "#a54717", "#833812", "#62290d", "#4a1f0a"]   # orange
REF = "#898781"
MARKERS = {"runaway": "^", "detonation": "o", "hybrid": "s", "deflagration": "D", "unclear": "P", "failed": "x"}


def load_dir(d):
    with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
        res = json.load(fh)
    run = {"res": res}
    tp = os.path.join(d, "track.json")
    if os.path.exists(tp):
        with open(tp, encoding="utf-8") as fh:
            tr = json.load(fh)
        rows = tr["snapshots"]
        run["t"] = np.array([m["t"] for m in rows])
        run["v"] = np.array([m.get("v_w", np.nan) for m in rows], dtype=float)
        run["Ta"] = np.array([m.get("T_ahead", np.nan) for m in rows], dtype=float)
        run["va"] = np.array([m.get("v_ahead", np.nan) for m in rows], dtype=float)
        run["eta_t"] = np.array([m.get("eta", res.get("eta", np.nan)) for m in rows], dtype=float)
    fp = os.path.join(d, "final.npz")
    if os.path.exists(fp):
        with np.load(fp) as z:
            run["final"] = {k: z[k] for k in ("r", "v", "T", "phi")}
            run["t_end"] = float(z["t"])
    return run


def load_all(sub, scheme_dir=HERE):
    """The runs in <scheme_dir>/<sub>/ (default: this folder, the upwind runs that docs/ reads)."""
    root = os.path.join(scheme_dir, sub)
    out = []
    if not os.path.isdir(root):
        return out
    for d in sorted(os.listdir(root)):
        if os.path.exists(os.path.join(root, d, "result.json")):
            r = load_dir(os.path.join(root, d))
            r["name"] = d
            out.append(r)
    return out


def shades(n, ramp):
    if n <= 1:
        return [ramp[len(ramp) // 2]]
    idx = np.linspace(1, len(ramp) - 1, n).round().astype(int)
    return [ramp[i] for i in idx]


def references(ax, labels=True, right=True):
    lines = [(bench.CJ_NU, f"$c_J$ = {bench.CJ_NU:.3f} ($\\nu$ model)", ":", MUTED),
             (bench.CJ_BAG, f"$c_J$ = {bench.CJ_BAG:.3f} (bag)", ":", MUTED),
             (bench.V_EQ, f"LTE hybrid of the collaborators, {bench.V_EQ}", (0, (6, 2)), ACCENT)]
    for y, lab, ls, c in lines:
        ax.axhline(y, color=c, lw=0.9, ls=ls, zorder=1)
        if labels:
            ax.annotate(lab, (1.0 if right else 0.0, y), xycoords=("axes fraction", "data"),
                        xytext=(3 if right else 4, 0), textcoords="offset points", va="center",
                        ha="left", fontsize=7.2, color=INK2)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", default="hysteresis_vw")
    ap.add_argument("--eta-max", type=float, default=2100)
    ap.add_argument("--scheme", choices=sorted(bench.SCHEMES), default=bench.DEFAULT_SCHEME,
                    help=f"fluid step (default {bench.DEFAULT_SCHEME})")
    a = ap.parse_args()
    root = bench.results_dir(a.scheme)

    scan = [r for r in load_all("x1_t015", root) if r["res"]["eta"] <= a.eta_max]
    hyst = load_all("hysteresis", root)
    up = sorted([r for r in hyst if r["res"].get("kind") == "jump" and r["res"]["eta1"] > r["res"]["eta0"]],
                key=lambda r: r["res"]["eta1"])
    down = sorted([r for r in hyst if r["res"].get("kind") == "jump" and r["res"]["eta1"] < r["res"]["eta0"]],
                  key=lambda r: -r["res"]["eta1"])
    ramps = [r for r in hyst if r["res"].get("kind") == "ramp"]

    fig = plt.figure(figsize=(12.0, 14.0), constrained_layout=True)
    gs = fig.add_gridspec(3, 2, height_ratios=[1.15, 1.0, 0.75])
    ax = fig.add_subplot(gs[0, :])
    style(ax)
    references(ax)
    # runs from the critical bubble
    for r in scan:
        res = r["res"]
        if "v_w_end" not in res:
            continue
        ax.scatter([res["eta"]], [res["v_w_end"]], marker=MARKERS.get(res["type"], "P"), s=22,
                   facecolors=REF, edgecolors=REF, linewidths=0.8, zorder=3)
    # ramps: v_w against the eta of the moment, from the first stair on
    for r in ramps:
        res = r["res"]
        upward = res["eta1"] > res["eta0"]
        held = r["t"][-1] - res["t_last_switch"] > 0.02     # ramp, then eta held: draw the held part only
        c = (UP if upward else DOWN)[7 if held else 4]
        ok = (r["t"] >= (res["t_last_switch"] if held else res["t_switch"])) & np.isfinite(r["v"])
        ax.plot(r["eta_t"][ok], r["v"][ok], color=c, lw=1.4 if not held else 1.1, zorder=4)
        k = np.flatnonzero(ok)
        if held and k.size:
            ax.scatter([r["eta_t"][k[-1]]], [r["v"][k[-1]]], marker=MARKERS.get(res.get("type"), "P"), s=46,
                       facecolors=SURFACE, edgecolors=c, linewidths=1.3, zorder=6)
        elif k.size > 8:
            for i in (k[len(k) // 3], k[2 * len(k) // 3]):
                ax.annotate("", xy=(r["eta_t"][i + 2], r["v"][i + 2]), xytext=(r["eta_t"][i], r["v"][i]),
                            arrowprops=dict(arrowstyle="-|>", color=c, lw=1.2), zorder=4)
    # jumps: end state at the new eta
    for fam, ramp in ((up, UP), (down, DOWN)):
        for r, c in zip(fam, shades(len(fam), ramp)):
            res = r["res"]
            if "v_w_end" not in res:
                continue
            ax.scatter([res["eta1"]], [res["v_w_end"]], marker=MARKERS.get(res.get("type"), "P"), s=62,
                       facecolors=c, edgecolors=SURFACE, linewidths=1.0, zorder=5)
    ax.set_xlim(-30, a.eta_max)
    ax.set_ylim(0.55, 1.01)
    ax.set_xlabel("$\\eta$ [GeV] (after the change; ramps: the $\\eta$ of the moment)")
    ax.set_ylabel("$v_w$ at the end (ramps: at the moment)")
    ax.set_title("Wall speed against $\\eta$: from the critical bubble and after a change of $\\eta$ during the run "
                 f"({bench.SCHEMES[a.scheme]['label']})")
    hd = [Line2D([], [], ls="", marker="o", mfc=REF, mec=REF, ms=5, label="from the critical bubble (x1, t = 0.15)"),
          Line2D([], [], ls="", marker="o", mfc=UP[4], mec=UP[4], label="$\\eta$ = 1000 (detonation) to t = 0.05, then $\\eta$"),
          Line2D([], [], ls="", marker="s", mfc=DOWN[4], mec=DOWN[4], label="$\\eta$ = 1200 (hybrid) to t = 0.05, then $\\eta$"),
          Line2D([], [], ls="", marker="o", mfc=INK2, mec=INK2, label="circle: detonation, square: hybrid (t = 0.2)")]
    seen = set()
    for r in ramps:
        res = r["res"]
        upward = res["eta1"] > res["eta0"]
        held = r["t"][-1] - res["t_last_switch"] > 0.02
        if (upward, held) in seen:
            continue
        seen.add((upward, held))
        rate = abs(res["eta1"] - res["eta0"]) / res["n_switches"]
        if held:
            hd.append(Line2D([], [], color=(UP if upward else DOWN)[7], lw=1.1, marker="o", mfc=SURFACE,
                             label="ramp stopped at 1225 or 1250, held to t = 0.25"))
        else:
            hd.append(Line2D([], [], color=(UP if upward else DOWN)[4], lw=1.4,
                             label=f"ramp {res['eta0']:g} → {res['eta1']:g}, {rate:g} GeV per 10$^{{-3}}$ GeV$^{{-1}}$"))
    ax.legend(handles=hd, loc="upper left", bbox_to_anchor=(0.0, 0.85), frameon=True, facecolor=SURFACE,
              edgecolor="none", framealpha=1.0)

    # v_w(t) and T ahead after the change
    for col, (fam, ramp, title) in enumerate(((up, UP, "from the detonation at $\\eta$ = 1000"),
                                             (down, DOWN, "from the hybrid at $\\eta$ = 1200"))):
        sub = gs[1, col].subgridspec(2, 1, height_ratios=[1.4, 1.0], hspace=0.05)
        a1 = fig.add_subplot(sub[0])
        a2 = fig.add_subplot(sub[1], sharex=a1)
        style(a1)
        style(a2)
        references(a1, labels=False)
        for r, c in zip(fam, shades(len(fam), ramp)):
            ok = np.isfinite(r["v"])
            lab = f"$\\eta$ → {r['res']['eta1']:g}"
            a1.plot(r["t"][ok], r["v"][ok], color=c, lw=1.2, label=lab)
            a2.plot(r["t"], r["Ta"], color=c, lw=1.2)
        for x in (a1, a2):
            x.axvline(0.05, color=INK2, lw=0.7, ls="--")
        a1.set_title(f"$v_w(t)$ {title}" if fam else f"(no runs) {title}")
        a1.set_ylabel("$v_w$")
        a2.set_ylabel("max $T/T_n$ ahead")
        a2.set_xlabel("t [GeV$^{-1}$]")
        a1.tick_params(labelbottom=False)
        a1.set_ylim(0.64, 1.0)
        a1.set_xlim(0, 0.2)
        a2.axhline(bench.TC / bench.TN, color=MUTED, lw=0.8, ls=":")
        a2.annotate("$T_c$", (1.0, bench.TC / bench.TN), xycoords=("axes fraction", "data"), xytext=(3, 0),
                    textcoords="offset points", va="center", fontsize=7.2, color=INK2)
        if fam:
            if col == 0:
                a1.legend(loc="lower right", bbox_to_anchor=(1.0, 0.26), frameon=False, ncol=3, fontsize=7)
            else:
                a1.legend(loc="center right", frameon=False, ncol=2, fontsize=7)
    # profiles at the end: v(xi), with the collaborators' LTE profile
    lte = None
    lte_dir = os.path.join(HERE, "lte_profile")
    if os.path.isdir(lte_dir):
        from plot_scan import lte_profile
        lte = lte_profile(lte_dir)
    for col, (fam, ramp, title) in enumerate(((up, UP, "after the jump from the detonation at $\\eta$ = 1000"),
                                             (down, DOWN, "after the jump from the hybrid at $\\eta$ = 1200"))):
        a3 = fig.add_subplot(gs[2, col])
        style(a3)
        for r, c in zip(fam, shades(len(fam), ramp)):
            if "final" not in r:
                continue
            f = r["final"]
            a3.plot(f["r"] / r["t_end"], f["v"], color=c, lw=1.1, label=f"$\\eta$ → {r['res']['eta1']:g}")
        if lte is not None and col == 1:
            a3.plot(lte[0], lte[1], color=ACCENT, lw=1.3, ls=(0, (6, 2)), label="LTE profile of the collaborators")
        a3.set_xlim(0.45, 1.0)
        a3.set_xlabel("$\\xi = r/t$ (t = 0.2)")
        a3.set_ylabel("fluid velocity v")
        a3.set_title(f"v($\\xi$) at the end, {title}")
        if fam:
            a3.legend(loc="center left", bbox_to_anchor=(0.0, 0.62), frameon=False, ncol=1 if col else 2, fontsize=7)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(root, f"{a.out}.{ext}"), dpi=150)
    print("wrote", os.path.join(root, a.out + ".png"))


if __name__ == "__main__":
    main()
