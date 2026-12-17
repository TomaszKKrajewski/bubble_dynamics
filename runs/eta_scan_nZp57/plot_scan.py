"""Figure of the eta scan (scan_eta.py): final fluid profiles of every run, grouped by solution type.

Only the final snapshot of each run is plotted (final.npz): fluid velocity v and temperature T/Tn
against xi = r/t, one column per solution type, colour = friction eta (log scale). The top-left
panel summarises the scan: wall velocity xi_w (slope of R_w(t) over the last 30% of the run) and
type against eta. Runs whose wall is thinner than 8 lattice spacings at the end (wall_resolved =
false) are drawn dashed / with open markers; runs that stopped at a non-finite value are marked x.

  python cuda/runs/eta_scan_nZp57/plot_scan.py [--eos consistent asis] [--scheme fct_redesign|upwind]

--scheme: the fluid step whose runs are plotted (scan_eta.SCHEMES; default fct_redesign). Reads
<scheme folder>/<eos>/ and writes eta_scan_<eos>.png / .pdf there: fct_redesign/ for the redesigned
flux-corrected transport, this folder for the upwind step of run.py (the runs before 12 Dec 2026).
"""
import argparse
import json
import math
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
TN = 1140.0
import scan_eta  # noqa: E402  (this folder: the fluid steps and their folders)

# reference palette (dataviz skill, palette.md): sequential blue ramp, steps 250 -> 700; chrome inks
RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
CMAP = LinearSegmentedColormap.from_list("blue_250_700", RAMP)
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
ORDER = ["runaway", "detonation", "hybrid", "deflagration", "unclear", "no wall"]
MARKERS = {"runaway": "^", "detonation": "o", "hybrid": "s", "deflagration": "D", "unclear": "P", "no wall": "P"}
TITLES = {"runaway": "runaway", "detonation": "detonations", "hybrid": "hybrids", "deflagration": "deflagrations",
          "unclear": "unclear", "no wall": "no wall"}

def reference(eos):
    """Reference values from the model's own equation of state (eos_reference.py): alpha_theta at Tn;
    the sound speed dp/de of each phase, which depends on the model, the phase and T; c_J from the
    nu model with the broken phase's sound speed at Tn (consistent EoS only: that formula assumes
    c_s^2 = 1/3 in the symmetric phase). The dashed line in the profile panels is c_s of the broken
    phase at Tn, where the rarefaction behind the wall ends."""
    import eos_reference  # this folder
    r = eos_reference.load(eos)
    cs_s, cs_b = math.sqrt(r["cs2_symmetric_Tn"]), math.sqrt(r["cs2_broken_Tn"])
    hot = eos_reference.cs(r, "broken", 2.3)
    if eos == "consistent":
        name = "consistent EoS (consistent_eos = 1)"
        cs_text = (f"$c_s$ = 1/$\\sqrt{{3}}$ in the symmetric phase;\n"
                   f"broken phase {cs_b:.3f} at $T_n$, {hot:.3f} at 2.3 $T_n$")
        cj = r["cJ_nu"]
        cj_text = f", $c_J$ = {cj:.4f} ($\\nu$ model; bag: {r['cJ_bag']:.4f})"
    else:
        name = "EoS of Cpotential.pyx (default): $e = 52p$"
        cs_text = f"$c_s$ = {cs_s:.3f} in the symmetric phase, {cs_b:.3f} in the broken phase at $T_n$"
        cj, cj_text = None, ""
    return {"alpha": r["alpha_theta"], "cJ": cj, "cs": cs_b, "cs_label": f"$c_s$ (broken, $T_n$) = {cs_b:.3f}",
            "eos": name + "\n" + cs_text, "cj_text": cj_text}


REF = {eos: None for eos in ("consistent", "asis")}   # filled by main() from eos_reference.py

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.labelcolor": INK, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})


def smooth(v, width=6):
    kernel = np.ones(width) / width
    return np.convolve(np.pad(v, width, mode="edge"), kernel, mode="same")[width:-width]


def style(ax):
    ax.grid(lw=0.4, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def load(scheme_dir, eos):
    with open(os.path.join(scheme_dir, eos, "summary.json"), encoding="utf-8") as fh:
        results = json.load(fh)
    for r in results:
        p = os.path.join(scheme_dir, eos, f"eta_{int(round(r['eta'])):05d}", "final.npz")
        r["final"] = p if os.path.exists(p) else None
    return results


def figure(eos, results, path, scheme_label):
    ref = REF[eos]
    ok = [r for r in results if r.get("type") != "failed"]
    failed = [r for r in results if r.get("type") == "failed"]
    kinds = [k for k in ORDER if any(r.get("type") == k for r in ok)]
    etas = [r["eta"] for r in results if r["eta"] > 0]
    norm = LogNorm(vmin=min(etas), vmax=max(etas))
    colour = lambda eta: CMAP(norm(eta)) if eta > 0 else INK2
    x_zero = min(etas) / 3          # where eta = 0 sits on the log axis
    xpos = lambda eta: eta if eta > 0 else x_zero
    ncol = max(3, len(kinds))
    fig = plt.figure(figsize=(3.4 * ncol, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(3, ncol, height_ratios=[1.05, 1.15, 1.15])

    # --- summary: xi_w against eta --------------------------------------------------------------
    ax = fig.add_subplot(gs[0, :2])
    style(ax)
    xis = [r["xi_w"] for r in ok if np.isfinite(r.get("xi_w", np.nan))]
    lo = max(0.0, min(xis) - 0.03) if xis else 0.0
    hi = min(1.02, max(max(xis), ref["cJ"] or 0) + 0.01) if xis else 1.02
    if ref["cs"] > lo:
        lo = min(lo, ref["cs"] - 0.03)
    for r in ok:
        if not np.isfinite(r.get("xi_w", np.nan)):
            continue
        filled = r.get("wall_resolved", True)
        c = colour(r["eta"])
        ax.scatter([xpos(r["eta"])], [min(r["xi_w"], hi - 0.002)], marker=MARKERS[r["type"]], s=34,
                   facecolors=c if filled else SURFACE, edgecolors=c if not filled else SURFACE,
                   linewidths=1.2 if not filled else 0.8, zorder=3)
    for r in failed:
        ax.scatter([xpos(r["eta"])], [lo + 0.004], marker="x", s=30, color=INK2, linewidths=1.0, zorder=3)
    if failed:
        xf = math.exp(np.mean([math.log(xpos(r["eta"])) for r in failed]))
        ax.annotate("failed\n(non-finite)", (xf, lo + 0.004), xytext=(0, 9), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7, color=INK2)
    if lo < ref["cs"] < hi:
        ax.axhline(ref["cs"], ls="--", lw=0.7, color=MUTED)
        ax.annotate(ref["cs_label"], (1.0, ref["cs"]), xycoords=("axes fraction", "data"), xytext=(2, 0),
                    textcoords="offset points", va="center", ha="left", color=INK2, fontsize=8)
    if ref["cJ"] and lo < ref["cJ"] < hi:
        ax.axhline(ref["cJ"], ls=":", lw=0.9, color=MUTED)
        ax.annotate(f"$c_J$ = {ref['cJ']:.4f}", (1.0, ref["cJ"]), xycoords=("axes fraction", "data"), xytext=(2, 0),
                    textcoords="offset points", va="center", ha="left", color=INK2, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(x_zero / 1.6, max(etas) * 1.6)
    ax.set_ylim(lo, hi)
    ticks = [x_zero] + [10.0**k for k in range(int(math.floor(math.log10(min(etas)))), int(math.log10(max(etas))) + 1)
                        if min(etas) <= 10.0**k <= max(etas)]
    ax.set_xticks(ticks)
    ax.set_xticklabels(["0"] + [f"$10^{{{int(round(math.log10(t)))}}}$" for t in ticks[1:]])
    ax.minorticks_off()
    ax.set_xlabel(r"friction $\eta$ [GeV]   (left: $\eta$ = 0)")
    ax.set_ylabel(r"wall velocity $\xi_w$")
    handles = [Line2D([], [], ls="", marker=MARKERS[k], color=INK2, ms=5, label=TITLES[k]) for k in kinds]
    handles.append(Line2D([], [], ls="", marker="o", mfc=SURFACE, mec=INK2, ms=5, label="wall < 8 lattice spacings"))
    if failed:
        handles.append(Line2D([], [], ls="", marker="x", color=INK2, ms=5, label="run failed"))
    ax.legend(handles=handles, loc="lower left", frameon=False, ncol=2)
    ax.set_title(r"wall velocity at the end of each run (slope of $R_w(t)$ over the last 30%)", loc="left", color=INK2)

    # --- colour bar and parameters ------------------------------------------------------------------
    cax = fig.add_subplot(gs[0, 2:])
    cax.axis("off")
    sm = plt.cm.ScalarMappable(norm=norm, cmap=CMAP)
    cb = fig.colorbar(sm, ax=cax, orientation="horizontal", fraction=0.22, aspect=22, location="top")
    cb.set_label(r"$\eta$ [GeV]  (line and marker colour; $\eta$ = 0: grey)")
    cb.outline.set_visible(False)
    txt = (f"$M_{{BL}}$ = 10 TeV, $g_{{BL}}$ = 0.3, $n_{{Z'}}$ = 57\n"
           f"$T_n$ = 1140 GeV, $S_3/T_n$ = 130.1\n"
           f"$\\alpha_\\theta$ = {ref['alpha']:.3f}" + ref["cj_text"] + "\n"
           f"{ref['eos']}\n"
           f"{len(results)} runs on the GPU (field_fluid_cuda), $N$ = 10 000,\n"
           f"$t_{{end}}$ = 0.1 GeV$^{{-1}}$; profiles: final snapshot only")
    cax.text(0.02, 0.02, txt, transform=cax.transAxes, va="bottom", ha="left", fontsize=8, color=INK2,
             linespacing=1.55)

    # --- final profiles, one column per type --------------------------------------------------------
    for j, k in enumerate(kinds):
        axv = fig.add_subplot(gs[1, j])
        axT = fig.add_subplot(gs[2, j], sharex=axv)
        for a in (axv, axT):
            style(a)
            a.axvline(ref["cs"], ls="--", lw=0.6, color=MUTED, zorder=1)
        axT.text(ref["cs"], 0.02, " " + ref["cs_label"], transform=axT.get_xaxis_transform(), fontsize=7,
                 color=INK2, va="bottom", ha="left")
        rs = sorted([r for r in ok if r.get("type") == k and r.get("final")], key=lambda r: r["eta"])
        for r in rs:
            with np.load(r["final"]) as z:
                xi, v, T = z["r"] / r["t_end"], smooth(z["v"]), smooth(z["T"]) / TN
            ls = "-" if r.get("wall_resolved", True) else (0, (4, 2))
            axv.plot(xi, v, lw=1.0, color=colour(r["eta"]), ls=ls, zorder=2)
            axT.plot(xi, T, lw=1.0, color=colour(r["eta"]), ls=ls, zorder=2)
        rng = f"{rs[0]['eta']:g} GeV" if len(rs) == 1 else f"{rs[0]['eta']:g} – {rs[-1]['eta']:g} GeV"
        axv.set_title(f"{TITLES[k]} ({len(rs)} run{'s' if len(rs) > 1 else ''}): $\\eta$ = {rng}", loc="left")
        axv.set_xlim(0, 1)
        axT.set_xlabel(r"$\xi = r/t$")
        if j == 0:
            axv.set_ylabel(r"fluid velocity $v$")
            axT.set_ylabel(r"temperature $T/T_n$")
        if any(not r.get("wall_resolved", True) for r in rs):
            axv.legend(handles=[Line2D([], [], ls=(0, (4, 2)), color=INK2, lw=1.0, label="wall < 8 lattice spacings")],
                       frameon=False, loc="upper left")
        if k == "hybrid" and axv.get_ylim()[0] < -0.05:
            axv.text(0.02, 0.97, "$\\xi < c_s$: inflow left over from a rarefaction\nat the centre early in the run "
                     "(decaying;\nnot part of the self-similar profile)", transform=axv.transAxes, va="top",
                     ha="left", fontsize=7, color=INK2, linespacing=1.3)
    fig.suptitle(r"Conformal B−L, $M$ = 10 TeV, $g_{B-L}$ = 0.3, $n_{Z'}$ = 57: final fluid profiles of the "
                 r"$\eta$ scan (6-cell running mean); " + scheme_label, x=0.005, ha="left", fontsize=10.5)
    fig.savefig(path + ".png", dpi=150)
    fig.savefig(path + ".pdf")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eos", nargs="*", default=["consistent", "asis"])
    ap.add_argument("--scheme", choices=sorted(scan_eta.SCHEMES), default=scan_eta.DEFAULT_SCHEME,
                    help=f"fluid step (default {scan_eta.DEFAULT_SCHEME})")
    args = ap.parse_args()
    root = scan_eta.results_dir(args.scheme)
    for eos in args.eos:
        if not os.path.exists(os.path.join(root, eos, "summary.json")):
            print("no runs in", os.path.join(root, eos))
            continue
        REF[eos] = reference(eos)
        figure(eos, load(root, eos), os.path.join(root, f"eta_scan_{eos}"), scan_eta.SCHEMES[args.scheme]["label"])
        print("wrote", os.path.join(root, f"eta_scan_{eos}.png"))


if __name__ == "__main__":
    main()
