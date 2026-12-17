"""Figures of the early bubble growth (run_growth.py): eta = 0, 2000, 4000 GeV.

  growth_spacetime   fluid velocity v and temperature T/Tn over the (r, t) plane, wall trajectory on top
  growth_early       phi, v and T/Tn against r every 2e-3 GeV^-1 while the wall accelerates
  growth_selfsimilar v and T/Tn against xi = r/t at later times, with the t = 0.1 profile of the
                     production-lattice eta scan for comparison
  growth_wall        wall radius, speed, gamma*v and width on the three lattices (x8 solid, x2 dashed,
                     production x1 dotted)
  growth_numerics    grid-scale oscillation ahead of the wall with the original fluid step and with
                     centred fluxes, and the coldest point, on the three lattices

  python cuda/runs/growth_dense_nZp57/plot_growth.py [--main x8] [--scheme fct_redesign|centred|original]
All figures but growth_numerics use the runs of --scheme (default fct_redesign, the redesigned
flux-corrected transport; centred and original are the upwind steps of the runs before 12 Dec 2026).
growth_numerics compares the two upwind steps and is made with --scheme centred or original.
Writes <name>.png / .pdf into fct_redesign/ for fct_redesign and into this folder for the upwind steps
(with a suffix _original for original), adding _<lattice> for another --main than x8. The eta scan the
figures compare with is ../eta_scan_nZp57/fct_redesign/consistent for fct_redesign and
../eta_scan_nZp57/consistent (upwind step of run.py) for the upwind steps; drawn where it has the run.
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SCAN = os.path.join(HERE, "..", "eta_scan_nZp57", "consistent")   # the eta scan of --scheme, set in main
SCAN_STEP = "original fluid step"                                  # its fluid step, set in main
ETAS = [0, 2000, 4000]
TN = 1140.0
sys.path.insert(0, os.path.join(HERE, "..", "eta_scan_nZp57"))
import eos_reference  # noqa: E402  (sound speeds, alpha, c_J from the model's own equation of state)
EOS = eos_reference.load("consistent")
CS = math.sqrt(EOS["cs2_broken_Tn"])   # sound speed of the broken phase at Tn, 0.575 (symmetric phase: 1/sqrt(3))
CJ = EOS["cJ_nu"]                      # Jouguet velocity (nu model with that sound speed), 0.983

# reference palette (dataviz skill, palette.md): sequential blue ramp 250 -> 700, blue <-> red
# diverging pair around the neutral grey, chrome inks
RAMP = ["#86b6ef", "#6da7ec", "#5598e7", "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281", "#0d366b"]
TIME_CMAP = LinearSegmentedColormap.from_list("blue_250_700", RAMP)
DIVERGING = LinearSegmentedColormap.from_list(
    "blue_grey_red", ["#0d366b", "#256abf", "#6da7ec", "#cde2fb", "#f0efec", "#f9d3cf", "#f08c86", "#e34948", "#a32a2a"])
ETA_COLOUR = {0: "#6da7ec", 2000: "#256abf", 4000: "#0d366b"}
SURFACE, INK, INK2, MUTED, GRID, AXIS = "#fcfcfb", "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
LATTICE_LABEL = {"x1": r"$dr = 10^{-5}$ GeV$^{-1}$ (production)",
                 "x2": r"$dr = 5\times10^{-6}$ GeV$^{-1}$ (2$\times$ denser)",
                 "x8": r"$dr = 1.25\times10^{-6}$ GeV$^{-1}$ (8$\times$ denser)"}
LATTICE_STYLE = {"x1": (0, (1, 1.4)), "x2": (0, (4, 2)), "x8": "-"}
LATTICE_WIDTH = {"x1": 1.3, "x2": 1.0, "x8": 1.4}
SCHEME_DIR = {"fct_redesign": "fct_redesign", "centred": "centred_fluxes", "original": "original_scheme"}
SCHEME_LABEL = {"fct_redesign": "redesigned flux-corrected transport", "centred": "fluid step with centred fluxes",
                "original": "original fluid step (run.py)"}
# the eta scan each scheme's figures compare with (folder in ../eta_scan_nZp57, its fluid step)
SCHEME_SCAN = {"fct_redesign": (os.path.join("fct_redesign", "consistent"), "redesigned flux-corrected transport"),
               "centred": ("consistent", "original fluid step"), "original": ("consistent", "original fluid step")}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Segoe UI", "DejaVu Sans", "Arial"],
    "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "xtick.color": INK2, "ytick.color": INK2,
    "xtick.major.width": 0.5, "ytick.major.width": 0.5, "axes.labelcolor": INK, "text.color": INK,
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
})
HEADER = r"Conformal B−L, $M$ = 10 TeV, $g_{B-L}$ = 0.3, $n_{Z'}$ = 57, $T_n$ = 1140 GeV, consistent EoS"
SCHEME_NOTE = ""   # "; <fluid step>", set in main for the figures of one scheme


def style(ax, grid=True):
    if grid:
        ax.grid(lw=0.4, color=GRID)
        ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def smooth(v, width=6):
    kernel = np.ones(width) / width
    return np.convolve(np.pad(v, width, mode="edge"), kernel, mode="same")[width:-width]


def load(scheme, lattice, eta):
    d = os.path.join(HERE, SCHEME_DIR[scheme], lattice, f"eta_{eta:05d}")
    if not os.path.exists(os.path.join(d, "result.json")):
        return None
    with open(os.path.join(d, "track.json"), encoding="utf-8") as fh:
        track = json.load(fh)
    with open(os.path.join(d, "result.json"), encoding="utf-8") as fh:
        res = json.load(fh)
    rows = track["snapshots"]
    w = {k: np.array([m[k] for m in rows], dtype=float) for k in rows[0] if k != "finite"}
    w["dr"] = track["dr"]
    return {"track": w, "res": res, "st": dict(np.load(os.path.join(d, "spacetime.npz"))),
            "prof": dict(np.load(os.path.join(d, "profiles.npz"))), "dir": d}


def gamma_v(v):
    v = np.asarray(v, dtype=float)
    out = np.full_like(v, np.nan)
    ok = np.isfinite(v) & (np.abs(v) < 1)
    out[ok] = v[ok] / np.sqrt(1 - v[ok] ** 2)
    return out


def resolved(track, min_cells=8):
    """Wall at least min_cells lattice spacings wide (phi from 3/4 to 1/4 of v_t), or not formed yet."""
    W = track["width_dr"]
    return ~np.isfinite(W) | (W >= min_cells)


def eta_label(eta):
    return r"$\eta$ = 0" if eta == 0 else rf"$\eta$ = {eta:g} GeV"


# ------------------------------------------------------------------------------------------------
def fig_spacetime(runs, lattice, path, r_max=0.052, t_max=None, what="whole run"):
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 7.6), constrained_layout=True, sharex=True, sharey=True)
    norm_v = TwoSlopeNorm(vmin=-1.0, vcenter=0.0, vmax=1.0)
    norm_T = TwoSlopeNorm(vmin=0.0, vcenter=1.0, vmax=2.4)
    for j, eta in enumerate(ETAS):
        run = runs[eta]
        st, tr = run["st"], run["track"]
        t, r = st["t"], st["r"]
        tm = t[-1] if t_max is None else t_max
        dr_bin = r[1] - r[0]
        extent = [r[0] - dr_bin / 2, r[-1] + dr_bin / 2, t[0], t[-1]]
        for i, (key, norm, cmap) in enumerate((("v", norm_v, DIVERGING), ("T", norm_T, DIVERGING))):
            ax = axes[i, j]
            style(ax, grid=False)
            im = ax.imshow(st[key], origin="lower", aspect="auto", extent=extent, cmap=cmap, norm=norm,
                           interpolation="nearest" if t_max is None else "bilinear", rasterized=True)
            ok = np.isfinite(tr["R_w"])
            ax.plot(tr["R_w"][ok], tr["t"][ok], color=INK, lw=0.9)
            ax.plot([0, tm], [0, tm], color=INK2, lw=0.6, ls=(0, (1, 2)))
            ax.set_xlim(0, r_max)
            ax.set_ylim(0, tm)
            ax.set_aspect("equal")
            if i == 0:
                ax.set_title(eta_label(eta), loc="left")
            if i == 1:
                ax.set_xlabel(r"$r$ [GeV$^{-1}$]")
            if j == 0:
                ax.set_ylabel(r"$t$ [GeV$^{-1}$]")
            if i == 0 and j == 0:
                ta = 0.7 * tm
                ax.annotate("wall ($\\phi = v_t/2$)", xy=(np.interp(ta, tr["t"][ok], tr["R_w"][ok]), ta),
                            xytext=(-62, 14), textcoords="offset points", fontsize=7.5, color=INK,
                            arrowprops=dict(arrowstyle="-", lw=0.5, color=INK))
                ax.annotate("light cone $r = t$", xy=(0.55 * min(tm, r_max), 0.55 * min(tm, r_max)), xytext=(8, -14),
                            textcoords="offset points", fontsize=7, color=INK2, ha="left")
            if j == 2:
                cb = fig.colorbar(im, ax=axes[i, :], shrink=0.92, pad=0.01, aspect=30)
                cb.outline.set_visible(False)
                cb.set_label("fluid velocity $v$  (red: outward)" if key == "v" else r"temperature $T/T_n$")
    binw = runs[ETAS[0]]["st"]["r"][1] - runs[ETAS[0]]["st"]["r"][0]
    fig.suptitle(f"How the bubbles grow ({what}): fluid velocity and temperature over $(r, t)$, {LATTICE_LABEL[lattice]}"
                 f"\n{HEADER}{SCHEME_NOTE}; radial bins of {binw:.0e} GeV$^{{-1}}$, snapshots every 2.5e-4 GeV$^{{-1}}$",
                 x=0.005, ha="left", fontsize=10)
    save(fig, path)


def fig_early(runs, lattice, path, t_end=0.02, dt_curve=0.002):
    fig, axes = plt.subplots(3, 3, figsize=(11.0, 8.4), constrained_layout=True, sharex="col")
    times = np.arange(0.0, t_end + 1e-12, dt_curve)
    tnorm = BoundaryNorm(np.append(times - dt_curve / 2, times[-1] + dt_curve / 2), TIME_CMAP.N)
    for j, eta in enumerate(ETAS):
        st, tr = runs[eta]["st"], runs[eta]["track"]
        t_st, r = st["t"], st["r"]
        r_max = 0.0
        for tk in times:
            k = int(np.argmin(np.abs(t_st - tk)))
            first = tk == 0
            c = INK2 if first else TIME_CMAP(tnorm(t_st[k]))
            ls = (0, (3, 2)) if first else "-"
            for i, key in enumerate(("phi", "v", "T")):
                axes[i, j].plot(r, st[key][k], color=c, lw=0.9 if not first else 0.8, ls=ls, zorder=3 if first else 2)
            pert = np.nonzero((np.abs(st["v"][k]) > 1e-4) | (np.abs(st["T"][k] - 1) > 1e-4) | (st["phi"][k] > 0.05))[0]
            if pert.size:
                r_max = max(r_max, r[pert[-1]])
        for i in range(3):
            style(axes[i, j])
            axes[i, j].set_xlim(0, min(1.08 * r_max, r[-1]))
        axes[1, j].axhline(0, color=AXIS, lw=0.6, zorder=1)
        axes[2, j].axhline(1, color=AXIS, lw=0.6, zorder=1)
        # wall speed reached at the last curve, for orientation
        vw = wall_speed(tr)
        ok = np.isfinite(vw)
        vw_end = np.interp(t_end, tr["t"][ok], vw[ok])
        axes[0, j].set_title(eta_label(eta) + f"   (wall speed {vw_end:.2f} at $t$ = {t_end:g})", loc="left")
        axes[2, j].set_xlabel(r"$r$ [GeV$^{-1}$]")
    axes[0, 0].set_ylabel(r"field $\phi/v_t$")
    axes[1, 0].set_ylabel(r"fluid velocity $v$")
    axes[2, 0].set_ylabel(r"temperature $T/T_n$")
    sm = plt.cm.ScalarMappable(norm=tnorm, cmap=TIME_CMAP)
    cb = fig.colorbar(sm, ax=axes, shrink=0.6, pad=0.01, aspect=34, ticks=times[1::2])
    cb.set_label(r"$t$ [GeV$^{-1}$]  (dashed grey: $t$ = 0, the critical bubble)")
    cb.outline.set_visible(False)
    binw = runs[ETAS[0]]["st"]["r"][1] - runs[ETAS[0]]["st"]["r"][0]
    fig.suptitle(f"Early growth: profiles every {dt_curve:g} GeV$^{{-1}}$ up to $t$ = {t_end:g} GeV$^{{-1}}$, "
                 f"{LATTICE_LABEL[lattice]}\n{HEADER}{SCHEME_NOTE}; radial bins of {binw:.0e} GeV$^{{-1}}$",
                 x=0.005, ha="left", fontsize=10)
    save(fig, path)


def fig_selfsimilar(runs, lattice, path, times=(0.01, 0.015, 0.02, 0.03, 0.04, 0.05)):
    fig, axes = plt.subplots(2, 3, figsize=(11.0, 6.2), constrained_layout=True, sharex=True)
    tnorm = plt.Normalize(vmin=0.0, vmax=max(times))
    for j, eta in enumerate(ETAS):
        prof = runs[eta]["prof"]
        for tk in times:
            k = int(np.argmin(np.abs(prof["t"] - tk)))
            xi = prof["r"] / prof["t"][k]
            c = TIME_CMAP(tnorm(prof["t"][k]))
            axes[0, j].plot(xi, smooth(prof["v"][k]), color=c, lw=0.9)
            axes[1, j].plot(xi, smooth(prof["T"][k]), color=c, lw=0.9)
        ref = os.path.join(SCAN, f"eta_{eta:05d}", "final.npz")
        if os.path.exists(ref):
            with np.load(ref) as z:
                t_ref = float(json.load(open(os.path.join(SCAN, f"eta_{eta:05d}", "result.json")))["t_end"])
                xi = z["r"] / t_ref
                axes[0, j].plot(xi, smooth(z["v"]), color=INK, lw=0.8, ls=(0, (4, 2)), zorder=4)
                axes[1, j].plot(xi, smooth(z["T"]) / TN, color=INK, lw=0.8, ls=(0, (4, 2)), zorder=4)
        for i in range(2):
            style(axes[i, j])
            axes[i, j].axvline(CS, ls="--", lw=0.6, color=MUTED, zorder=1)
            axes[i, j].axvline(CJ, ls=":", lw=0.8, color=MUTED, zorder=1)
            axes[i, j].set_xlim(0, 1.04)
        axes[0, j].set_title(eta_label(eta), loc="left")
        axes[1, j].set_xlabel(r"$\xi = r/t$")
        axes[0, j].text(CS, 1.0, " $c_s$ (broken, $T_n$)", transform=axes[0, j].get_xaxis_transform(), fontsize=7,
                        color=INK2, va="top")
        axes[0, j].text(CJ, 1.0, "$c_J$ ", transform=axes[0, j].get_xaxis_transform(), fontsize=7, color=INK2,
                        va="top", ha="right")
    axes[0, 0].set_ylabel(r"fluid velocity $v$")
    axes[1, 0].set_ylabel(r"temperature $T/T_n$")
    handles = [Line2D([], [], color=INK, lw=0.8, ls=(0, (4, 2)),
                      label=r"$t$ = 0.1 GeV$^{-1}$, production lattice, " + SCAN_STEP + r" (the $\eta$ scan)")]
    axes[1, 1].legend(handles=handles, loc="upper left", frameon=False)
    sm = plt.cm.ScalarMappable(norm=tnorm, cmap=TIME_CMAP)
    cb = fig.colorbar(sm, ax=axes, shrink=0.7, pad=0.01, aspect=30, ticks=list(times))
    cb.set_label(r"$t$ [GeV$^{-1}$]")
    cb.outline.set_visible(False)
    fig.suptitle(f"Approach to the self-similar profile: $v$ and $T$ against $\\xi = r/t$, {LATTICE_LABEL[lattice]}\n"
                 + HEADER + SCHEME_NOTE + "; 6-cell running mean", x=0.005, ha="left", fontsize=10)
    save(fig, path)


def wall_speed(tr):
    """dR_w/dt (central differences) where the wall is resolved. -phidot/psi at R_w agrees with it to
    1e-5 for eta = 2000, 4000 GeV but overshoots 1 by up to 0.2 % for the thin eta = 0 wall."""
    t, R = tr["t"], tr["R_w"]
    v = np.full_like(R, np.nan)
    ok = np.isfinite(R)
    if ok.sum() > 2:
        v[ok] = np.gradient(R[ok], t[ok])
    v[~resolved(tr)] = np.nan
    return v


def fig_wall(runs, refs, lattice, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.6), constrained_layout=True)
    (axR, axv), (axg, axW) = axes
    for ax in axes.flat:
        style(ax)
    sets = [(runs, lattice)] + [(group, lat) for lat, group in refs.items()]
    for group, lat in sets:
        ls, lw = LATTICE_STYLE[lat], LATTICE_WIDTH[lat]
        for eta in ETAS:
            run = group.get(eta)
            if run is None:
                continue
            tr, c = run["track"], ETA_COLOUR[eta]
            t, R, vw = tr["t"], tr["R_w"], wall_speed(tr)
            axR.plot(t, R, color=c, lw=lw, ls=ls)
            axv.plot(t, vw, color=c, lw=lw, ls=ls)
            axg.plot(R, gamma_v(vw), color=c, lw=lw, ls=ls)
            axW.plot(t, tr["width"], color=c, lw=lw, ls=ls)
    # direct labels at the end of the dense-lattice curves
    for eta in ETAS:
        run = runs.get(eta)
        if run is None:
            continue
        tr = run["track"]
        axR.annotate(eta_label(eta), (tr["t"][-1], tr["R_w"][-1]), xytext=(4, 0), textcoords="offset points",
                     va="center", fontsize=7.5, color=INK)
        gv = gamma_v(wall_speed(tr))
        k = np.where(np.isfinite(gv))[0]
        if k.size:
            axg.annotate(eta_label(eta), (tr["R_w"][k[-1]], gv[k[-1]]), xytext=(4, {0: 0, 2000: 5, 4000: -5}[eta]),
                         textcoords="offset points", va="center", fontsize=7.5, color=INK)
    axR.set_xlabel(r"$t$ [GeV$^{-1}$]")
    axR.set_ylabel(r"wall radius $R_w$ [GeV$^{-1}$]  ($\phi = v_t/2$)")
    axR.set_xlim(0, 0.058)
    axR.set_title("wall position", loc="left")
    axv.set_xlabel(r"$t$ [GeV$^{-1}$]")
    axv.set_ylabel(r"wall speed $v_w = dR_w/dt$")
    axv.axhline(CS, ls="--", lw=0.6, color=MUTED)
    axv.axhline(CJ, ls=":", lw=0.8, color=MUTED)
    axv.text(0.0505, CS, "$c_s$\n(broken,\n$T_n$)", fontsize=7, color=INK2, va="bottom", linespacing=1.1)
    axv.text(0.0505, CJ, r"$c_J$", fontsize=7.5, color=INK2, va="top")
    axv.set_xlim(0, 0.052)
    axv.set_ylim(0, 1.02)
    axv.set_title("wall speed", loc="left")
    axg.set_xscale("log")
    axg.set_yscale("log")
    axg.set_xlabel(r"wall radius $R_w$ [GeV$^{-1}$]")
    axg.set_ylabel(r"$\gamma_w v_w$")
    axg.set_title(r"$\gamma_w v_w$ against the radius (no dependence on when growth starts)", loc="left")
    axW.set_yscale("log")
    axW.set_xlabel(r"$t$ [GeV$^{-1}$]")
    axW.set_ylabel(r"wall width [GeV$^{-1}$]  ($\phi$ from $3v_t/4$ to $v_t/4$)")
    axW.set_xlim(0, 0.052)
    for lat, dr in (("x1", 1e-5), ("x2", 5e-6), ("x8", 1.25e-6)):
        if lat == lattice or lat in refs:
            axW.axhline(8 * dr, color=MUTED, lw=0.6, ls=(0, (1, 2)))
            axW.text(0.0005, 8 * dr, f"8 $dr$ ({lat})", fontsize=7, color=INK2, va="bottom")
    axW.set_title("wall width (Lorentz contraction; resolution check)", loc="left")
    handles = [Line2D([], [], color=ETA_COLOUR[e], lw=1.4, label=eta_label(e)) for e in ETAS]
    for lat in [lattice] + list(refs):
        handles += [Line2D([], [], color=INK2, lw=LATTICE_WIDTH[lat], ls=LATTICE_STYLE[lat], label=LATTICE_LABEL[lat])]
    axv.legend(handles=handles, loc="lower right", frameon=False)
    fig.suptitle("Wall motion; speeds only where the wall is at least 8 lattice spacings wide. Growth starts later "
                 "on denser lattices\n(smaller numerical seed of the unstable mode), so compare them at equal radius "
                 "(bottom left).\n" + HEADER + SCHEME_NOTE, x=0.005, ha="left", fontsize=9.5)
    save(fig, path)


def fig_numerics(by_scheme, path):
    """Grid-scale oscillation of v ahead of the wall with the original fluid step and with centred
    fluxes, and the coldest temperature with centred fluxes, per lattice."""
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.1), constrained_layout=True)
    axo, axc, axT = axes
    for ax in axes:
        style(ax)
    for scheme, ax in (("original", axo), ("centred", axc)):
        for lat, group in by_scheme.get(scheme, {}).items():
            ls, lw = LATTICE_STYLE[lat], LATTICE_WIDTH[lat]
            for eta in ETAS:
                run = group.get(eta)
                if run is None or "osc_ahead" not in run["track"]:
                    continue
                tr, c = run["track"], ETA_COLOUR[eta]
                ax.plot(tr["t"], np.maximum(tr["osc_ahead"], 1e-12), color=c, lw=lw, ls=ls)
                if scheme == "centred":
                    axT.plot(tr["t"], tr["T_min"], color=c, lw=lw, ls=ls)
        ax.set_yscale("log")
        ax.set_ylim(1e-11, 0.1)
        ax.set_xlim(0, 0.05)
        ax.set_xlabel(r"$t$ [GeV$^{-1}$]")
    axo.set_ylabel("amplitude of the grid-scale oscillation of $v$\nahead of the wall ($r > R_w$ + 5e-4 GeV$^{-1}$)")
    axo.set_title(SCHEME_LABEL["original"], loc="left")
    axc.set_title(SCHEME_LABEL["centred"] + " (centred_fluxes = 1)", loc="left")
    axT.set_yscale("log")
    axT.set_xlim(0, 0.05)
    axT.set_xlabel(r"$t$ [GeV$^{-1}$]")
    axT.set_ylabel(r"coldest point $T_{min}/T_n$")
    axT.set_title("coldest point of the plasma (centred fluxes)", loc="left")
    lats = [lat for lat in ("x8", "x2", "x1") if any(lat in g for g in by_scheme.values())]
    handles = [Line2D([], [], color=ETA_COLOUR[e], lw=1.4, label=eta_label(e)) for e in ETAS]
    handles += [Line2D([], [], color=INK2, lw=LATTICE_WIDTH[lat], ls=LATTICE_STYLE[lat], label=LATTICE_LABEL[lat])
                for lat in lats]
    axT.legend(handles=handles, loc="lower right", frameon=False, fontsize=7)
    fig.suptitle("Numerics: with the original fluid step a grid-scale instability grows ahead of the bubble on the "
                 "8$\\times$ denser lattice from $t$ ≈ 0.003 GeV$^{-1}$ (left);\nwith centred fluxes it does not "
                 "(middle). Oscillation: period 2–4 cells over at least 16 cells (shocks do not count). " + HEADER,
                 x=0.005, ha="left", fontsize=9.5)
    save(fig, path)


def solution_type(run):
    """runaway, detonation or hybrid at the end of the run. Hybrid when the plasma ahead of the wall,
    where the field is already in the symmetric phase (phi < 0.01 v_t), moves (v > 0.1): a shock.
    scan_eta.py looks for it further out and misses the thin shock on the dense lattice. (x8, t = 0.05:
    max v there 0.012 for eta = 2000 GeV, 0.73 for 4000 GeV.)"""
    if run["res"].get("type") == "runaway":
        return "runaway"
    prof = run["prof"]
    r, v, phi = prof["r"], prof["v"][-1], prof["phi"][-1]      # phi in units of v_t
    ahead = (r > run["track"]["R_w"][-1]) & (phi < 0.01)
    return "hybrid" if ahead.any() and np.max(v[ahead]) > 0.1 else "detonation"


def fig_eta(all_runs, lattice, path):
    """The eta comparison of eta_scan_consistent.png for these runs: wall velocity at the end of each run
    against eta (all lattices, and the eta scan's t = 0.1 value), and the final v and T profiles on the
    main lattice, one column per eta."""
    runs = all_runs[lattice]
    markers = {"runaway": "^", "detonation": "o", "hybrid": "s"}
    titles = {"runaway": "runaway", "detonation": "detonation", "hybrid": "hybrid (thin shock just ahead of the wall)"}
    fig = plt.figure(figsize=(11.0, 8.6), constrained_layout=True)
    gs = fig.add_gridspec(3, 3, height_ratios=[1.05, 1.15, 1.15])

    # --- wall velocity against eta ------------------------------------------------------------------
    ax = fig.add_subplot(gs[0, :2])
    style(ax)
    others = [lat for lat in ("x2", "x1") if lat != lattice and lat in all_runs]
    offsets = dict(zip(others, (-110.0, -220.0)))      # GeV: open markers to the left of the main one
    kinds = {}
    for eta in ETAS:
        run = runs[eta]
        kind = kinds[eta] = solution_type(run)
        c, xi = ETA_COLOUR[eta], run["res"]["xi_w"]
        ax.scatter([eta], [xi], marker=markers[kind], s=50, color=c, zorder=4)
        ax.annotate(f"{xi:.4f}", (eta, xi), xytext=(0, -9), textcoords="offset points", va="top", ha="center",
                    fontsize=7.5, color=INK)
        for lat, dx in offsets.items():
            other = all_runs[lat].get(eta)
            if other is not None:
                ax.scatter([eta + dx], [other["res"]["xi_w"]], marker=markers[kind], s=24, facecolors=SURFACE,
                           edgecolors=c, linewidths=1.0, zorder=3)
        ref = os.path.join(SCAN, f"eta_{eta:05d}", "result.json")
        if os.path.exists(ref):
            with open(ref, encoding="utf-8") as fh:
                xs = json.load(fh)["xi_w"]
            ax.scatter([eta + 150], [min(xs, 1.0)], marker="x", s=28, color=INK2, linewidths=1.0, zorder=3)
    ax.axhline(CJ, ls=":", lw=0.9, color=MUTED)
    ax.annotate(f"$c_J$ = {CJ:.4f}", (1.0, CJ), xycoords=("axes fraction", "data"), xytext=(2, 0),
                textcoords="offset points", va="center", ha="left", color=INK2, fontsize=8)
    ax.set_xticks(ETAS)
    ax.set_xticklabels([f"{e:g}" for e in ETAS])
    ax.set_xlim(-600, 4600)
    ax.set_ylim(0.93, 1.006)
    ax.set_xlabel(r"friction $\eta$ [GeV]")
    ax.set_ylabel(r"wall velocity $\xi_w$")
    ax.set_title(r"wall velocity at the end of each run (slope of $R_w(t)$ over the last 30%)", loc="left", color=INK2)
    handles = [Line2D([], [], ls="", marker=markers[k], color=INK2, ms=5, label=k) for k in markers
               if k in kinds.values()]
    handles.append(Line2D([], [], ls="", marker="o", color=INK2, ms=6, label=f"{lattice}, $t$ = 0.05"))
    handles += [Line2D([], [], ls="", marker="o", mfc=SURFACE, mec=INK2, ms=4.5, label=f"{lat}, $t$ = 0.05 (left)")
                for lat in others]
    handles.append(Line2D([], [], ls="", marker="x", color=INK2, ms=5,
                          label=r"$\eta$ scan, production lattice, $t$ = 0.1 (right)"))
    ax.legend(handles=handles, loc="lower left", frameon=False, ncol=2)

    # --- parameters and the equation of state -------------------------------------------------------
    tax = fig.add_subplot(gs[0, 2])
    tax.axis("off")
    dr = runs[ETAS[0]]["track"]["dr"]
    n = runs[ETAS[0]]["prof"]["r"].size - 1
    mant, expo = f"{dr:.2e}".split("e")
    dr_tex = f"{float(mant):g}$\\times10^{{{int(expo)}}}$"
    txt = (f"$M_{{BL}}$ = 10 TeV, $g_{{BL}}$ = 0.3, $n_{{Z'}}$ = 57\n"
           f"$T_n$ = 1140 GeV, $S_3/T_n$ = 130.1\n"
           f"$\\alpha_\\theta$ = {EOS['alpha_theta']:.3f}, $c_J$ = {CJ:.4f}\n"
           f"($\\nu$ model with the broken-phase $c_s$; bag: {EOS['cJ_bag']:.4f})\n"
           f"consistent EoS; sound speed from it:\n"
           f"  symmetric phase 1/$\\sqrt{{3}}$ = {math.sqrt(EOS['cs2_symmetric_Tn']):.4f}\n"
           f"  broken phase {eos_reference.cs(EOS, 'broken', 0.8):.3f} at 0.8 $T_n$, {CS:.3f} at $T_n$,\n"
           f"  {eos_reference.cs(EOS, 'broken', 2.3):.3f} at 2.3 $T_n$\n"
           f"{lattice}: $dr$ = {dr_tex} GeV$^{{-1}}$, $N$ = {n},\n{SCHEME_NOTE.lstrip('; ')}\n"
           f"profiles: $t$ = 0.05 GeV$^{{-1}}$ (last snapshot)")
    tax.text(0.0, 1.0, txt, transform=tax.transAxes, va="top", ha="left", fontsize=8, color=INK2, linespacing=1.5)

    # --- final profiles, one column per eta ----------------------------------------------------------
    for j, eta in enumerate(ETAS):
        prof = runs[eta]["prof"]
        t_end = prof["t"][-1]
        xi = prof["r"] / t_end
        axv = fig.add_subplot(gs[1, j])
        axT = fig.add_subplot(gs[2, j], sharex=axv)
        for a in (axv, axT):
            style(a)
            a.axvline(CS, ls="--", lw=0.6, color=MUTED, zorder=1)
            a.axvline(CJ, ls=":", lw=0.8, color=MUTED, zorder=1)
        axv.plot(xi, smooth(prof["v"][-1]), lw=1.0, color=ETA_COLOUR[eta], zorder=2)
        axT.plot(xi, smooth(prof["T"][-1]), lw=1.0, color=ETA_COLOUR[eta], zorder=2)
        axv.set_title(f"{eta_label(eta)}: {titles[kinds[eta]]}", loc="left")
        axv.set_xlim(0, 1)
        axT.set_xlabel(r"$\xi = r/t$")
        axT.text(CS, 0.02, " $c_s$ (broken, $T_n$)", transform=axT.get_xaxis_transform(), fontsize=7, color=INK2,
                 va="bottom", ha="left")
        axT.text(CJ, 0.02, "$c_J$ ", transform=axT.get_xaxis_transform(), fontsize=7, color=INK2, va="bottom",
                 ha="right")
        if j == 0:
            axv.set_ylabel(r"fluid velocity $v$")
            axT.set_ylabel(r"temperature $T/T_n$")
    fig.suptitle(f"Conformal B−L, $M$ = 10 TeV, $g_{{B-L}}$ = 0.3, $n_{{Z'}}$ = 57: $\\eta$ comparison of the "
                 f"growth runs at $t$ = 0.05 GeV$^{{-1}}$, {LATTICE_LABEL[lattice]} (6-cell running mean)",
                 x=0.005, ha="left", fontsize=10)
    save(fig, path)


def save(fig, path):
    fig.savefig(path + ".png", dpi=150)
    fig.savefig(path + ".pdf", dpi=200)
    plt.close(fig)
    print("wrote", path + ".png")


def main():
    global SCHEME_NOTE, SCAN, SCAN_STEP
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--main", default="x8", choices=sorted(LATTICE_LABEL))
    ap.add_argument("--scheme", default="fct_redesign", choices=sorted(SCHEME_DIR))
    ap.add_argument("--t-early", type=float, default=0.02, help="last time of growth_early (GeV^-1)")
    args = ap.parse_args()
    by_scheme = {}
    for sc in SCHEME_DIR:
        lats = {lat: {eta: load(sc, lat, eta) for eta in ETAS} for lat in ("x8", "x2", "x1")}
        by_scheme[sc] = {lat: g for lat, g in lats.items() if any(g.values())}
    all_runs = by_scheme[args.scheme]
    runs = all_runs.get(args.main, {})
    missing = [eta for eta in ETAS if runs.get(eta) is None]
    if missing:
        raise SystemExit(f"missing runs on the {args.main} lattice ({args.scheme}): eta = {missing}")
    ref = {lat: group for lat, group in all_runs.items() if lat != args.main}
    SCHEME_NOTE = "; " + SCHEME_LABEL[args.scheme]
    SCAN = os.path.join(HERE, "..", "eta_scan_nZp57", SCHEME_SCAN[args.scheme][0])
    SCAN_STEP = SCHEME_SCAN[args.scheme][1]
    # the redesign's figures go into its own folder; the upwind steps' into this one, as before
    out = os.path.join(HERE, SCHEME_DIR[args.scheme]) if args.scheme == "fct_redesign" else HERE
    suffix = ("" if args.main == "x8" else "_" + args.main) + ("_original" if args.scheme == "original" else "")
    fig_spacetime(runs, args.main, os.path.join(out, "growth_spacetime" + suffix), r_max=0.02, t_max=0.02,
                  what="first 0.02 GeV$^{-1}$")
    fig_spacetime(runs, args.main, os.path.join(out, "growth_spacetime_full" + suffix))
    fig_early(runs, args.main, os.path.join(out, "growth_early" + suffix), t_end=args.t_early)
    fig_selfsimilar(runs, args.main, os.path.join(out, "growth_selfsimilar" + suffix))
    fig_wall(runs, ref, args.main, os.path.join(out, "growth_wall" + suffix))
    fig_eta(all_runs, args.main, os.path.join(out, "growth_eta_comparison" + suffix))
    if args.scheme != "fct_redesign":  # the two upwind steps compared
        fig_numerics({sc: by_scheme[sc] for sc in ("original", "centred")}, os.path.join(HERE, "growth_numerics"))


if __name__ == "__main__":
    main()
