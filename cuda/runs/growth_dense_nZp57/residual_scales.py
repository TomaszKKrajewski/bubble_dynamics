"""Residuals of the field and fluid equations at the last time steps (last_steps_x8.h5), normalised to the
length scales the run has to resolve: the wall width (figure 1) and the widths of the rarefaction
(decompression) wave behind the wall and of the shock wave ahead of it (figure 2).

Residuals: the definitions of residual_check.py (residuals_eq1-3.png), at the middle of the three steps,
with central differences in time:
  (1) -phi_tt + (1/r^2) d_r(r^2 d_r phi) - V'(phi, T) - eta gamma (phi_t + v phi_r)
  (2) tau_t + (1/r^2) d_r(r^2 (tau + p) v) - [V' + friction] phi_t
  (3) Z_t + (1/r^2) d_r(r^2 Z v) + p_r + [V' + friction] phi_r
in three versions: continuum (4th-order derivatives); minus the modelled leading error ((dr^2/12)(1 - CFL^2)
phi'''' for Eq. (1), the first-order upwind diffusion of the low-order fluid step for Eqs. (2), (3)); and
discrete (the code's own stencils). V'(phi, T) is the project's Cpotential (as the code), not a refit.

Normalisation to a length L: eps_L = |R| L^k / Dq, with k = 2 and Dq = v_t for Eq. (1), and k = 1 and Dq
= the change of tau (Eq. 2) or Z (Eq. 3) across the structure: the relative error the residual amounts
to over a structure of width L. A scheme of order p gives eps_L ~ (dr/L)^p (dashed lines).

Scales (middle step, per run):
  L_w    wall width (phi from 3/4 to 1/4 of v_t)
  L_rf   rarefaction wave: from its tail (closest point behind the wall where v < 1% of its peak) to R_w
  L_sh   shock wave outside the wall: from R_w to the front (outermost point where v = half its maximum
         in the symmetric phase phi < 0.01 v_t ahead of the wall); front thickness: v from 90% to 10%
  velocity front: the same half-maximum rule over r > R_w without the cut in phi (also finds a front
         inside the wall's tail, as for eta = 2000)
  reference: the self-similar hybrid of the collaborator (alpha = 4.99, v_w = 0.97233,
         plot_gamma_xi.pdf): shock wave dxi = 0.00127, here Dr = dxi R_w / xi_w

  python cuda/runs/growth_dense_nZp57/residual_scales.py
Writes residuals_wall_scale.png/.pdf, residuals_wave_scale.png/.pdf and residual_scales.json here.
"""
import json
import os
import sys

import h5py
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
H5 = os.path.join(HERE, "last_steps_x8.h5")
TN = 1140.0
DXI_SHOCK_REF, XI_W_REF = 0.001274, 0.972329   # self-similar hybrid, alpha = 4.99 (collaborator's profile)
COLS = ["r", "phi", "phidot", "psi", "v", "T", "P", "tau", "Z"]
INK, INK2, MUTED, GRID = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
C_RAW, C_CORR, C_DISC, C_NET = "#e34948", "#2a78d6", "#1baf7a", "#9a9890"   # as residuals_eq1-3.png: red, blue, green, grey


def vprime(phi, T):
    """dV_T/dphi of the code (Cpotential, the project's Cython module; independent of consistent_eos)."""
    sys.path.insert(0, PROJECT)
    import Cpotential  # noqa: E402
    return np.array([Cpotential.dVTdphi(float(p), float(t)) for p, t in zip(phi, T)])


def _fill(u, lo, hi, val):
    out = np.full_like(u, np.nan)
    out[lo:hi] = val
    return out


def d1c4(u, h): return _fill(u, 2, -2, (-u[4:] + 8 * u[3:-1] - 8 * u[1:-3] + u[:-4]) / (12 * h))
def d2c4(u, h): return _fill(u, 2, -2, (-u[4:] + 16 * u[3:-1] - 30 * u[2:-2] + 16 * u[1:-3] - u[:-4]) / (12 * h * h))
def d4c2(u, h): return _fill(u, 2, -2, (u[:-4] - 4 * u[1:-3] + 6 * u[2:-2] - 4 * u[3:-1] + u[4:]) / h**4)
def d1c2(u, h): return _fill(u, 1, -1, (u[2:] - u[:-2]) / (2 * h))


def upwind_diffusion(u, v, N, dr):
    """(1/M_j) sum_k D_jk (u_k - u_j), D_{j,j+1} = r_{j+1}^2 / 2 max(v_{j+1}, 0, -v_j) (as residual_check.py)."""
    j = np.arange(N)
    rj, rj1 = j * dr, (j + 1) * dr
    M = (rj1**3 - rj**3) / 3
    D = np.zeros(N)
    D[:-1] = 0.5 * rj1[:-1]**2 * np.maximum.reduce([v[1:], np.zeros(N - 1), -v[:-1]])
    out = np.full(N, np.nan)
    out[1:-1] = (D[1:-1] * (u[2:] - u[1:-1]) - D[:-2] * (u[1:-1] - u[:-2])) / M[1:-1]
    return out


def residuals(f, grp):
    """The residuals of residual_check.py over the whole box, at the middle step."""
    dr, dt = float(f.attrs["dr_per_GeV"]), float(f.attrs["dt_per_GeV"])
    eta = float(f[grp].attrs["eta_GeV"])
    steps = sorted(int(k.split("_")[1]) for k in f[grp])
    d0, d1, d2 = [{c: f[f"{grp}/step_{s}"][c][:] for c in COLS} for s in steps]
    at = f[f"{grp}/step_{steps[1]}"].attrs
    N = len(d1["r"]) - 1
    o = dict(eta=eta, dr=dr, dt=dt, N=N, Rw=float(at["R_w_per_GeV"]), Lw=float(at["wall_width_per_GeV"]),
             t=float(at["t_per_GeV"]), r=d1["r"][:N], rc=(np.arange(N) + 0.5) * dr, mid=d1)
    phi, phid = d1["phi"], d1["phidot"]
    phidd = (d2["phidot"] - d0["phidot"]) / (2 * dt)
    psi = 0.5 * (d1["psi"] + d2["psi"])                     # stored psi is at t - dt/2
    T, v, P, tau, Z = (d1[k][:N] for k in ("T", "v", "P", "tau", "Z"))
    gam = 1 / np.sqrt(1 - v**2)
    with np.errstate(divide="ignore", invalid="ignore"):
        lap4 = d2c4(phi, dr) + 2 * d1c4(phi, dr) / d1["r"]
    Vp = vprime(phi[:N], T)
    G = Vp + eta * gam * (phid[:N] + v * psi[:N])
    o["G"] = G
    o["R1"] = (-phidd + lap4)[:N] - G
    o["R1c"] = o["R1"] + (dr**2 / 12) * (1 - (dt / dr)**2) * d4c2(phi, dr)[:N]
    rr = d1["r"]
    lap3 = np.full_like(phi, np.nan)
    lap3[1:-1] = ((rr[1:-1] + dr / 2)**2 * (phi[2:] - phi[1:-1]) - (rr[1:-1] - dr / 2)**2 * (phi[1:-1] - phi[:-2])) / (rr[1:-1]**2 * dr**2)
    o["R1d"] = (-phidd + lap3)[:N] - G
    o["s1"] = np.abs(phidd[:N]) + np.abs(lap4[:N]) + np.abs(Vp) + np.abs(eta * gam * (phid[:N] + v * psi[:N]))
    dtau, dZ = (d2["tau"][:N] - d0["tau"][:N]) / (2 * dt), (d2["Z"][:N] - d0["Z"][:N]) / (2 * dt)
    S2, S3 = G * phid[:N], -G * psi[:N]
    rc = o["rc"]

    def fdiv(F, D1): return D1(rc**2 * F, dr) / rc**2
    up2, up3 = upwind_diffusion(tau + P, v, N, dr), upwind_diffusion(Z, v, N, dr)
    o["R2"] = dtau + fdiv((tau + P) * v, d1c4) - S2
    o["R3"] = dZ + fdiv(Z * v, d1c4) + d1c4(P, dr) - S3
    o["R2c"], o["R3c"] = o["R2"] - up2, o["R3"] - up3
    o["R2d"] = dtau + fdiv((tau + P) * v, d1c2) - S2 - up2
    o["R3d"] = dZ + fdiv(Z * v, d1c2) + d1c2(P, dr) - S3 - up3
    o["s2"] = np.abs(dtau) + np.abs(fdiv((tau + P) * v, d1c4)) + np.abs(S2)
    o["s3"] = np.abs(dZ) + np.abs(fdiv(Z * v, d1c4)) + np.abs(d1c4(P, dr)) + np.abs(S3)
    return o


def scales(o, vt):
    """Wall width, rarefaction and shock-wave extents at the middle step (see the module docstring)."""
    d, dr, Rw, Lw = o["mid"], o["dr"], o["Rw"], o["Lw"]
    r, phi, v, tau, Z = d["r"], d["phi"] / vt, d["v"], d["tau"], d["Z"]
    s = dict(eta=o["eta"], t=o["t"], dr=dr, R_w=Rw, L_w=Lw, L_w_dr=Lw / dr)
    # rarefaction behind the wall
    jp = int(np.argmax(np.where(r < Rw, v, -1)))
    jt = int(np.nonzero((r < r[jp]) & (v < 0.01 * v[jp]))[0][-1])
    s.update(r_tail=float(r[jt]), xi_tail=float(r[jt] / o["t"]), L_rf=float(Rw - r[jt]))
    win = (r >= r[jt]) & (r <= Rw)
    s.update(dtau_rf=float(np.ptp(tau[win])), dZ_rf=float(np.ptp(Z[win])))
    # velocity front ahead of the wall centre, without a cut in phi: outermost point where v is half
    # its maximum over r > R_w (inside the wall for eta = 2000, at its edge for eta = 4000)
    a = np.nonzero(r >= Rw)[0]
    vm = float(v[a].max())
    jv = int(a[np.nonzero(v[a] > 0.5 * vm)[0][-1]])
    jv90 = int(a[np.nonzero(v[a] > 0.9 * vm)[0][-1]])
    jv10 = int(a[np.nonzero(v[a] > 0.1 * vm)[0][-1]])
    s.update(v_max_ahead=vm, r_vfront=float(r[jv]), vfront_Lw=float((r[jv] - Rw) / Lw),
             vfront_phi=float(phi[jv]), vfront_thickness_dr=float((r[jv10] - r[jv90]) / dr))
    # shock wave outside the wall: moving plasma in the symmetric phase
    j0 = int(np.nonzero((r > Rw) & (phi < 0.01))[0][0])
    vmax = float(v[j0:].max())
    s.update(r_symmetric=float(r[j0]), v_max_symmetric=vmax)
    if vmax > 0.1:
        ahead = v[j0:]
        jf = int(np.nonzero(ahead > 0.5 * vmax)[0][-1]) + j0
        j90 = int(np.nonzero(ahead > 0.9 * vmax)[0][-1]) + j0
        j10 = int(np.nonzero(ahead > 0.1 * vmax)[0][-1]) + j0
        jfar = min(j10 + 40, len(r) - 2)
        s.update(r_front=float(r[jf]), L_sh=float(r[jf] - Rw), front_thickness_dr=float((r[j10] - r[j90]) / dr),
                 dtau_sh=float(tau[j90] - tau[jfar]), dZ_sh=float(Z[j90] - Z[jfar]),
                 L_sh_symmetric=float(r[jf] - r[j0]))
    s["L_sh_selfsimilar_ref"] = DXI_SHOCK_REF * Rw / XI_W_REF
    return s


def stats(R, s, m):
    ok = m & np.isfinite(R) & np.isfinite(s)
    return np.sqrt(np.sum(R[ok]**2) / np.sum(s[ok]**2)), np.max(np.abs(R[ok])) / np.max(s[ok])


def check_against_reference(runs):
    """The wall-window statistics of residual_check.py, for comparison with its printed table."""
    print("check: L2 [max] of |R| / sum of |terms| for |r - R_w| < 8 L_w (residual_check.py's table)")
    for name, key, sk, grid in (("Eq.(1) all terms", "R1", "s1", "r"), ("Eq.(2)", "R2", "s2", "rc"),
                                ("Eq.(3)", "R3", "s3", "rc"), ("Eq.(2) minus upwind", "R2c", "s2", "rc"),
                                ("Eq.(3) minus upwind", "R3c", "s3", "rc"), ("Eq.(2) discrete", "R2d", "s2", "rc"),
                                ("Eq.(3) discrete", "R3d", "s3", "rc")):
        cells = []
        for o in runs:
            m = np.abs(o[grid] - o["Rw"]) < 8 * o["Lw"]
            a, b = stats(o[key], o[sk], m)
            cells.append(f"{a:.1e} [{b:.1e}]")
        print(f"  {name:22s}" + "".join(f"{c:>20s}" for c in cells))


def style(ax):
    ax.grid(lw=0.4, color=GRID)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def curves(ax, x, m, o, keys, norm, labels, net=None):
    fl = 1e-14
    if net is not None:
        ax.semilogy(x, np.maximum(np.abs(net[m]) * norm, fl), color=C_NET, lw=1.5, label=labels[3])
    for key, c, lab in zip(keys, (C_RAW, C_CORR, C_DISC), labels[:3]):
        ax.semilogy(x, np.maximum(np.abs(o[key][m]) * norm, fl), color=c, lw=0.9, label=lab)


def ref_lines(ax, dr, L, x_text):
    for p, ls in ((1, (0, (5, 3))), (2, (0, (1, 2)))):
        y = (dr / L) ** p
        ax.axhline(y, color=MUTED, lw=0.8, ls=ls, zorder=1)
        ax.text(x_text, y, f" $(dr/L)^{p}$", fontsize=7, color=INK2, va="bottom", ha="left")


def figure_wall(runs, sc, vt, path):
    fig, axs = plt.subplots(3, 3, figsize=(15.5, 11), sharey="row", constrained_layout=True)
    labels = ("continuum residual", "minus modelled leading error", "discrete (code's stencils)")
    for c, o in enumerate(runs):
        s = sc[c]
        Lw = o["Lw"]
        mr = np.abs(o["r"] - o["Rw"]) < 8 * Lw
        mc = np.abs(o["rc"] - o["Rw"]) < 8 * Lw
        near = np.abs(o["r"] - o["Rw"]) < 3 * Lw
        tau, Z = o["mid"]["tau"][:o["N"]], o["mid"]["Z"][:o["N"]]
        dq = {1: vt, 2: np.ptp(tau[near]), 3: np.ptp(Z[near])}
        for row, (eq, keys, k) in enumerate(((1, ("R1", "R1c", "R1d"), 2), (2, ("R2", "R2c", "R2d"), 1),
                                             (3, ("R3", "R3c", "R3d"), 1))):
            ax = axs[row, c]
            style(ax)
            grid = o["r"] if eq == 1 else o["rc"]
            m = mr if eq == 1 else mc
            x = (grid[m] - o["Rw"]) / Lw
            norm = Lw**k / dq[eq]
            lab = labels + (("net force $|V'+$friction$|$",) if eq == 1 else ("",))
            curves(ax, x, m, o, keys, norm, lab, net=o["G"] if eq == 1 else None)
            ref_lines(ax, o["dr"], Lw, -7.9)
            ax.set_ylim(1e-12, 30)
            ax.set_xlim(-8, 8)
            ax.set_title(f"$\\eta$ = {o['eta']:g} GeV, Eq. ({eq}):  $L_w$ = {Lw:.2e} GeV$^{{-1}}$ = {Lw / o['dr']:.0f} $dr$",
                         loc="left", fontsize=9)
            if row == 2:
                ax.set_xlabel("$(r - R_w)/L_w$")
            if c == 0:
                ax.set_ylabel(["$|R_1|\\,L_w^2/v_t$", "$|R_2|\\,L_w/\\Delta\\tau_{wall}$",
                               "$|R_3|\\,L_w/\\Delta Z_{wall}$"][row])
            if c == 0 and row < 2:
                ax.legend(fontsize=7, loc="upper right", frameon=True, facecolor="white", edgecolor="none",
                          framealpha=0.9)
    fig.suptitle("Residuals normalised to the wall width: $\\varepsilon = |R|\\,L_w^k/\\Delta q$ (k = 2, $\\Delta q = v_t$ "
                 "for the field; k = 1, $\\Delta q$ = change of $\\tau$ or $Z$ across the wall, |r − R_w| < 3 $L_w$)\n"
                 "the relative error on the scale of the wall; dashed / dotted: $(dr/L_w)^1$, $(dr/L_w)^2$.  "
                 "x8 lattice, centred fluxes, middle of the last three steps (t = 0.05 GeV$^{-1}$)",
                 x=0.005, ha="left", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=130)
    plt.close(fig)


def figure_waves(runs, sc, vt, path):
    fig, axs = plt.subplots(4, 3, figsize=(15.5, 14), constrained_layout=True)
    labels = ("continuum residual", "minus first-order upwind diffusion", "discrete (code's stencils)", "")
    for c, o in enumerate(runs):
        s = sc[c]
        rc, Rw = o["rc"], o["Rw"]
        # --- rarefaction (decompression) wave behind the wall
        L = s["L_rf"]
        m = (rc > Rw - 1.15 * L) & (rc < Rw + 0.15 * L)
        x = (rc[m] - Rw) / L
        for row, (eq, keys, dq) in enumerate(((2, ("R2", "R2c", "R2d"), s["dtau_rf"]), (3, ("R3", "R3c", "R3d"), s["dZ_rf"]))):
            ax = axs[row, c]
            style(ax)
            curves(ax, x, m, o, keys, L / dq, labels)
            ref_lines(ax, o["dr"], L, -1.14)
            ax.axvspan(-3 * o["Lw"] / L, 0.15, color="#f0efec", zorder=0)
            ax.axvline(-1, color=INK2, lw=0.7, ls=":")
            ax.text(-1, 3, " tail of the wave", fontsize=7, color=INK2, va="top")
            ax.text(0.0, 3, "wall ", fontsize=7, color=INK2, va="top", ha="right")
            ax.set_xlim(-1.15, 0.15)
            ax.set_ylim(1e-12, 30)
            ax.set_title(f"$\\eta$ = {o['eta']:g} GeV, Eq. ({eq}): rarefaction wave\n$L_{{rf}}$ = {L:.2e} GeV$^{{-1}}$"
                         f" = {L / o['Lw']:.0f} $L_w$ = {L / o['dr']:.0f} $dr$", loc="left", fontsize=8.5)
            ax.set_xlabel("$(r - R_w)/L_{rf}$")
            if c == 0:
                ax.set_ylabel(f"$|R_{eq}|\\,L_{{rf}}/\\Delta {'\\tau' if eq == 2 else 'Z'}_{{rf}}$")
            if c == 0 and row == 0:
                handles = ax.get_legend_handles_labels()
        # --- shock wave ahead of the wall
        for row, (eq, keys, dqk) in enumerate(((2, ("R2", "R2c", "R2d"), "dtau_sh"), (3, ("R3", "R3c", "R3d"), "dZ_sh"))):
            ax = axs[2 + row, c]
            style(ax)
            if "L_sh" not in s:
                ax.set_axis_off()
                txt = ax.text(0.5, 0.32, f"$\\eta$ = {o['eta']:g} GeV, Eq. ({eq}):\nno shock wave outside the wall at t = 0.05\n"
                              f"(largest v where $\\phi < 0.01\\,v_t$: {s['v_max_symmetric']:.3f})\n"
                              f"v falls to half its maximum inside the wall,\n{s['vfront_Lw']:.2f} $L_w$ ahead of $R_w$ "
                              f"($\\phi$ = {s['vfront_phi']:.3f} $v_t$), 90→10 % over {s['vfront_thickness_dr']:.0f} $dr$",
                              transform=ax.transAxes, ha="center", va="center", fontsize=8.5, color=INK2, linespacing=1.4)
                txt.set_in_layout(False)
                if c == 0 and row == 0:
                    leg = ax.legend(*handles, loc="upper center", fontsize=8, frameon=False, title="all panels",
                                    title_fontsize=8)
                    leg.set_in_layout(False)
                continue
            L = s["L_sh"]
            m = (rc > Rw - 0.6 * L) & (rc < Rw + 2.0 * L)
            x = (rc[m] - Rw) / L
            curves(ax, x, m, o, keys, L / s[dqk], labels)
            ref_lines(ax, o["dr"], L, -0.58)
            x_sym = (s["r_symmetric"] - Rw) / L
            ax.axvspan(-0.6, x_sym, color="#f0efec", zorder=0)
            ax.axvline(1, color=INK2, lw=0.7, ls=":")
            ax.text(1, 3, " front", fontsize=7, color=INK2, va="top")
            ax.text(-0.57, 3, "wall ($\\phi > 0.01\\,v_t$)", fontsize=7, color=INK2, va="top", ha="left")
            xr = s["L_sh_selfsimilar_ref"] / L
            ax.axvline(xr, color=INK2, lw=0.7, ls=(0, (4, 2)))
            ax.text(xr, 3e-11, " self-similar shock wave\n ($v_w$ = 0.972, $\\Delta\\xi$ = 0.00127)", fontsize=7,
                    color=INK2, va="bottom")
            ax.set_xlim(-0.6, 2.0)
            ax.set_ylim(1e-12, 30)
            ax.set_title(f"$\\eta$ = {o['eta']:g} GeV, Eq. ({eq}): shock wave, wall to front\n$L_{{sh}}$ = {L:.2e} GeV$^{{-1}}$"
                         f" = {L / o['Lw']:.2f} $L_w$ = {L / o['dr']:.0f} $dr$; front over {s['front_thickness_dr']:.0f} $dr$",
                         loc="left", fontsize=8.5)
            ax.set_xlabel("$(r - R_w)/L_{sh}$")
            ax.set_ylabel(f"$|R_{eq}|\\,L_{{sh}}/\\Delta {'\\tau' if eq == 2 else 'Z'}_{{sh}}$")
    fig.suptitle("Residuals of the fluid equations normalised to the waves: $\\varepsilon = |R|\\,L/\\Delta q$, L = extent of "
                 "the rarefaction wave (tail to wall) or of the shock wave (wall to front), $\\Delta q$ = change of $\\tau$ or "
                 "$Z$ across it\nshaded: the wall, where the field terms dominate; dashed / dotted: $(dr/L)^1$, $(dr/L)^2$.  "
                 "x8 lattice, centred fluxes, middle of the last three steps (t = 0.05 GeV$^{-1}$)",
                 x=0.005, ha="left", fontsize=10)
    for ext in ("png", "pdf"):
        fig.savefig(f"{path}.{ext}", dpi=130)
    plt.close(fig)


def main():
    with h5py.File(H5, "r") as f:
        vt = float(f.attrs["vt_GeV"])
        runs = [residuals(f, g) for g in sorted(k for k in f if k.startswith("eta_"))]
    check_against_reference(runs)
    sc = [scales(o, vt) for o in runs]
    print("\nscales (middle step, t = 0.05 GeV^-1):")
    for s in sc:
        line = (f"  eta = {s['eta']:5g}: L_w = {s['L_w']:.3e} ({s['L_w_dr']:.0f} dr); rarefaction L_rf = {s['L_rf']:.3e} "
                f"= {s['L_rf'] / s['L_w']:.0f} L_w = {s['L_rf'] / s['dr']:.0f} dr (tail at xi = {s['xi_tail']:.3f})")
        if "L_sh" in s:
            line += (f"; shock wave L_sh = {s['L_sh']:.3e} = {s['L_sh'] / s['L_w']:.2f} L_w = {s['L_sh'] / s['dr']:.0f} dr "
                     f"(in the symmetric phase {s['L_sh_symmetric'] / s['dr']:.0f} dr), front over {s['front_thickness_dr']:.0f} dr")
        else:
            line += f"; no shock wave outside the wall (max v in the symmetric phase {s['v_max_symmetric']:.3f})"
        line += (f"; velocity front (half max) {s['vfront_Lw']:.2f} L_w from R_w (phi = {s['vfront_phi']:.3f} v_t), "
                 f"90->10% over {s['vfront_thickness_dr']:.0f} dr")
        line += (f"; self-similar shock width (v_w = 0.972) at this R_w: {s['L_sh_selfsimilar_ref']:.2e} = "
                 f"{s['L_sh_selfsimilar_ref'] / s['L_w']:.2f} L_w = {s['L_sh_selfsimilar_ref'] / s['dr']:.0f} dr")
        print(line)
    with open(os.path.join(HERE, "residual_scales.json"), "w", encoding="utf-8") as fh:
        json.dump(sc, fh, indent=1)
    figure_wall(runs, sc, vt, os.path.join(HERE, "residuals_wall_scale"))
    figure_waves(runs, sc, vt, os.path.join(HERE, "residuals_wave_scale"))
    print("wrote residuals_wall_scale.png/.pdf, residuals_wave_scale.png/.pdf, residual_scales.json")


if __name__ == "__main__":
    main()
