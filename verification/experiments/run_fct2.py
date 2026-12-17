"""run.py with flux-corrected transport: run_fct.py plus the redesign of 11 Dec 2026 (verification/README.md,
"Flux-corrected transport"; docs/code_summary.pdf, Sec. "Flux-corrected transport"). With none of the keys
below set it is run_fct.py (same results bit for bit, checked over 1500 steps of the M2 hybrid).

The redesigned step is two case keys (run_case.py passes the case file in VERIF_CASE):
  fct_acoustic = 1   acoustic dissipation in the low-order step. That step damps only through its upwind
                     dissipation, which is proportional to |v| (the pressure gradient is a centred source),
                     so the limiter's bounds, taken from it, admit acoustic oscillations. Every edge gets, in
                     addition, the dissipation of a Rusanov flux for the largest signal speed
                     (|v| + c)/(1 + |v| c) with c = 1 (the speed of light, an upper bound for any equation of
                     state) minus the |v| it already has, acting on tau and Z at t. FCT returns it as part of
                     the antidiffusive flux, so with alpha = 1 the step is unchanged; it stays only where the
                     limiter cuts the correction.
  fct_exp_pre = 0.02 expansion cap. Before the limiter, the advective part of the antidiffusive flux on an
                     edge across which the time-averaged v rises by dv > 0 is multiplied by
                     max(0, 1 - dv / 0.02). A smooth expansion has dv = O(dr), so the cap tends to 1 as
                     dr -> 0; at dr = 0.02 it switches the correction off in the back of the M2 hybrid's wall.
On the M2 hybrid of the verification set the redesigned step keeps the rarefaction behind the wall at
dr = 0.02 (to t = 40), where run_fct.py turns the hybrid into a strong deflagration, and it removes the
disturbance at the bubble centre and the oscillations in the shell that run_fct.py leaves on every lattice.
The other keys are the variants screened on the way (see the list below the imports). Not a supported
driver: tested on the five polynomial cases of the verification set only."""
import gc
gc.collect()
import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import copy as cp   
import warnings
warnings.simplefilter("error")
# %% Import matrices of lattice definition.
from lattice import dr, dt, r, N, GeV
# end: Import matrices of lattice definition.

# %% Importing parameters of the model.
from parameters import eta, index
import parameters as _parameters
# fluid step: True also time-centres the low-order fluxes (see parameters.py; default False)
centred_fluxes = bool(getattr(_parameters, "centred_fluxes", False))
# Flux-corrected transport, always on in this driver. Variants are keys of the case file (run_case.py
# sets VERIF_CASE): fct_ho "mid" (default) or "predictor"; fct_alpha null (limiter, default), 0 or 1;
# fct_bound (bound scale, default 1; dt/dr bounds a cell by the values at distance dt); fct_prelim
# (default true); fct_comp (antidiffusion only where v falls outward, default false); fct_sync (one
# alpha for tau and Z, default false); fct_skip (no correction on the first edges, default 0);
# fct_check (check that tau and Z stay within their bounds after the correction, default false).
import json as _json
import os as _os
with open(_os.environ["VERIF_CASE"], encoding="utf-8") as _fh:
    _case = _json.load(_fh)
fct = True
_FCT_HO = _case.get("fct_ho", "mid")
_FCT_ALPHA = "" if _case.get("fct_alpha") is None else str(int(_case["fct_alpha"]))
_FCT_BOUND = float(_case.get("fct_bound", 1.0))
_FCT_PRELIM = bool(_case.get("fct_prelim", True))
_FCT_COMP = bool(_case.get("fct_comp", False))
_FCT_SYNC = bool(_case.get("fct_sync", False))
_FCT_SKIP = int(_case.get("fct_skip", 0))
_FCT_CHECK = bool(_case.get("fct_check", False))
# fct_region: correct only edges in these parts of the bubble ("all", or any of "sym" (phi < 0.01 phi_b
# on both cells), "wall", "broken" (phi > 0.99 phi_b on both cells) joined by "+"); phi_b = max phi
_FCT_REGION = str(_case.get("fct_region", "all"))
# fct_failsafe: control variables kept within the low-order range after the correction ("" off, or any of
# "v", "T", "p" joined by "+"); fct_fs_factor: alpha factor per pass (default 0); fct_fs_iters: passes with
# that factor before alpha = 0 (default 3); fct_fs_tol: tolerance relative to max |control| (default 1e-12)
_FCT_FAILSAFE = str(_case.get("fct_failsafe", ""))
_FCT_FS_FACTOR = float(_case.get("fct_fs_factor", 0.))
_FCT_FS_ITERS = int(_case.get("fct_fs_iters", 3))
_FCT_FS_TOL = float(_case.get("fct_fs_tol", 1e-12))
_fs_stats = {"steps": 0, "passes": 0, "edges": 0}
# fct_exp: velocity rise per cell at which an expanding edge gets no correction, applied to alpha after the
# limiter, i.e. to the whole correction (0: off); fct_comp_region: parts of the bubble where only
# compressive edges are corrected ("" off, e.g. "wall")
_FCT_EXP = float(_case.get("fct_exp", 0.))
# fct_exp_pre: the same cap, but on the advective antidiffusive fluxes only and before the limiter (0: off;
# the redesigned step uses 0.02). Without fct_acoustic the two give the same runs on the M2 hybrid.
_FCT_EXP_PRE = float(_case.get("fct_exp_pre", 0.))
_FCT_COMP_REGION = str(_case.get("fct_comp_region", ""))
# fct_relax: widening of the bounds at smooth extrema, in units of the minmod second difference (0: off)
_FCT_RELAX = float(_case.get("fct_relax", 0.))
# fct_acoustic: sound-speed bound c of the acoustic dissipation added to the low-order step (0: off; 1: the
# speed of light, safe for any equation of state)
_FCT_ACOUSTIC = float(_case.get("fct_acoustic", 0.))
# fct_admissible: kappa of the admissibility limiter (0: off; the default of human_redable's programs since
# 13 Dec 2026 is 0.5): after the limiter, one factor per edge for both fluxes, so that q = tau - V_T(phi, 0) - |Z|
# of each cell keeps at least kappa times its value before the correction (TimeStep::keep_admissible in
# human_redable/src/evolution.cpp; verification/experiments/fct_admissible)
_FCT_ADMISSIBLE = float(_case.get("fct_admissible", 0.))
_adm_cuts = 0                              # edge-steps cut by it
# fct_limiter: 0 (default) Zalesak's limiter (fct_increments below); 1 limit_fluxes of the Cflux_corrected_transport.pyx
# of 16 Dec 2026 (fct_acoustic/limiter_1216, built as the module Cflux_corrected_transport_1216 by
# fct_acoustic/scripts/build_limiter_1216.py and imported from FF_LIMITER_1216, default %TEMP%/ff_lstable/pyx/lib),
# given the same edge fluxes, the state at t after the low-order source (the EXPERIMENTAL block below), v at t and
# the low-order solution. fct_limiter_passes: its calls per step (default 1; more: until its check() finds no flux
# moved, at the precision of run.py's loop, each call on what the earlier ones left)
_FCT_LIMITER = int(_case.get("fct_limiter", 0))
_FCT_LIMITER_PASSES = int(_case.get("fct_limiter_passes", 1))
if _FCT_LIMITER == 1:
    import sys as _sys
    import tempfile as _tempfile
    _sys.path.insert(0, _os.environ.get("FF_LIMITER_1216", _os.path.join(_tempfile.gettempdir(), "ff_lstable", "pyx", "lib")))
    import Cflux_corrected_transport_1216 as _lim1216
    print(f"[run_fct2] limiter of 16 Dec 2026: {_lim1216.__file__}, passes {_FCT_LIMITER_PASSES}", flush=True)
elif _FCT_LIMITER != 0:
    raise ValueError(f"fct_limiter = {_FCT_LIMITER}: 0 or 1")
# per variable, over the run, edges with f != 0 after the limiter: edge-steps, with alpha < 1, with alpha = 0, sum |f|,
# sum |(1 - alpha) f| (the flux the limiter held back); passes of the 16 Dec limiter
_lim_stats = {u: [0, 0, 0, 0., 0.] for u in ("tau", "Z")}
_lim_passes = [0, 0]                       # calls, steps
_fct_violation = {"tau": 0.0, "Z": 0.0}   # largest bound violation / max |u| over the run (fct_check)
_fct_nchecked = 0                          # steps checked (fct_check)
print(f"[run_fct2] variant: ho={_FCT_HO} alpha={_FCT_ALPHA or 'limiter'} bound={_FCT_BOUND} prelim={_FCT_PRELIM} region={_FCT_REGION} failsafe={_FCT_FAILSAFE or None}/{_FCT_FS_FACTOR}/{_FCT_FS_ITERS}/{_FCT_FS_TOL} exp={_FCT_EXP} exp_pre={_FCT_EXP_PRE} comp_region={_FCT_COMP_REGION or None} relax={_FCT_RELAX} acoustic={_FCT_ACOUSTIC} admissible={_FCT_ADMISSIBLE} "
      f"comp={_FCT_COMP} sync={_FCT_SYNC} skip={_FCT_SKIP} check={_FCT_CHECK} centred_fluxes={centred_fluxes}",
      flush=True)
# end: Importing parameters of the model.

# %% Importing initial values.
from initialization import phi, T, P, tau, Z, v
# end: Importing initial values.

# %% Import rescaled quantities.
#from scaled import GeV, tauZphi2Tpv_mod
# end: Import rescaled quantities.

# # %% Import matrices of the high order integration scheme.
#from matrices_high_order import sources_matrix as sm
from matrices_high_order import advection_matrix as ho_advection_matrix
from matrices_high_order import mass_matrix
# # end: Import matrices of the high order integration scheme.

# # %% Import matrices of the low order integration scheme.
from matrices_low_order_dynamically import advection
# # end: Import matrices of the low order integration scheme.

# %% Turning on html files generation from Cython.
from Cython.Compiler import Options
Options.annotate = True
Options.error_on_uninitialized = False
# end: Turning on html files generation from Cython.

# %% Import package for dynamical compilation of Cython code.
import pyximport
pyximport.install(inplace=True, language_level='3', build_in_temp=False)
# end: Import package for dynamical compilation of Cython code.

# %% Import evolution functions.
from Cevolution_functions import update_Tpv, evaluate_fluxes, evaluate_psi,\
    ho_update_taudot, ho_update_Zdot, update_phidot, lo_update_taudot, \
    lo_update_Zdot, lo_newton, lo_newton_fast
# end: Import evolution functions.

# %% Importing FCT variables.
from Cflux_corrected_transport import antidiffusive_matrix
#from flux_corrected_transport import Ubar
from Cflux_corrected_transport import trans_antidiffusive_matrix as trans_am
#from flux_corrected_transport import P_vectors
#from flux_corrected_transport import Q_values
#from flux_corrected_transport import R_values
from Cflux_corrected_transport import limit_fluxes
from Cflux_corrected_transport import prelimiting
# end: Importing FCT variable.

# %% Import potential derivatives.
from potential import dVTdT, d2VTdT2
# end: Import potential derivatives.

from Cpotential import dVTdphi, VT

# %% Importing characteristic variables.
#from characteristic_variables import T_matrices2
# end: Importing characteristic variables.

import csv

# EVOLUTION #
#plt.figure(1)
fig, axs = plt.subplots(4, 2)
fig.subplots_adjust(hspace=0.5)
fig.subplots_adjust(wspace=0.5)
# ------plotting
plt.xlim(0, 10)
#plt.rcParams["figure.dpi"] = 400
# plt.ylim(0,0.1)
fig.suptitle(r"$dr$ = " + "{:.1e}".format(dr / GeV**(-1)) + r"GeV$^{-1}$" + r", $dt$ = " +
             "{:.1e}".format(dt / GeV**(-1)) + r"GeV$^{-1}$" + r', $\eta=$' + str(eta))
axs[0, 0].set_ylabel(r'$\phi$')
axs[1, 0].set_ylabel(r'$v$')
axs[2, 0].set_ylabel(r'$Z$')
axs[3, 0].set_ylabel(r'$\tau$')
axs[3, 0].set_xlabel(r'$\xi$')

axs[0, 1].set_ylabel(r'$\psi$')
axs[1, 1].set_ylabel(r'$T$')
axs[2, 1].set_ylabel(r'$p$')
axs[3, 1].set_ylabel(r'$c_s$')
axs[3, 1].set_xlabel(r'$\xi$')

axs[0, 0].set_xlim(0, 1)
axs[1, 0].set_xlim(0, 1)
axs[2, 0].set_xlim(0, 1)
axs[3, 0].set_xlim(0, 1)

axs[0, 1].set_xlim(0, 1)
axs[1, 1].set_xlim(0, 1)
axs[2, 1].set_xlim(0, 1)
axs[3, 1].set_xlim(0, 1)

fig_diag, axs_diag = plt.subplots(3, 2)
fig_diag.subplots_adjust(hspace=0.5)
fig_diag.subplots_adjust(wspace=0.5)

#axs_diag[0, 0].set_ylabel(r'$\alpha 1_{-1}$')
#axs_diag[1, 0].set_ylabel(r'$\alpha 1_{0}$')
#axs_diag[2, 0].set_ylabel(r'$\alpha 1_{1}$')
#axs_diag[2, 0].set_xlabel(r'$r$')

#axs_diag[0, 1].set_ylabel(r'$\alpha 2_{-1}$')
#axs_diag[1, 1].set_ylabel(r'$\alpha 2_{0}$')
#axs_diag[2, 1].set_ylabel(r'$\alpha 2_{1}$')
#axs_diag[2, 1].set_xlabel(r'$r$')

axs_diag[0, 0].set_ylabel(r'$F\tau_{-1}$')
axs_diag[1, 0].set_ylabel(r'$F\tau_{0}$')
axs_diag[2, 0].set_ylabel(r'$F\tau 1_{1}$')
axs_diag[2, 0].set_xlabel(r'$r$')

axs_diag[0, 1].set_ylabel(r'$FZ_{-1}$')
axs_diag[1, 1].set_ylabel(r'$FZ_{0}$')
axs_diag[2, 1].set_ylabel(r'$FZ_{1}$')
axs_diag[2, 1].set_xlabel(r'$r$')

axs_diag[0, 0].set_xlim(0, 1)
axs_diag[1, 0].set_xlim(0, 1)
axs_diag[2, 0].set_xlim(0, 1)

axs_diag[0, 1].set_xlim(0, 1)
axs_diag[1, 1].set_xlim(0, 1)
axs_diag[2, 1].set_xlim(0, 1)

#axs_diag[0, 0].set_ylim(0, 1)
#axs_diag[1, 0].set_ylim(0, 1)
#axs_diag[2, 0].set_ylim(0, 1)

#axs_diag[0, 1].set_ylim(0, 1.)
#axs_diag[1, 1].set_ylim(0, 1.)
#axs_diag[2, 1].set_ylim(0, 1.)

psteps = 500
nsteps = 100000

# initial values
phidot = np.zeros((N + 1, ), dtype=float)
phi_H, tau_H, Z_H = cp.deepcopy(phi), cp.deepcopy(tau), cp.deepcopy(Z)
T_H, v_H, P_H = cp.deepcopy(T), cp.deepcopy(v), cp.deepcopy(P)
q_H = np.zeros(r.size)
phidot_H, taudot_H, Zdot_H = np.zeros(r.size), np.zeros(r.size), np.zeros(r.size)
psi_H = np.zeros(r.size)

phi_L, tau_L, Z_L = cp.deepcopy(phi), cp.deepcopy(tau), cp.deepcopy(Z)
T_L, v_L, P_L = cp.deepcopy(T), cp.deepcopy(v), cp.deepcopy(P)
q_L = np.zeros(r.size)
phidot_L, taudot_L, Zdot_L = np.zeros(r.size), np.zeros(r.size), np.zeros(r.size)
psi_L = np.zeros(r.size)

Ftau_H = np.ndarray((N, ), dtype=float)
FZ_H = np.ndarray((N, ), dtype=float)

taudot_H = np.ndarray((N + 1, ), dtype=float)
Gtau_H = np.ndarray((N + 1, ), dtype=float)

Zdot_H = np.ndarray((N + 1, ), dtype=float)
GZ_H = np.ndarray((N + 1, ), dtype=float)

Ftau_L = np.ndarray((N + 1, ), dtype=float)
FZ_L = np.ndarray((N + 1, ), dtype=float)

taudot_L = np.ndarray((N + 1, ), dtype=float)
Gtau_L = np.ndarray((N + 1, ), dtype=float)

Zdot_L = np.ndarray((N + 1, ), dtype=float)
GZ_L = np.ndarray((N + 1, ), dtype=float)

tautemp_L = np.ndarray((N + 1, ), dtype=float)
Ztemp_L = np.ndarray((N + 1, ), dtype=float)
phitemp_L = np.ndarray((N + 1, ), dtype=float)

tau_old = np.ndarray((N + 1, ), dtype=float)
Z_old = np.ndarray((N + 1, ), dtype=float)
v_old = np.ndarray((N + 1, ), dtype=float)

#Tf_L = np.zeros((2*N, 2*N), dtype=float)
Tf_L_banded = np.zeros((7, 2*N), dtype=float)

cs2 = np.ndarray((N + 1, ), dtype=float)

antidiffusive_flux_Z = np.ndarray((N + 1, 3), dtype=float)
antidiffusive_flux_tau = np.ndarray((N + 1, 3), dtype=float)
A1_prim = np.ndarray((N + 1, 3), dtype=float)
A2_prim = np.ndarray((N + 1, 3), dtype=float)
alpha_limiter1 = np.ones((N + 1, 3), dtype=float)
alpha_limiter2 = np.ones((N + 1, 3), dtype=float)
limited_flux_tau = np.zeros((N + 1, 3), dtype=float)
limited_flux_Z = np.zeros((N + 1, 3), dtype=float)

precision = 1.e-16
n_run = 1


def lo_flux_rows(K, F):
    """Rows 0..N-1 of the low-order advection matrix K times F, in the operation order of
    lo_update_taudot: K[j][-1] F[j-1] + K[j][0] F[j] + K[j][1] F[j+1] (row 0 without the j-1 term,
    row N-1 without the j+1 term)."""
    out = np.empty(N)
    out[0] = K[0][0] * F[0] + K[0][1] * F[1]
    out[1:N-1] = K[1:N-1, -1] * F[0:N-2] + K[1:N-1, 0] * F[1:N-1] + K[1:N-1, 1] * F[2:N]
    out[N-1] = K[N-1][-1] * F[N-2] + K[N-1][0] * F[N-1]
    return out


def relaxed_bounds(u, relax):
    """Bounds of cell i: extrema of u over cells i - 1, i, i + 1, widened at smooth extrema. m_i, the
    minmod of the second differences of u at i - 1, i, i + 1, is nonzero only where u curves the same way
    over five cells (a smooth extremum or bend, |m_i| = O(dr^2)); there the upper bound is raised by
    relax |m_i| if u is concave (m_i < 0) and the lower bound lowered if it is convex, so the limiter
    does not clip smooth peaks. Noise and jumps change the sign of the second difference: no widening."""
    umax, umin = u.copy(), u.copy()
    umax[1:] = np.maximum(umax[1:], u[:-1])
    umax[:-1] = np.maximum(umax[:-1], u[1:])
    umin[1:] = np.minimum(umin[1:], u[:-1])
    umin[:-1] = np.minimum(umin[:-1], u[1:])
    if relax > 0.:
        d2 = np.zeros(u.size)
        d2[1:-1] = u[2:] - 2. * u[1:-1] + u[:-2]
        a, b, c = np.zeros(u.size), d2, np.zeros(u.size)
        a[1:], c[:-1] = d2[:-1], d2[1:]
        same = ((a > 0.) & (b > 0.) & (c > 0.)) | ((a < 0.) & (b < 0.) & (c < 0.))
        m = np.where(same, np.sign(b) * np.minimum(np.minimum(np.abs(a), np.abs(b)), np.abs(c)), 0.)
        umax = umax + relax * np.maximum(-m, 0.)
        umin = umin - relax * np.maximum(m, 0.)
    return umax, umin


def fct_increments(f, u, M, bound_scale=1., relax=0.):
    """Zalesak's limiter, one pass, for antidiffusive fluxes f[e] between cells e and e + 1
    (e = 0..N-2; f[e] is added to M u of cell e and subtracted from cell e + 1). The bounds of cell i
    are the extrema of u over cells i - 1, i, i + 1 (times bound_scale), so that u + increment / M stays
    within them. Returns the increments of M u per cell, which sum to zero edge by edge, and the edge
    coefficients alpha in [0, 1]. relax > 0 widens the bounds at smooth extrema (relaxed_bounds)."""
    umax, umin = relaxed_bounds(u, relax)
    fp, fm = np.maximum(f, 0.), np.minimum(f, 0.)
    Pp, Pm = np.zeros(u.size), np.zeros(u.size)      # sums of the positive / negative fluxes into a cell
    Pp[:-1] += fp
    Pp[1:] -= fm
    Pm[:-1] += fm
    Pm[1:] -= fp
    Qp, Qm = bound_scale * M * (umax - u), bound_scale * M * (umin - u)
    Rp, Rm = np.ones(u.size), np.ones(u.size)
    i = Pp > 0.
    Rp[i] = np.minimum(1., Qp[i] / Pp[i])
    i = Pm < 0.
    Rm[i] = np.minimum(1., Qm[i] / Pm[i])
    alpha = np.where(f >= 0., np.minimum(Rp[:-1], Rm[1:]), np.minimum(Rm[:-1], Rp[1:]))
    g = alpha * f
    d = np.zeros(u.size)
    d[:-1] += g
    d[1:] -= g
    return d, alpha

# loop over time
for k in tqdm(range(nsteps)):
    t = k * dt
    # ############# HIGH ORDER ##################
    # ------ update variables
    evaluate_psi(phi_H, psi_H)
    evaluate_psi(P_H, q_H)
    evaluate_fluxes(tau_H, Z_H, P_H, v_H, Ftau_H, FZ_H)
    ho_update_taudot(phi_H, phidot_H, psi_H, T_H, v_H, Ftau_H, taudot_H, Gtau_H)
    ho_update_Zdot(phi_H, phidot_H, psi_H, T_H, P_H, v_H, q_H, FZ_H, Zdot_H, GZ_H)

    # ------tau, Z evolution (temporary values)
    tau_temp = tau_H - 0.5 * dt * taudot_H
    Z_temp = Z_H - 0.5 * dt * Zdot_H

    # ------phi evolution (half step)
    phi_H += 0.5 * dt * phidot_H

    # ------ update variables
    update_Tpv(T_H, P_H, v_H, phi_H, tau_temp, Z_temp)
    # Ptilde_H = ptilde(phi_H, T_H)
    evaluate_psi(P_H, q_H)
    evaluate_fluxes(tau_H, Z_H, P_H, v_H, Ftau_H, FZ_H)

    phidot_H_old = cp.deepcopy(phidot_H)
    update_phidot(phi_H, phidot_H, psi_H, v_H, T_H)
    phidot_H_mean = (phidot_H + phidot_H_old) / 2
    evaluate_psi(phi_H, psi_H)
    # field and its gradient at t + dt/2, kept for the end-of-step source correction
    phi_half = cp.deepcopy(phi_H)
    psi_half = cp.deepcopy(psi_H)
    
    ho_update_taudot(phi_H, phidot_H_mean, psi_H, T_H, v_H, Ftau_H, taudot_H, Gtau_H)
    ho_update_Zdot(phi_H, phidot_H_mean, psi_H, T_H, P_H, v_H, q_H, FZ_H, Zdot_H, GZ_H)

    #------tau, Z evolution (full step)
    #tau_H -= dt * taudot_H # Not needed when FCT used.
    #Z_H -= dt * Zdot_H # Not needed when FCT used.

    # ------phi evolution (half step)
    phi_H += 0.5 * dt * phidot_H
    
    # ################LOW ORDER##################
    update_Tpv(T_L, P_L, v_L, phi_L, tau_L, Z_L)
    # Ptilde_L = ptilde(phi_L, T_L)
    evaluate_psi(P_L, q_L)
    # low-order fluid variables at t, kept for the end-of-step source correction
    T_n, P_n, v_n = cp.deepcopy(T_L), cp.deepcopy(P_L), cp.deepcopy(v_L)
    Ftau_L = tau_L + P_L
    FZ_L = cp.deepcopy(Z_L)
    
    v_old = cp.deepcopy(v_L)
    tau_old = cp.deepcopy(tau_L)
    Z_old = cp.deepcopy(Z_L)

    # ------ update variables
    KL = advection(v_L)
    #print(sum(abs(KL[:,-1]) + abs(KL[:,-1])) < sum(abs(KL[:,0])))
    evaluate_psi(phi_L, psi_L)
    lo_update_taudot(phi_L, phidot_L, psi_L, T_L, v_L, Ftau_L, KL, taudot_L, Gtau_L)
    lo_update_Zdot(phi_L, phidot_L, psi_L, T_L, P_L, v_L, q_L, FZ_L, KL, Zdot_L, GZ_L)

    # ------phi evolution (half step)
    phi_L += 0.5 * dt * phidot_L

    # ------tau, Z evolution (half step)
    tau_L -= 0.5 * dt * taudot_L
    Z_L -= 0.5 * dt * Zdot_L

    #update_Tpv(T_L, P_L, v_L, phi_L, tau_L, Z_L) # TODO: Check if this should be here.
    update_phidot(phi_L, phidot_L, psi_L, v_L, T_L)

    # ------phi evolution (half step)
    phi_L += 0.5 * dt * phidot_L

    # ------tau, Z evolution (half step)
    tau_L -= 0.5 * dt * taudot_L
    Z_L -= 0.5 * dt * Zdot_L
    
    antidiffusive_matrix(KL, FZ_H, FZ_L, dt, antidiffusive_flux_Z)
    antidiffusive_matrix(KL, Ftau_H, Ftau_L, dt, antidiffusive_flux_tau)
    
    prelimiting(antidiffusive_flux_tau, tau_L)
    prelimiting(antidiffusive_flux_Z, Z_L)
    
    tau_H = cp.deepcopy(tau_L)
    Z_H = cp.deepcopy(Z_L)
    
    ###########################################################################
    ########################## EXPERIMENTAL!!!!   #############################
    ###########################################################################
    tau[0] -= dt * Gtau_L[0] / mass_matrix[0]
    Z[0] -= dt * GZ_L[0] / mass_matrix[0]
    
    for i in range(1, N-1):
        tau[i] -= dt * Gtau_L[i] / mass_matrix[i]
        Z[i] -= dt * GZ_L[i] / mass_matrix[i]
        
    tau[N-1] -= dt * Gtau_L[N-1] / mass_matrix[N-1]
    Z[N-1] -= dt * GZ_L[N-1] / mass_matrix[N-1]
    ###########################################################################
    
    for m in range(0):
        limit_fluxes(antidiffusive_flux_tau, antidiffusive_flux_Z,
                 tau, Z, phi, v,
                 tau_H, Z_H, phi_L,# tau_bar, Z_bar, phi_bar,
                 alpha_limiter1, alpha_limiter2,
                 limited_flux_tau, limited_flux_Z, dr, dt)
    
        tau_H[0] = tau_H[0] + (-dt * (Gtau_H[0] - Gtau_L[0]) +
                           limited_flux_tau[0][0] +
                           limited_flux_tau[0][1]) / mass_matrix[0]
        Z_H[0] = Z_H[0] + (-dt * (GZ_H[0] - GZ_L[0]) +
                       limited_flux_Z[0][0] +
                       limited_flux_Z[0][1]) / mass_matrix[0]
                       
        for i in range(1, N-1):
            tau_H[i] += (limited_flux_tau[i][-1] +
                         limited_flux_tau[i][0] +
                         limited_flux_tau[i][1]) / mass_matrix[i]
            Z_H[i] += (limited_flux_Z[i][-1] +
                           limited_flux_Z[i][0] +
                           limited_flux_Z[i][1]) / mass_matrix[i]
        tau_H[N-1] += (limited_flux_tau[N-1][-1] +
                       limited_flux_tau[N-1][0]) / mass_matrix[N-1]
        Z_H[N-1] += (limited_flux_Z[N-1][0] +
                     limited_flux_Z[N-1][-1]) / mass_matrix[N-1]
        
        antidiffusive_flux_tau -= limited_flux_tau
        antidiffusive_flux_Z -= limited_flux_Z
        # print("limited_flux_tau =", limited_flux_tau)
        # print("limited_flux_Z =", limited_flux_Z)
        # print("m= ", m)
        if(np.sum(limited_flux_tau**2) < precision * np.sum(antidiffusive_flux_tau**2) and
           np.sum(limited_flux_Z**2) < precision * np.sum(antidiffusive_flux_Z**2)):
            break
        
    # End-of-step source correction: replace the low-order sources by sources evaluated with the
    # field at t + dt/2 and the averaged phidot (as before) but with T, v, p and d_r p from the
    # low-order solution averaged over t and t + dt. Evaluating them on the high-order half-step
    # state instead carried its grid-scale errors into the fluid and made some runs blow up
    # (docs/code_summary.pdf, Sec. 6.7; previous version: verification/experiments/run_original.py).
    T_new, P_new, v_new = cp.deepcopy(T_L), cp.deepcopy(P_L), cp.deepcopy(v_L)
    update_Tpv(T_new, P_new, v_new, phi_H, tau_L, Z_L)
    T_mid, P_mid, v_mid = 0.5 * (T_n + T_new), 0.5 * (P_n + P_new), 0.5 * (v_n + v_new)
    q_mid = np.zeros(r.size)
    evaluate_psi(P_mid, q_mid)
    Gtau_B, GZ_B = np.ndarray((N + 1, )), np.ndarray((N + 1, ))
    ho_update_taudot(phi_half, phidot_H_mean, psi_half, T_mid, v_mid, Ftau_H, np.ndarray((N + 1, )), Gtau_B)
    ho_update_Zdot(phi_half, phidot_H_mean, psi_half, T_mid, P_mid, v_mid, q_mid, FZ_H, np.ndarray((N + 1, )), GZ_B)
    tau_H[:N] += -dt * (Gtau_B[:N] - Gtau_L[:N]) / mass_matrix[:N]
    Z_H[:N] += -dt * (GZ_B[:N] - GZ_L[:N]) / mass_matrix[:N]
    if centred_fluxes:
        # End-of-step flux correction (parameters.centred_fluxes): replace the low-order fluxes at t
        # by fluxes with tau + p, Z and the advection matrix (velocity, upwind diffusion) averaged
        # over t and t + dt, as above for the sources; the fluid update becomes a Heun step. Without
        # it the fluxes are forward Euler while d_r p is centred, which amplifies sound waves in
        # plasma at rest (growth rate c_s^2 dt / (4 dr^2); docs/code_summary.pdf, Sec. 6.8).
        Ftau_mid = 0.5 * (Ftau_L + (tau_L + P_new))
        FZ_mid = 0.5 * (FZ_L + Z_L)
        KL_mid = advection(v_mid)
        tau_H[:N] += -dt * (lo_flux_rows(KL_mid, Ftau_mid) - lo_flux_rows(KL, Ftau_L)) / mass_matrix[:N]
        Z_H[:N] += -dt * (lo_flux_rows(KL_mid, FZ_mid) - lo_flux_rows(KL, FZ_L)) / mass_matrix[:N]
    if _FCT_ACOUSTIC > 0.:
        # Acoustic dissipation of the low-order step (fct_acoustic = c): the low-order step damps sound only
        # through its advective dissipation, proportional to |v|, so the limiter's bounds from it allow
        # acoustic ringing. Add, on every edge, the dissipation of a Rusanov flux for the largest
        # characteristic speed (|v| + c) / (1 + |v| c) minus the |v| already there, acting on tau and Z of
        # the state at t; FCT gives it back as an antidiffusive flux (below), so alpha = 1 is unchanged.
        _va = np.abs(v_old[:N])
        _lam = (_va + _FCT_ACOUSTIC) / (1. + _va * _FCT_ACOUSTIC)
        _d_ac = 0.5 * r[1:N] ** 2 * np.maximum(np.maximum(_lam[:-1], _lam[1:]) - np.maximum(_va[:-1], _va[1:]), 0.)
        g_ac_tau = dt * _d_ac * (tau_old[1:N] - tau_old[:N-1])
        g_ac_Z = dt * _d_ac * (Z_old[1:N] - Z_old[:N-1])
        tau_H[:N-1] += g_ac_tau / mass_matrix[:N-1]
        tau_H[1:N] -= g_ac_tau / mass_matrix[1:N]
        Z_H[:N-1] += g_ac_Z / mass_matrix[:N-1]
        Z_H[1:N] -= g_ac_Z / mass_matrix[1:N]
    if fct:
        # Flux-corrected transport (this driver): add the antidiffusive fluxes -dt (K_H F_H - K_L F_L),
        # the edge-wise differences between high-order (central) and low-order (upwind) fluxes, limited
        # so that tau and Z of each cell stay within the range of the step's low-order solution over the
        # cell and its two neighbours (Zalesak's limiter, one pass). Low-order fluxes: those this step
        # used (with centred_fluxes the averaged ones); high-order fluxes: (tau + p) v and Z v of the
        # state averaged over t and t + dt, the state fix B evaluates the sources with.
        if centred_fluxes:
            K_lo, Ftau_lo, FZ_lo = KL_mid, Ftau_mid, FZ_mid
        else:
            Ftau_mid = 0.5 * (Ftau_L + (tau_L + P_new))
            FZ_mid = 0.5 * (FZ_L + Z_L)
            K_lo, Ftau_lo, FZ_lo = KL, Ftau_L, FZ_L
        if _FCT_HO == "predictor":   # variant: the high-order step's own midpoint state
            Ftau_ho, FZ_ho = (tau_temp + P_H) * v_H, Z_temp * v_H
        else:
            Ftau_ho, FZ_ho = Ftau_mid * v_mid, FZ_mid * v_mid
        A_tau, A_Z = np.zeros((N + 1, 3)), np.zeros((N + 1, 3))
        antidiffusive_matrix(K_lo, Ftau_ho, Ftau_lo, dt, A_tau)
        antidiffusive_matrix(K_lo, FZ_ho, FZ_lo, dt, A_Z)
        # one number per edge (A[e][1] = -A[e+1][-1] up to rounding), so the correction conserves exactly
        f_tau, f_Z = A_tau[:N-1, 1].copy(), A_Z[:N-1, 1].copy()
        if _FCT_EXP_PRE > 0.:
            # expansion cap on the advective antidiffusion only, before the limiter: f times
            # max(0, 1 - dv / fct_exp_pre) on an edge across which the time-averaged v rises by dv > 0
            _capf = np.clip(1. - (v_mid[1:N] - v_mid[:N-1]) / _FCT_EXP_PRE, 0., 1.)
            f_tau *= _capf
            f_Z *= _capf
        if _FCT_ACOUSTIC > 0.:   # give back the acoustic dissipation of the low-order step
            f_tau -= g_ac_tau
            f_Z -= g_ac_Z
        # prelimiting: drop a flux that points down the gradient of the low-order solution (diffusive)
        if _FCT_PRELIM:
            f_tau[f_tau * (tau_H[:N-1] - tau_H[1:N]) < 0.] = 0.
            f_Z[f_Z * (Z_H[:N-1] - Z_H[1:N]) < 0.] = 0.
        if _FCT_COMP:   # antidiffusion only on compressive edges (v falls outward)
            _expanding = v_mid[1:N] >= v_mid[:N-1]
            f_tau[_expanding] = 0.
            f_Z[_expanding] = 0.
        if _FCT_SKIP:   # no correction on the first edges
            f_tau[:_FCT_SKIP] = 0.
            f_Z[:_FCT_SKIP] = 0.
        if _FCT_REGION != "all":   # correct only edges in the listed parts of the bubble
            _pb = np.max(phi_half[:N])
            _plo = np.minimum(phi_half[:N-1], phi_half[1:N]) / _pb
            _phi_ = np.maximum(phi_half[:N-1], phi_half[1:N]) / _pb
            _keep = np.zeros(N - 1, dtype=bool)
            for _part in _FCT_REGION.split("+"):
                if _part == "sym":
                    _keep |= _phi_ < 0.01
                elif _part == "broken":
                    _keep |= _plo > 0.99
                elif _part == "wall":
                    _keep |= (_phi_ >= 0.01) & (_plo <= 0.99)
                else:
                    raise ValueError(f"fct_region: unknown part {_part!r}")
            f_tau[~_keep] = 0.
            f_Z[~_keep] = 0.
        if _FCT_SYNC:   # one alpha for tau and Z
            _, a_t = fct_increments(f_tau, tau_H[:N], mass_matrix[:N], _FCT_BOUND, _FCT_RELAX)
            _, a_z = fct_increments(f_Z, Z_H[:N], mass_matrix[:N], _FCT_BOUND, _FCT_RELAX)
            alpha_tau = alpha_Z = np.minimum(a_t, a_z)
            g_t, g_z = alpha_tau * f_tau, alpha_Z * f_Z
            d_tau, d_Z = np.zeros(N), np.zeros(N)
            d_tau[:-1] += g_t
            d_tau[1:] -= g_t
            d_Z[:-1] += g_z
            d_Z[1:] -= g_z
        elif _FCT_ALPHA in ("0", "1"):   # no limiter: alpha = 0 or 1 on every edge
            a = float(_FCT_ALPHA)
            d_tau, d_Z = np.zeros(N), np.zeros(N)
            d_tau[:-1] += a * f_tau
            d_tau[1:] -= a * f_tau
            d_Z[:-1] += a * f_Z
            d_Z[1:] -= a * f_Z
            alpha_tau, alpha_Z = np.full(N - 1, a), np.full(N - 1, a)
        elif _FCT_LIMITER == 1:
            # the limiter of 16 Dec 2026, on the same edge fluxes: A[e, 1] = f_e (into node e) and A[e + 1, -1] = -f_e.
            # Its arguments as in run.py's loop: tau, Z of the state at t after the low-order source (EXPERIMENTAL block
            # above), v at t, and the solution it corrects (tau_L, Z_L: here the low-order solution tau_H, Z_H). It
            # subtracts the limited fluxes from A itself. With more passes each call gets what the earlier ones left,
            # and the solution with their fluxes added (its apply_fluxes), until its check() finds no flux moved.
            _At, _AZ = np.zeros((N + 1, 3)), np.zeros((N + 1, 3))
            _At[:N-1, 1], _At[1:N, -1] = f_tau, -f_tau
            _AZ[:N-1, 1], _AZ[1:N, -1] = f_Z, -f_Z
            _a1, _a2, _l1, _l2 = (np.zeros((N + 1, 3)) for _ in range(4))
            _tw, _zw = tau_H.copy(), Z_H.copy()
            g_t, g_z = np.zeros(N - 1), np.zeros(N - 1)   # the limited flux of each edge, summed over the passes
            for _p in range(_FCT_LIMITER_PASSES):
                _l1[:], _l2[:] = 0., 0.
                _lim1216.limit_fluxes(_At, _AZ, tau, Z, phi, v, _tw, _zw, phi_L, _a1, _a2, _l1, _l2, dr, dt)
                g_t += _l1[:N-1, 1]
                g_z += _l2[:N-1, 1]
                _lim_passes[0] += 1
                if _FCT_LIMITER_PASSES == 1:
                    break
                _lim1216.apply_fluxes(_tw, _zw, _l1, _l2, mass_matrix)
                if _lim1216.check(_tw, _zw, _At, _AZ, _l1, _l2, mass_matrix, precision):
                    break
            _lim_passes[1] += 1
            _nz_t, _nz_z = f_tau != 0., f_Z != 0.
            alpha_tau = np.where(_nz_t, g_t / np.where(_nz_t, f_tau, 1.), 1.)
            alpha_Z = np.where(_nz_z, g_z / np.where(_nz_z, f_Z, 1.), 1.)
            d_tau, d_Z = np.zeros(N), np.zeros(N)
            d_tau[:-1] += g_t
            d_tau[1:] -= g_t
            d_Z[:-1] += g_z
            d_Z[1:] -= g_z
        else:
            d_tau, alpha_tau = fct_increments(f_tau, tau_H[:N], mass_matrix[:N], _FCT_BOUND, _FCT_RELAX)
            d_Z, alpha_Z = fct_increments(f_Z, Z_H[:N], mass_matrix[:N], _FCT_BOUND, _FCT_RELAX)
        for _u, _f, _al in (("tau", f_tau, alpha_tau), ("Z", f_Z, alpha_Z)):   # the limiter's statistics
            _nz = _f != 0.
            _s = _lim_stats[_u]
            _s[0] += int(_nz.sum())
            _s[1] += int((_nz & (_al < 1.)).sum())
            _s[2] += int((_nz & (_al == 0.)).sum())
            _s[3] += float(np.abs(_f).sum())
            _s[4] += float((np.abs(_f) * (1. - _al))[_nz].sum())
        if _FCT_EXP > 0. or _FCT_COMP_REGION:
            # Expansion caps (entropy fix): keep low-order dissipation where the flow expands steeply.
            # fct_exp: alpha <= 1 - dv / fct_exp on an edge across which v rises by dv > 0 (dv of the
            # time-averaged v); smooth expansions have dv = O(dr), so the cap tends to 1 as dr -> 0.
            # fct_comp_region: in these parts of the bubble ("wall", ...), no correction on expanding edges.
            # Lowering alpha after the limiter keeps every cell within its bounds.
            _dv = v_mid[1:N] - v_mid[:N-1]
            _cap = np.ones(N - 1)
            if _FCT_EXP > 0.:
                _cap = np.minimum(_cap, np.clip(1. - _dv / _FCT_EXP, 0., 1.))
            if _FCT_COMP_REGION:
                _pb = np.max(phi_half[:N])
                _plo = np.minimum(phi_half[:N-1], phi_half[1:N]) / _pb
                _phi_ = np.maximum(phi_half[:N-1], phi_half[1:N]) / _pb
                _in = np.zeros(N - 1, dtype=bool)
                for _part in _FCT_COMP_REGION.split("+"):
                    _in |= {"sym": _phi_ < 0.01, "broken": _plo > 0.99,
                            "wall": (_phi_ >= 0.01) & (_plo <= 0.99), "all": np.ones(N - 1, dtype=bool)}[_part]
                _cap[_in & (_dv >= 0.)] = 0.
            alpha_tau, alpha_Z = np.minimum(alpha_tau, _cap), np.minimum(alpha_Z, _cap)
            g_t, g_z = alpha_tau * f_tau, alpha_Z * f_Z
            d_tau, d_Z = np.zeros(N), np.zeros(N)
            d_tau[:-1] += g_t
            d_tau[1:] -= g_t
            d_Z[:-1] += g_z
            d_Z[1:] -= g_z
        if _FCT_ADMISSIBLE > 0.:
            # Admissibility limiter (fct_admissible = kappa), in the operation order of field_fluid: a plasma
            # state exists only where q = tau - V_T(phi, 0) - |Z| > 0, which the separate bounds on tau and Z
            # do not keep. q is concave in (tau, Z), so each edge, its fluxes taken n times (n: the number of
            # edges of the cell), must keep q of each of its two cells >= kappa q_low on its own; one factor
            # for both fluxes, the smaller of the two cells' needs, 0 where q_low <= 0.
            g_t, g_z = alpha_tau * f_tau, alpha_Z * f_Z
            _vac = np.array([VT(phi_H[j], 0.) for j in range(N)])
            _ql = tau_H[:N] - _vac - np.abs(Z_H[:N])
            _n = np.full(N, 2.)
            _n[0] = _n[N - 1] = 1.
            def _factor(j, sign):   # j: one cell of each edge; sign +1 for cell e (gains g), -1 for cell e + 1
                _q = (tau_H[j] + sign * _n[j] * g_t / mass_matrix[j]) - _vac[j] - np.abs(Z_H[j] + sign * _n[j] * g_z / mass_matrix[j])
                with np.errstate(divide="ignore", invalid="ignore"):
                    _f = np.where(_q >= _FCT_ADMISSIBLE * _ql[j], 1., (1. - _FCT_ADMISSIBLE) * _ql[j] / (_ql[j] - _q))
                return np.where(_ql[j] > 0., _f, 0.)
            _fa, _fb = _factor(np.arange(N - 1), 1.), _factor(np.arange(1, N), -1.)
            _a = np.where(_fb < _fa, _fb, _fa)   # std::min(_fa, _fb)
            _cut = _a < 1.
            _adm_cuts += int(_cut.sum())
            g_t, g_z = np.where(_cut, g_t * _a, g_t), np.where(_cut, g_z * _a, g_z)
            alpha_tau, alpha_Z = np.where(_cut, alpha_tau * _a, alpha_tau), np.where(_cut, alpha_Z * _a, alpha_Z)
            d_tau, d_Z = np.zeros(N), np.zeros(N)
            d_tau[:-1] += g_t
            d_tau[1:] -= g_t
            d_Z[:-1] += g_z
            d_Z[1:] -= g_z
        if _FCT_FAILSAFE:
            # Failsafe limiting (Kuzmin, Moeller, Shadid, Shashkov, J. Comput. Phys. 229 (2010) 8766): the
            # corrected v (and/or T, p) of each cell must stay within the range of the low-order solution's
            # over the cell and its two neighbours. The fluxes on both edges of a cell that leaves it are
            # multiplied by fct_fs_factor (after fct_fs_iters passes: by 0) until no cell does.
            g_t, g_z = alpha_tau * f_tau, alpha_Z * f_Z
            # update_Tpv starts Newton from the T it is given: the same start for every evaluation, so an
            # uncorrected cell gets exactly its low-order values
            _Tl, _Pl, _vl = T_new.copy(), P_new.copy(), v_new.copy()
            update_Tpv(_Tl, _Pl, _vl, phi_H, tau_H, Z_H)
            _bounds = []
            for _c in _FCT_FAILSAFE.split("+"):
                _u = {"v": _vl, "T": _Tl, "p": _Pl}[_c][:N]
                _hi, _lo = _u.copy(), _u.copy()
                _hi[1:] = np.maximum(_hi[1:], _u[:-1])
                _hi[:-1] = np.maximum(_hi[:-1], _u[1:])
                _lo[1:] = np.minimum(_lo[1:], _u[:-1])
                _lo[:-1] = np.minimum(_lo[:-1], _u[1:])
                _tol = _FCT_FS_TOL * np.max(np.abs(_u))
                _bounds.append((_c, _hi + _tol, _lo - _tol))
            for _it in range(_FCT_FS_ITERS + N):
                d_tau, d_Z = np.zeros(N), np.zeros(N)
                d_tau[:-1] += g_t
                d_tau[1:] -= g_t
                d_Z[:-1] += g_z
                d_Z[1:] -= g_z
                _tauc, _Zc = tau_H.copy(), Z_H.copy()
                _tauc[:N] += d_tau / mass_matrix[:N]
                _Zc[:N] += d_Z / mass_matrix[:N]
                _Tc, _Pc, _vc = T_new.copy(), P_new.copy(), v_new.copy()
                update_Tpv(_Tc, _Pc, _vc, phi_H, _tauc, _Zc)
                _bad = np.zeros(N, dtype=bool)
                for _c, _hi, _lo in _bounds:
                    _x = {"v": _vc, "T": _Tc, "p": _Pc}[_c][:N]
                    _bad |= ~((_x <= _hi) & (_x >= _lo))   # also catches NaN
                if not _bad.any():
                    break
                _e = _bad[:-1] | _bad[1:]
                _fac = _FCT_FS_FACTOR if _it < _FCT_FS_ITERS else 0.
                g_t[_e] *= _fac
                g_z[_e] *= _fac
                _fs_stats["edges"] += int(_e.sum())
            _fs_stats["passes"] += _it + 1
            _fs_stats["steps"] += 1
            _nz_t, _nz_z = f_tau != 0., f_Z != 0.
            alpha_tau = np.where(_nz_t, g_t / np.where(_nz_t, f_tau, 1.), alpha_tau)
            alpha_Z = np.where(_nz_z, g_z / np.where(_nz_z, f_Z, 1.), alpha_Z)
        if _FCT_CHECK:   # the limiter's promise: each corrected value within the bounds of its cell
            for _name, _u, _d in (("tau", tau_H[:N], d_tau), ("Z", Z_H[:N], d_Z)):
                _hi, _lo = _u.copy(), _u.copy()
                _hi[1:] = np.maximum(_hi[1:], _u[:-1])
                _hi[:-1] = np.maximum(_hi[:-1], _u[1:])
                _lo[1:] = np.minimum(_lo[1:], _u[:-1])
                _lo[:-1] = np.minimum(_lo[:-1], _u[1:])
                _hi, _lo = _u + _FCT_BOUND * (_hi - _u), _u + _FCT_BOUND * (_lo - _u)
                _new = _u + _d / mass_matrix[:N]
                _excess = max(np.max(_new - _hi), np.max(_lo - _new))
                _scale = np.max(np.abs(_u))
                _v = _excess / _scale if _scale > 0. else _excess
                _fct_violation[_name] = max(_fct_violation[_name], _v if np.isfinite(_v) else np.inf)
            _fct_nchecked += 1
        tau_H[:N] += d_tau / mass_matrix[:N]
        Z_H[:N] += d_Z / mass_matrix[:N]
        # saved with the profiles (limiter1_*: tau, limiter2_*: Z; _m left edge, _p right edge of a cell)
        alpha_limiter1[:N-1, 1], alpha_limiter1[1:N, -1] = alpha_tau, alpha_tau
        alpha_limiter2[:N-1, 1], alpha_limiter2[1:N, -1] = alpha_Z, alpha_Z

    update_Tpv(T_H, P_H, v_H, phi_H, tau_H, Z_H)
    # Ptilde_H = ptilde(phi_H, T_H)
    evaluate_psi(P_H, q_H)
    tau_L = cp.deepcopy(tau_H)
    tau = cp.deepcopy(tau_H)
    Z_L = cp.deepcopy(Z_H)
    Z = cp.deepcopy(Z_H)
    phi_L = cp.deepcopy(phi_H)
    phi = cp.deepcopy(phi_H)
    phidot_L = cp.deepcopy(phidot_H)
    phidot = cp.deepcopy(phidot_H)
    T_L = cp.deepcopy(T_H)
    P_L = cp.deepcopy(P_H)
    # Ptilde_L = cp.deepcopy(Ptilde_H)
    v_L = cp.deepcopy(v_H)
    v = cp.deepcopy(v_H)
    
    
    # #########PLOTTING############
    colormap = plt.get_cmap('Blues')
    colors = colormap(k / nsteps)
    #colors = colormap(0.99)
    #print(k+1, "H: ", phi_H[0:20], v_H[0:20], T_H[0:20], P_H[0:20], Z_H[0:20], tau_H[0:20])
    #print(k+1, "L: ", phi_L[0], v_L[0], T_L[0], P_L[0])
    if((k+1) % psteps == 0):
        #cs2 = dVTdT(phi_H, T_H)/(T_H*d2VTdT2(phi_H,T_H))
        xi = r/t
        axs[0, 0].plot(xi / GeV**(-1), phi_H / GeV, c=colors)
        axs[1, 0].plot(xi / GeV**(-1), v_H / (GeV**4), c=colors)
        axs[2, 0].plot(xi / GeV**(-1), Z_H / GeV**4, c=colors)
        axs[3, 0].plot(xi / GeV**(-1), tau_H / GeV**4, c=colors)
        axs[0, 1].plot(xi / GeV**(-1), psi_H, c=colors)
        axs[1, 1].plot(xi / GeV**(-1), T_H / GeV, c=colors)
        axs[2, 1].plot(xi / GeV**(-1), P_H / GeV**4, c=colors)
        #axs[3, 1].plot(xi / GeV**(-1), cs2**(0.5), c=colors)
        # axs[0, 0].plot(r[:-2] / GeV**(-1), phi_H[:-2] / GeV, c=colors)
        # axs[1, 0].plot(r[:-2] / GeV**(-1), v_H[:-2] / (GeV**4), c=colors)
        # axs[2, 0].plot(r[:-2] / GeV**(-1), Z_H[:-2] / GeV**4, c=colors)
        # axs[3, 0].plot(r[:-2] / GeV**(-1), tau_H[:-2] / GeV**4, c=colors)
        # axs[0, 1].plot(r / GeV**(-1), psi_H, c=colors)
        # axs[1, 1].plot(r[:-2] / GeV**(-1), T_H[:-2] / GeV, c=colors)
        # axs[2, 1].plot(r[:-2] / GeV**(-1), P_H[:-2] / GeV**4, c=colors)
        # axs[3, 1].plot(r / GeV**(-1), cs2**(0.5), c=colors)
        plt.show()
        
        fig.savefig('benchmarks_data/point_'+str(index)+'/plots_new'+ str(k + 1) + '.pdf')
        #f = open('values_plasma/profiles'+str(n_run)+'/profile'+str(k+1)+'.csv', 'w')
        #writer = csv.writer(f)
        #for i_row in range(len(phi_H)):
        	#writer.writerow([r[i_row], phi_H[i_row], psi_H[i_row]])
        #f.close()
        #axs_diag[0, 0].plot(xi, alpha_limiter1[:, -1], c=colors)
        #axs_diag[0, 1].plot(xi, alpha_limiter2[:, -1], c=colors)
        #axs_diag[1, 0].plot(xi, alpha_limiter1[:, 0], c=colors)
        #axs_diag[1, 1].plot(xi, alpha_limiter2[:, 0], c=colors)
        #axs_diag[2, 0].plot(xi, alpha_limiter1[:, 1], c=colors)
        #axs_diag[2, 1].plot(xi, alpha_limiter2[:, 1], c=colors)
        #axs_diag[0, 0].plot(xi, limited_flux_tau[:, -1], c=colors)
        #axs_diag[0, 1].plot(xi, limited_flux_Z[:, -1], c=colors)
        #axs_diag[1, 0].plot(xi, limited_flux_tau[:, 0], c=colors)
        #axs_diag[1, 1].plot(xi, limited_flux_Z[:, 0], c=colors)
        #axs_diag[2, 0].plot(xi, limited_flux_tau[:, 1], c=colors)
        #axs_diag[2, 1].plot(xi, limited_flux_Z[:, 1], c=colors)
        #plt.savefig('plots_plasma1/plots_limiter' + str(k + 1) + '.pdf')
        np.savez_compressed('benchmarks_data/point_'+str(index)+'/profiles_step_new'+str(k+1),
                            r=r, xi=r/t, 
                            phi=phi_H, phidot = phidot_H, psi=psi_H, 
                            v=v_H, T=T_H, P=P_H, 
                            tau=tau_H, Z=Z_H, 
                            limiter1_m = alpha_limiter1[:, -1], 
                            limiter1_0 = alpha_limiter1[:, 0], 
                            limiter1_p = alpha_limiter1[:, 1], 
                            limiter2_m = alpha_limiter2[:, -1],
                            limiter2_0 = alpha_limiter2[:, 0],
                            limiter2_p = alpha_limiter2[:, 1])

if _FCT_CHECK:
    print(f"[run_fct] largest bound violation / max|u| over {_fct_nchecked} checked steps: "
          f"tau {_fct_violation['tau']:.2e}, Z {_fct_violation['Z']:.2e} (0: within the bounds at every step; "
          f"inf: a NaN or inf was met)", flush=True)

if _FCT_ADMISSIBLE > 0.:
    print(f"[run_fct2] admissibility limiter: {_adm_cuts} edge-steps cut", flush=True)

for _u, _s in _lim_stats.items():
    _lname = f"none, alpha = {_FCT_ALPHA}" if _FCT_ALPHA else ("16 Dec" if _FCT_LIMITER == 1 else "Zalesak")
    print(f"[run_fct2] limiter ({_lname}), {_u}: {_s[0]} edge-steps with f != 0, "
          f"{_s[1]} with alpha < 1, {_s[2]} with alpha = 0; held back sum|(1 - alpha) f| / sum|f| = "
          f"{_s[4] / _s[3] if _s[3] > 0. else float('nan'):.4g}", flush=True)
if _FCT_LIMITER == 1:
    print(f"[run_fct2] limiter of 16 Dec: {_lim_passes[0]} calls in {_lim_passes[1]} steps", flush=True)

if _FCT_FAILSAFE:
    print(f"[run_fct2] failsafe: {_fs_stats['steps']} steps, {_fs_stats['passes'] / max(_fs_stats['steps'], 1):.2f} passes "
          f"per step, {_fs_stats['edges'] / max(_fs_stats['steps'], 1):.2f} edge reductions per step", flush=True)
