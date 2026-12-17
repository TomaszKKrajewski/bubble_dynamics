"""run.py with the fluid advanced by its own high-order step only (experiment of 11 Dec 2026;
verification/README.md, "Flux-corrected transport"). run.py's high-order block computes tau_dot, Z_dot
at the half step (explicit midpoint rule, central fluxes) but leaves the full step commented out
("Not needed when FCT used"); here it is switched on, as in the original run_noFCT_HO.py, and the
low-order step, the limiter loop and the end-of-step corrections are removed. T, p, v are recovered
at the end of every step as in run.py. The field step is unchanged. Not a supported driver."""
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
centred_fluxes = bool(getattr(_parameters, "centred_fluxes", False))   # unused in this driver
# Case key (run_case.py sets VERIF_CASE): ho_flux "code" (default; fluxes (tau^n + p^(n+1/2)) v^(n+1/2),
# as in run.py's high-order block) or "midpoint" (tau, Z of the half step: (tau* + p*) v*).
import json as _json
import os as _os
with open(_os.environ["VERIF_CASE"], encoding="utf-8") as _fh:
    _HO_FLUX = _json.load(_fh).get("ho_flux", "code")
assert _HO_FLUX in ("code", "midpoint"), _HO_FLUX
print(f"[run_high_order] fluid: high-order step only, fluxes: {_HO_FLUX}", flush=True)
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

taudot_H = np.zeros((N + 1, ), dtype=float)   # this driver: zeros, so node N (never set) stays fixed
Gtau_H = np.ndarray((N + 1, ), dtype=float)

Zdot_H = np.zeros((N + 1, ), dtype=float)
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
    if _HO_FLUX == "midpoint":
        evaluate_fluxes(tau_temp, Z_temp, P_H, v_H, Ftau_H, FZ_H)
    else:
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
    tau_H -= dt * taudot_H   # this driver: the full high-order step of the fluid
    Z_H -= dt * Zdot_H

    # ------phi evolution (half step)
    phi_H += 0.5 * dt * phidot_H
    
    # (this driver: no low-order step, limiter loop or end-of-step corrections; the fluid is the
    # high-order solution)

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
