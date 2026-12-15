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
    lo_update_Zdot, evolve_plasma, evolve_field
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
from Cflux_corrected_transport import apply_fluxes
from Cflux_corrected_transport import apply_sources
from Cflux_corrected_transport import check
# end: Importing FCT variable.

# %% Import potential derivatives.
#from Cpotential import dVTdT, d2VTdT2
# end: Import potential derivatives.

from Cpotential import dVTdphi, VT
from Cthermo import gam

# # %% Import matrices of the low order integration scheme.
# from Cmatrices_low_order_dynamically import advection
from Cmatrices_low_order_dynamically import advection
# # end: Import matrices of the low order integration scheme.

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
axs[3, 1].set_ylabel(r'$q$')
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
phi, T, P, tau, Z, v = (x.copy() for x in (phi, T, P, tau, Z, v))
phidot = np.zeros((N + 1, ), dtype=float)
# phi_H, tau_H, Z_H = cp.deepcopy(phi), cp.deepcopy(tau), cp.deepcopy(Z)
# T_H, v_H, P_H = cp.deepcopy(T), cp.deepcopy(v), cp.deepcopy(P)
phi_H, T_H, P_H, tau_H, Z_H, v_H = (x.copy() for x in (phi, T, P, tau, Z, v))
q_H = np.zeros(r.size)
phidot_H, taudot_H, Zdot_H = np.zeros(r.size), np.zeros(r.size), np.zeros(r.size)
psi_H = np.zeros(r.size)

# phi_L, tau_L, Z_L = cp.deepcopy(phi), cp.deepcopy(tau), cp.deepcopy(Z)
# T_L, v_L, P_L = cp.deepcopy(T), cp.deepcopy(v), cp.deepcopy(P)
phi_L, T_L, P_L, tau_L, Z_L, v_L = (x.copy() for x in (phi, T, P, tau, Z, v))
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

antidiffusive_flux_Z = np.zeros((N + 1, 3), dtype=float)
antidiffusive_flux_tau = np.zeros((N + 1, 3), dtype=float)
A1_prim = np.zeros((N + 1, 3), dtype=float)
A2_prim = np.zeros((N + 1, 3), dtype=float)
alpha_limiter1 = np.ones((N + 1, 3), dtype=float)
alpha_limiter2 = np.ones((N + 1, 3), dtype=float)
limited_flux_tau = np.zeros((N + 1, 3), dtype=float)
limited_flux_Z = np.zeros((N + 1, 3), dtype=float)
KL = np.zeros_like(ho_advection_matrix)
KL_old = np.zeros_like(ho_advection_matrix)

precision = 1.48e-8
n_run = 1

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

    # ------phi evolution (half step)
    # phi_H += 0.5 * dt * phidot_H
    evolve_field(phi_H, phidot_H, 0.5 * dt)
    evaluate_psi(phi_H, psi_H)
    
    # ------tau, Z evolution (temporary values)
    # tau_temp = tau_H - 0.5 * dt * taudot_H
    # Z_temp = Z_H - 0.5 * dt * Zdot_H
    evolve_plasma(tau_H, Z_H, taudot_H, Zdot_H, 0.5 * dt)
    update_Tpv(T_H, P_H, v_H, phi_H, tau_H, Z_H)
    evaluate_psi(P_H, q_H)
    evaluate_fluxes(tau_H, Z_H, P_H, v_H, Ftau_H, FZ_H)
    
    # ------ update variables
    # update_Tpv(T_H, P_H, v_H, phi_H, tau_temp, Z_temp)
    ## Ptilde_H = ptilde(phi_H, T_H)

    phidot_H_old = phidot_H.copy()
    update_phidot(phi_H, phidot_H, psi_H, v_H, T_H, dt)
    phidot_H_mean = (phidot_H + phidot_H_old) / 2
    
    ho_update_taudot(phi_H, phidot_H_mean, psi_H, T_H, v_H, Ftau_H, taudot_H, Gtau_H)
    ho_update_Zdot(phi_H, phidot_H_mean, psi_H, T_H, P_H, v_H, q_H, FZ_H, Zdot_H, GZ_H)

    #------tau, Z evolution (full step)
    ##tau_H -= dt * taudot_H # Not needed when FCT used.
    ##Z_H -= dt * Zdot_H # Not needed when FCT used.
    # evolve_plasma(tau_H, Z_H, taudot_H, Zdot_H, 0.5 * dt)

    # ------phi evolution (half step)
    # phi_H += 0.5 * dt * phidot_H
    evolve_field(phi_H, phidot_H, 0.5 * dt)
    
    # ################LOW ORDER##################
    update_Tpv(T_L, P_L, v_L, phi_L, tau_L, Z_L)
    # Ptilde_L = ptilde(phi_L, T_L)
    evaluate_psi(phi_L, psi_L)
    evaluate_psi(P_L, q_L)
    Ftau_L = tau_L.copy() + P_L
    FZ_L = Z_L.copy()
    
    # v_old = v_L.copy()
    # tau_old = tau_L.copy()
    # Z_old = Z_L.copy()
    # v_old = cp.deepcopy(v_L)
    # tau_old = cp.deepcopy(tau_L)
    # Z_old = cp.deepcopy(Z_L)

    # ------ update variables
    #KL = advection(v_L)
    advection(v_L, KL, ho_advection_matrix)
    #print(sum(abs(KL[:,-1]) + abs(KL[:,-1])) < sum(abs(KL[:,0])))
    lo_update_taudot(phi_L, phidot_L, psi_L, T_L, v_L, Ftau_L, KL, taudot_L, Gtau_L)
    lo_update_Zdot(phi_L, phidot_L, psi_L, T_L, P_L, v_L, q_L, FZ_L, KL, Zdot_L, GZ_L)

    # ------phi evolution (half step)
    # phi_L += 0.5 * dt * phidot_L
    evolve_field(phi_L, phidot_L, 0.5 * dt)
    evaluate_psi(phi_L, psi_L)

    # ------tau, Z evolution (half step)
    # tau_L -= 0.5 * dt * taudot_L
    # Z_L -= 0.5 * dt * Zdot_L
    evolve_plasma(tau_L, Z_L, taudot_L, Zdot_L, 0.5 * dt)
    update_Tpv(T_L, P_L, v_L, phi_L, tau_L, Z_L) # TODO: Check if this should be here.
    evaluate_psi(P_L, q_L)
    
    #update_phidot(phi_L, phidot_L, psi_L, v_L, T_L, dt)
    phidot_L_old = phidot_L.copy()
    update_phidot(phi_L, phidot_L, psi_L, v_L, T_L, dt)
    phidot_L_mean = (phidot_L + phidot_L_old) / 2

    advection(v_L, KL, ho_advection_matrix)
    lo_update_taudot(phi_L, phidot_L, psi_L, T_L, v_L, Ftau_L, KL, taudot_L, Gtau_L)
    lo_update_Zdot(phi_L, phidot_L, psi_L, T_L, P_L, v_L, q_L, FZ_L, KL, Zdot_L, GZ_L)

    # ------phi evolution (half step)
    # phi_L += 0.5 * dt * phidot_L
    #evolve_field(phi_L, phidot_L, 0.5 * dt)

    # ------tau, Z evolution (half step)
    # tau_L -= 0.5 * dt * taudot_L
    # Z_L -= 0.5 * dt * Zdot_L
    tau_L = tau.copy()
    Z_L = Z.copy()
    evolve_plasma(tau_L, Z_L, taudot_L, Zdot_L, dt)
    
    ###########################################################################
    ########################## IMPLICIT!!!!   #################################
    ###########################################################################
    
    # advection(v_old, KL_old, ho_advection_matrix)
    # rtol = 1.e-4 #1.e-6
    # atol = 1.e-5
    # #print("Newton method: ")
    # while(True):
    #     tau_Lm = tau_L.copy()
    #     Z_Lm = Z_L.copy()
    #     Ftau_L = tau_L + P_L
    #     FZ_L = Z_L.copy()
    #     lo_update_taudot(phi_L, phidot_L, psi_L, T_L, v_L, Ftau_L, KL, taudot_L, Gtau_L)
    #     lo_update_Zdot(phi_L, phidot_L, psi_L, T_L, P_L, v_L, q_L, FZ_L, KL, Zdot_L, GZ_L) 
    #     update_Tpv(T_L, P_L, v_L, phi_L, tau_L, Z_L)
    #     lo_newton_fast(tau_old, tau_L, taudot_L, Z_old, Z_L, Zdot_L, Tf_L_banded, phi_L, phidot_L, psi_L, T_L, v_L, P_L, KL_old)
    #     # lo_newton_thomas(tau_old, tau_L, taudot_L, Z_old, Z_L, Zdot_L, phi_L, phidot_L, psi_L, T_L, v_L, P_L, KL_old)
    #     #lo_newton(tau_old, tau_L, taudot_L, Z_old, Z_L, Zdot_L, Tf_L, Tf_L_banded, phi_L, phidot_L, psi_L, T_L, v_L, P_L, KL_old)
    #     tau_mean = np.mean(tau_L[0:-2]**2 + tau_Lm[0:-2]**2)
    #     Z_mean = np.mean(Z_L[0:-2]**2 + Z_Lm[0:-2]**2)
    #     if max(abs((tau_L[0:-2] - tau_Lm[0:-2])/np.sqrt(tau_L[0:-2]**2 + tau_Lm[0:-2]**2 + atol*np.sqrt(tau_mean)))) <=rtol and max(abs((Z_L[0:-2] - Z_Lm[0:-2])/np.sqrt(Z_L[0:-2]**2 + Z_Lm[0:-2]**2 + atol*np.sqrt(Z_mean)))) <= rtol: break
   
    
    ###########################################################################
    
    antidiffusive_matrix(KL, FZ_H, FZ_L, dt, antidiffusive_flux_Z)
    antidiffusive_matrix(KL, Ftau_H, Ftau_L, dt, antidiffusive_flux_tau)
    
    prelimiting(antidiffusive_flux_tau, tau_L)
    prelimiting(antidiffusive_flux_Z, Z_L)
    
    # tau_H = cp.deepcopy(tau_L)
    # Z_H = cp.deepcopy(Z_L)
    tau_H = tau_L.copy()
    Z_H = Z_L.copy()
    
    ###########################################################################
    ########################## EXPERIMENTAL!!!!   #############################
    ###########################################################################

    # tau[:N] -= dt * Gtau_L[:N] / mass_matrix[:N]
    # Z[:N] -= dt * GZ_L[:N] / mass_matrix[:N]
    
    apply_sources(tau, Z, Gtau_L, GZ_L, mass_matrix, dt)

    ###########################################################################
    
    for m in range(10):
        limit_fluxes(antidiffusive_flux_tau, antidiffusive_flux_Z,
                 tau, Z, phi, v,
                 tau_H, Z_H, phi_L,# tau_bar, Z_bar, phi_bar,
                 alpha_limiter1, alpha_limiter2,
                 limited_flux_tau, limited_flux_Z, dr, dt)
    
        # tau_H[0] += (limited_flux_tau[0][0] +
        #                    limited_flux_tau[0][1]) / mass_matrix[0]
        # Z_H[0] += (limited_flux_Z[0][0] +
        #                limited_flux_Z[0][1]) / mass_matrix[0]
                       
        # for i in range(1, N-1):
        #     tau_H[i] += (limited_flux_tau[i][-1] +
        #                  limited_flux_tau[i][0] +
        #                  limited_flux_tau[i][1]) / mass_matrix[i]
        #     Z_H[i] += (limited_flux_Z[i][-1] +
        #                    limited_flux_Z[i][0] +
        #                    limited_flux_Z[i][1]) / mass_matrix[i]
        # tau_H[N-1] += (limited_flux_tau[N-1][-1] +
        #                limited_flux_tau[N-1][0]) / mass_matrix[N-1]
        # Z_H[N-1] += (limited_flux_Z[N-1][0] +
        #              limited_flux_Z[N-1][-1]) / mass_matrix[N-1]
        
        apply_fluxes(tau_H, Z_H, limited_flux_tau, limited_flux_Z, mass_matrix)
        
        # antidiffusive_flux_tau -= limited_flux_tau # Moved to limit_fluxes
        # antidiffusive_flux_Z -= limited_flux_Z # Moved to limit_fluxes
        
        # try:
        #     if(np.nanmax((limited_flux_tau[antidiffusive_flux_tau != 0.] / antidiffusive_flux_tau[antidiffusive_flux_tau != 0.])**2) < precision and
        #        np.nanmax((limited_flux_Z[antidiffusive_flux_Z != 0.] / antidiffusive_flux_Z[antidiffusive_flux_Z != 0.])**2) < precision):
        #         break
        # except:
        #     print("no antidiffusive fluxes")
        if check(tau_H, Z_H, antidiffusive_flux_tau, antidiffusive_flux_Z, limited_flux_tau, limited_flux_Z, mass_matrix, precision) == 0:
            break
        

    # tau_H[:N] += (-dt * (Gtau_H[:N] - Gtau_L[:N])) / mass_matrix[:N]
    # Z_H[:N] += (-dt * (GZ_H[:N] - GZ_L[:N])) / mass_matrix[:N]

    apply_sources(tau_H, Z_H, Gtau_H, GZ_H, mass_matrix, dt)
    apply_sources(tau_H, Z_H, Gtau_L, GZ_L, mass_matrix, -dt)

    update_Tpv(T_H, P_H, v_H, phi_H, tau_H, Z_H)
    # Ptilde_H = ptilde(phi_H, T_H)
    evaluate_psi(P_H, q_H)
    # tau_L = cp.deepcopy(tau_H)
    # tau = cp.deepcopy(tau_H)
    # Z_L = cp.deepcopy(Z_H)
    # Z = cp.deepcopy(Z_H)
    # phi_L = cp.deepcopy(phi_H)
    # phi = cp.deepcopy(phi_H)
    # phidot_L = cp.deepcopy(phidot_H)
    # phidot = cp.deepcopy(phidot_H)
    # T_L = cp.deepcopy(T_H)
    # P_L = cp.deepcopy(P_H)
    # # Ptilde_L = cp.deepcopy(Ptilde_H)
    # v_L = cp.deepcopy(v_H)
    # v = cp.deepcopy(v_H)
    tau_L = tau_H.copy()
    tau = tau_H.copy()
    Z_L = Z_H.copy()
    Z = Z_H.copy()
    phi_L = phi_H.copy()
    phi = phi_H.copy()
    phidot_L = phidot_H.copy()
    phidot = phidot_H.copy()
    T_L = T_H.copy()
    P_L = P_H.copy()
    # Ptilde_L = cp.deepcopy(Ptilde_H)
    v_L = v_H.copy()
    v = v_H.copy()
    
    
    # #########PLOTTING############
    #print(k+1, "H: ", phi_H[0:20], v_H[0:20], T_H[0:20], P_H[0:20], Z_H[0:20], tau_H[0:20])
    #print(k+1, "L: ", phi_L[0], v_L[0], T_L[0], P_L[0])
    if((k+1) % psteps == 0):
        colormap = plt.get_cmap('Blues')
        colors = colormap(k / nsteps)
        # colors = colormap(0.99)
        #cs2 = dVTdT(phi_H, T_H)/(T_H*d2VTdT2(phi_H,T_H))
        xi = r/t
        axs[0, 0].plot(xi / GeV**(-1), phi_H / GeV, c=colors)
        axs[1, 0].plot(xi / GeV**(-1), v_H / (GeV**4), c=colors)
        axs[2, 0].plot(xi / GeV**(-1), Z_H / GeV**4, c=colors)
        axs[3, 0].plot(xi / GeV**(-1), tau_H / GeV**4, c=colors)
        axs[0, 1].plot(xi / GeV**(-1), psi_H, c=colors)
        axs[1, 1].plot(xi / GeV**(-1), T_H / GeV, c=colors)
        axs[2, 1].plot(xi / GeV**(-1), P_H / GeV**4, c=colors)
        axs[3, 1].plot(xi / GeV**(-1), q_H, c=colors)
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
