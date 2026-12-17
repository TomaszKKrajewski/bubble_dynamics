# %% Importing Cython for decorators.
cimport cython
# end: Importing Cython for decorators.

# %% Importing Cython array support.
from cpython cimport array
from cython cimport view
from cython.parallel import prange
import array
# end: Importing Cython array support.

# %% Importing used function.
from libc.math cimport fabs
# end: Importing used functions.

# %% Import numpy.
import numpy as np
cimport numpy as np
# end: Import numpy.

from scipy.sparse import csc_matrix
from scipy.sparse.linalg import inv
from scipy.linalg import solve_banded
from scipy.sparse.linalg import spsolve
from scipy.sparse.linalg import splu
import copy as cp

# %% Importing parameters of the model.
from parameters import eta
# end: Importing parameters of the model.
# %% Import matrices of lattice definition.
from lattice import dt, r, N
# end: Import matrices of lattice definition.

# %% Import matrices of wave equation integration scheme.
from matrices_field import laplacian_matrix, kinetic_matrix, gradient_matrix, derivative_matrix_plus, derivative_matrix_minus
# end: Import matrices of wave equation integration scheme.

# %% Import matrices of the high order integration scheme.
from matrices_high_order import pressure_matrix, mass_matrix, \
    sources_matrix, advection_matrix, gradient_matrix_plus, gradient_matrix_minus
# end: Import matrices of the high order integration scheme.

# %% Import package for dynamical compilation of Cython code.
#import pyximport
#pyximport.install(inplace=True, language_level='3')
# end: Import package for dynamical compilation of Cython code.

# %% Import termodynamically corrected quantities.
from Cthermo cimport gam, Gf_tau, Gf_Z, dFtaudtau, dFtaudZ, dGtaudtau, dGtaudZ, dGZdtau, dGZdZ, dpdtau, dpdZ
# end: Import termodynamically corrected quantities.

# %% Import rescaled quantities.
from Cscaled cimport dVTdphi_mod
from Cscaled cimport tauZphi2Tpv_mod
# end: Import rescaled quantities.

# %% Fixing a datatype for numpy arrays.
DTYPE = np.double
ctypedef np.double_t DTYPE_t
# end: Fixing a datatype for numpy arrays.

cdef Py_ssize_t n_N = N
cdef double n_dt = dt
cdef double n_eta = eta


r_num_np = np.array(r, dtype=float)
cdef double[::1] r_num = r_num_np

laplacian_num_np = np.array(laplacian_matrix, dtype=DTYPE)
cdef double[:, ::1] laplacian_num = laplacian_num_np

kinetic_num_np = np.array(kinetic_matrix, dtype=DTYPE)
cdef double[::1] kinetic_num = kinetic_num_np

derivative_plus_num_np = np.array(derivative_matrix_plus, dtype=DTYPE)
cdef double[::1] derivative_plus_num = derivative_plus_num_np

derivative_minus_num_np = np.array(derivative_matrix_minus, dtype=DTYPE)
cdef double[::1] derivative_minus_num = derivative_minus_num_np

gradient_np = np.array(gradient_matrix, dtype=DTYPE)
cdef double[:, ::1] gradient_num = gradient_np

pressure_num_np = np.array(pressure_matrix, dtype=DTYPE)
cdef double[:, ::1] pressure_num = pressure_num_np

mass_num_np = np.array(mass_matrix, dtype=DTYPE)
cdef double[::1] mass_num = mass_num_np

gradient_num_plus_np = np.array(gradient_matrix_plus, dtype=DTYPE)
cdef double[::1] gradient_num_plus = gradient_num_plus_np

gradient_num_minus_np = np.array(gradient_matrix_minus, dtype=DTYPE)
cdef double[::1] gradient_num_minus = gradient_num_minus_np

sources_num_np = np.array(sources_matrix, dtype=DTYPE)
cdef double[:, ::1] sources_num = sources_num_np

advection_num_np = np.array(advection_matrix, dtype=DTYPE)
cdef double[:, ::1] advection_num = advection_num_np

@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def update_Tpv(np.ndarray[DTYPE_t, ndim=1] T,
               np.ndarray[DTYPE_t, ndim=1] P,
               np.ndarray[DTYPE_t, ndim=1] v,
               np.ndarray[DTYPE_t, ndim=1] phi,
               np.ndarray[DTYPE_t, ndim=1] tau,
               np.ndarray[DTYPE_t, ndim=1] Z):
    cdef Py_ssize_t j
    for j in prange(n_N, nogil=True, schedule='static'):
        tauZphi2Tpv_mod(tau[j], Z[j], phi[j], &(T[j]), &(P[j]), &(v[j]))


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def evaluate_fluxes(np.ndarray[DTYPE_t, ndim=1] tau,
                    np.ndarray[DTYPE_t, ndim=1] Z,
                    np.ndarray[DTYPE_t, ndim=1] P,
                    np.ndarray[DTYPE_t, ndim=1] v,
                    np.ndarray[DTYPE_t, ndim=1] Ftau,
                    np.ndarray[DTYPE_t, ndim=1] FZ):
    cdef Py_ssize_t j
    for j in prange(n_N, nogil=True, schedule='static'):
        Ftau[j] = (tau[j] + P[j]) * v[j]
        FZ[j] = Z[j] * v[j]
        
@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def evolve_plasma(np.ndarray[DTYPE_t, ndim=1] tau,
                  np.ndarray[DTYPE_t, ndim=1] Z,
                  np.ndarray[DTYPE_t, ndim=1] taudot,
                  np.ndarray[DTYPE_t, ndim=1] Zdot,
                  double dt):
    cdef Py_ssize_t j
    for j in prange(n_N, nogil=True, schedule='static'):
        tau[j] -= dt * taudot[j]
        Z[j] -= dt * Zdot[j]
        
        
@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def evolve_field(np.ndarray[DTYPE_t, ndim=1] phi,
                  np.ndarray[DTYPE_t, ndim=1] phidot,
                  double dt):
    cdef Py_ssize_t j
    for j in prange(n_N, nogil=True, schedule='static'):
        phi[j] += dt * phidot[j]


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def evaluate_psi(np.ndarray[DTYPE_t, ndim=1] phi,
                 np.ndarray[DTYPE_t, ndim=1] psi):
    cdef Py_ssize_t j
    cdef double rp 
    with nogil:
        rp = (0.75) * (r_num[1]**4 - r_num[0]**4) / (r_num[1]**3 - r_num[0]**3)
        psi[0] = derivative_minus_num[1]*(phi[1]-phi[0])*(rp - r_num[0])/(r_num[1] - r_num[0])
        for j in prange(1, n_N-1, schedule='static'):
            rp = (0.75) * (r_num[j+1]**4 - r_num[j]**4) / (r_num[j+1]**3 - r_num[j]**3)
            psi[j] = (derivative_plus_num[j]*(phi[j]-phi[j-1])*(r_num[j+1] - rp)/(r_num[j+1] - r_num[j]) +
                      derivative_minus_num[j+1]*(phi[j+1]-phi[j])*(rp - r_num[j])/(r_num[j+1] - r_num[j]))
        rp = (0.75) * (r_num[n_N]**4 - r_num[n_N-1]**4) / (r_num[n_N]**3 - r_num[n_N-1]**3)
        psi[n_N-1] = derivative_plus_num[n_N-1]*(phi[n_N-1]-phi[n_N-2])*(r_num[n_N] - rp)/(r_num[n_N] - r_num[n_N-1])

@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
def ho_update_taudot(np.ndarray[DTYPE_t, ndim=1] phi,
                     np.ndarray[DTYPE_t, ndim=1] phidot,
                     np.ndarray[DTYPE_t, ndim=1] psi,
                     np.ndarray[DTYPE_t, ndim=1] T,
                     np.ndarray[DTYPE_t, ndim=1] v,
                     np.ndarray[DTYPE_t, ndim=1] Ftau,
                     np.ndarray[DTYPE_t, ndim=1] taudot,
                     np.ndarray[DTYPE_t, ndim=1] Gtau):
    cdef Py_ssize_t j
    with nogil:
        Gtau[0] = sources_num[0][0] * Gf_tau(phi[0], phidot[0], psi[0], T[0], v[0])
        taudot[0] = (advection_num[0, 0] * Ftau[0] +
                     advection_num[0, 1] * Ftau[1] +
                     Gtau[0]) / mass_num[0]
        for j in prange(1, n_N-1, schedule='static'):
            Gtau[j] = sources_num[j, 0] * Gf_tau(phi[j], phidot[j], psi[j], T[j], v[j])
            taudot[j] = (advection_num[j, -1] * Ftau[j - 1] +
                         advection_num[j, 0] * Ftau[j] +
                         advection_num[j, 1] * Ftau[j + 1] +
                         Gtau[j]) / mass_num[j]
        Gtau[n_N-1] = sources_num[n_N-1][0] * \
            Gf_tau(phi[n_N-1], 0, psi[n_N-1], T[n_N-1], v[n_N-1])
        taudot[n_N-1] = (advection_num[n_N-1, -1] * Ftau[n_N - 2] +
                     advection_num[n_N-1, 0] * Ftau[n_N-1] +
                     Gtau[n_N-1]) / mass_num[n_N-1]
        
@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
def ho_update_Zdot(np.ndarray[DTYPE_t, ndim=1] phi,
                   np.ndarray[DTYPE_t, ndim=1] phidot,
                   np.ndarray[DTYPE_t, ndim=1] psi,
                   np.ndarray[DTYPE_t, ndim=1] T,
                   np.ndarray[DTYPE_t, ndim=1] P,
                   np.ndarray[DTYPE_t, ndim=1] v,
                   np.ndarray[DTYPE_t, ndim=1] q,
                   np.ndarray[DTYPE_t, ndim=1] FZ,
                   np.ndarray[DTYPE_t, ndim=1] Zdot,
                   np.ndarray[DTYPE_t, ndim=1] GZ):
    cdef Py_ssize_t j
    with nogil:
        GZ[0] = sources_num[0][0] * (Gf_Z(phi[0], phidot[0], psi[0], T[0], v[0]) - q[0])
        Zdot[0] = ((advection_num[0, 0] * FZ[0] +
                   advection_num[0, 1] * FZ[1] +
                   #gradient_num_minus[0] * derivative_minus_num[1] * (P[1] - P[0]) +
                   GZ[0]) / mass_num[0])
        for j in prange(1, n_N-1, schedule='static'):
            GZ[j] = sources_num[j, 0] * (Gf_Z(phi[j], phidot[j], psi[j], T[j], v[j]) - q[j])
            Zdot[j] = ((advection_num[j, -1] * FZ[j - 1] +
                       advection_num[j, 0] * FZ[j] +
                       advection_num[j, 1] * FZ[j + 1] +
                       #gradient_num_plus[j] * derivative_plus_num[j] * (P[j] - P[j-1]) +
                       #gradient_num_minus[j] * derivative_minus_num[j+1] * (P[j+1] - P[j]) +  
                       GZ[j]) / mass_num[j])
        GZ[n_N-1] = sources_num[n_N-1][0] * \
                 (Gf_Z(phi[n_N-1], phidot[n_N-1], psi[n_N-1], T[n_N-1], v[n_N-1]) - q[n_N-1])
        Zdot[n_N-1] = ((advection_num[n_N-1, -1] * FZ[n_N - 2] +
                   advection_num[n_N-1, 0] * FZ[n_N-1] +
                   #gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (P[n_N-1] - P[n_N-2]) + 
                   GZ[n_N-1]) / mass_num[n_N-1])


@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
def lo_update_taudot(np.ndarray[DTYPE_t, ndim=1] phi,
                     np.ndarray[DTYPE_t, ndim=1] phidot,
                     np.ndarray[DTYPE_t, ndim=1] psi,
                     np.ndarray[DTYPE_t, ndim=1] T,
                     np.ndarray[DTYPE_t, ndim=1] v,
                     np.ndarray[DTYPE_t, ndim=1] Ftau,
                     np.ndarray[DTYPE_t, ndim=2] lo_advection_matrix,
                     np.ndarray[DTYPE_t, ndim=1] taudot,
                     np.ndarray[DTYPE_t, ndim=1] Gtau):
    cdef Py_ssize_t j  
    with nogil:
        Gtau[0] = sources_num[0][0] * Gf_tau(phi[0], phidot[0], 0, T[0], v[0])
        taudot[0] = (lo_advection_matrix[0, 0] * Ftau[0] +
                     lo_advection_matrix[0, 1] * Ftau[1] +
                     Gtau[0]) / mass_num[0]
        for j in prange(1, n_N-1, schedule='static'):
            Gtau[j] = sources_num[j, 0] * Gf_tau(phi[j], phidot[j], psi[j], T[j], v[j])
            taudot[j] = (lo_advection_matrix[j, -1] * Ftau[j - 1] +
                         lo_advection_matrix[j, 0] * Ftau[j] +
                         lo_advection_matrix[j, 1] * Ftau[j + 1] +
                         Gtau[j]) / mass_num[j]
        Gtau[n_N-1] = (sources_num[n_N-1][0] *
                     Gf_tau(phi[n_N-1], 0, psi[n_N-1], T[n_N-1], v[n_N-1]))
        taudot[n_N-1] = (lo_advection_matrix[n_N-1, -1] * Ftau[n_N - 2] +
                     lo_advection_matrix[n_N-1, 0] * Ftau[n_N-1] +
                     Gtau[n_N-1]) / mass_num[n_N-1]


@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
def lo_update_Zdot(np.ndarray[DTYPE_t, ndim=1] phi,
                   np.ndarray[DTYPE_t, ndim=1] phidot,
                   np.ndarray[DTYPE_t, ndim=1] psi,
                   np.ndarray[DTYPE_t, ndim=1] T,
                   np.ndarray[DTYPE_t, ndim=1] P,
                   np.ndarray[DTYPE_t, ndim=1] v,
                   np.ndarray[DTYPE_t, ndim=1] q,
                   np.ndarray[DTYPE_t, ndim=1] FZ,
                   np.ndarray[DTYPE_t, ndim=2] lo_advection_matrix,
                   np.ndarray[DTYPE_t, ndim=1] Zdot,
                   np.ndarray[DTYPE_t, ndim=1] GZ):
    cdef Py_ssize_t j
    with nogil:
        GZ[0] = sources_num[0][0] * (Gf_Z(phi[0], phidot[0], psi[0], T[0], v[0]) - q[0])
        Zdot[0] = (lo_advection_matrix[0, 0] * FZ[0] +
                   lo_advection_matrix[0, 1] * FZ[1] +
                   #gradient_num_minus[0] * derivative_minus_num[1] * (P[1] - P[0]) +
                   GZ[0]) / mass_num[0]
        for j in prange(1, n_N-1, schedule='static'):
            GZ[j] = sources_num[j, 0] * (Gf_Z(phi[j], phidot[j], psi[j], T[j], v[j]) - q[j])
            Zdot[j] = (lo_advection_matrix[j, -1] * FZ[j - 1] +
                       lo_advection_matrix[j, 0] * FZ[j] +
                       lo_advection_matrix[j, 1] * FZ[j + 1] +
                       #gradient_num_plus[j] * derivative_plus_num[j] * (P[j] - P[j-1]) +
                       #gradient_num_minus[j] * derivative_minus_num[j+1] * (P[j+1] - P[j]) +  
                       GZ[j]) / mass_num[j]
        GZ[n_N-1] = sources_num[n_N-1][0] * \
            (Gf_Z(phi[n_N-1], 0, psi[n_N-1], T[n_N-1], v[n_N-1]) - q[n_N-1])
        Zdot[n_N-1] = (lo_advection_matrix[n_N-1, -1] * FZ[n_N - 2] +
                   lo_advection_matrix[n_N-1, 0] * FZ[n_N-1] +
                   #gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (P[n_N-1] - P[n_N-2]) + 
                   GZ[n_N-1]) / mass_num[n_N-1]

cdef array.array U_old_array = array.array('d')
array.resize(U_old_array, 2*n_N)
cdef double[::1] U_old = U_old_array

cdef array.array U_array = array.array('d')
array.resize(U_array, 2*n_N)
cdef double[::1] U = U_array

cdef array.array fU_array = array.array('d')
array.resize(fU_array, 2*n_N)
cdef double[::1] fU = fU_array

cdef array.array dU_array = array.array('d')
array.resize(dU_array, 2*n_N)
cdef double[::1] dU = dU_array


@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
def lo_newton(np.ndarray[DTYPE_t, ndim=1] tau_old,
              np.ndarray[DTYPE_t, ndim=1] tau,
              np.ndarray[DTYPE_t, ndim=1] taudot,
              np.ndarray[DTYPE_t, ndim=1] Z_old,
              np.ndarray[DTYPE_t, ndim=1] Z,
              np.ndarray[DTYPE_t, ndim=1] Zdot,
              np.ndarray[DTYPE_t, ndim=2] Tf,
              np.ndarray[DTYPE_t, ndim=2] Tf_banded,
              np.ndarray[DTYPE_t, ndim=1] phi,
              np.ndarray[DTYPE_t, ndim=1] phidot,
              np.ndarray[DTYPE_t, ndim=1] psi,
              np.ndarray[DTYPE_t, ndim=1] T,
              np.ndarray[DTYPE_t, ndim=1] v,
              np.ndarray[DTYPE_t, ndim=1] P,
              np.ndarray[DTYPE_t, ndim=2] lo_advection_matrix):
    cdef Py_ssize_t j
    cdef Py_ssize_t k
    with nogil:
        #cdef double[::1] U_old = np.zeros(2.*n_N)
        #cdef double[::1] U = np.zeros(2.*n_N)
        #cdef double[::1] fU = np.zeros(2.*n_N)
        for j in prange(n_N, schedule='static'):
            U_old[2*j] = tau_old[j]
            U_old[2*j + 1] = Z_old[j]
            U[2*j] = tau[j]
            U[2*j+1] = Z[j]
            fU[2*j] = tau[j] - tau_old[j] + n_dt * taudot[j]  
            fU[2*j + 1] = Z[j] - Z_old[j] + n_dt * Zdot[j]
    
        Tf[0, 0] = 1. + n_dt * (lo_advection_matrix[0, 0] * dFtaudtau(v[0], phi[0], T[0], P[0]) +
                      sources_num[0, 0] * dGtaudtau(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
        Tf[1, 0] = n_dt * (lo_advection_matrix[0, 0] * dFtaudZ(v[0], phi[0], T[0], P[0]) +
                      sources_num[0, 0] * dGtaudZ(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
        Tf[2, 0] = n_dt * (lo_advection_matrix[0, 1] * dFtaudtau(v[1], phi[1], T[1], P[1]))/mass_num[0]
        Tf[3, 0] = n_dt * (lo_advection_matrix[0, 1] * dFtaudZ(v[1], phi[1], T[1], P[1]))/mass_num[0]
            
         
        Tf[0, 1] = n_dt * (gradient_num_plus[0] * derivative_plus_num[0] * (dpdtau(v[0], phi[0], T[0], P[0])) + gradient_num_minus[0] * derivative_minus_num[1] * (- dpdtau(v[0], phi[0], T[0], P[0])) + sources_num[0][0] * dGZdtau(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
        Tf[1, 1] = 1. + n_dt * (lo_advection_matrix[0, 0]  + gradient_num_plus[0] * derivative_plus_num[0] * (dpdZ(v[0], phi[0], T[0], P[0])) + gradient_num_minus[0] * derivative_minus_num[1] * (- dpdZ(v[0], phi[0], T[0], P[0])) + sources_num[0][0] * dGZdZ(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
        Tf[2, 1] = n_dt * ((gradient_num_minus[0] * derivative_minus_num[1] * (dpdtau(v[1], phi[1], T[1], P[1])))/mass_num[0])
        Tf[3, 1] = n_dt * (lo_advection_matrix[0, 1] +
                                (gradient_num_minus[0] * derivative_minus_num[1] * (dpdZ(v[1], phi[1], T[1], P[1]))) / mass_num[0])                 
        for j in prange(1, n_N-1, schedule='static'):
            Tf[2*j-2, 2*j] = n_dt * (lo_advection_matrix[j, -1] * dFtaudtau(v[j-1], phi[j-1], T[j-1], P[j-1]))/mass_num[j]
            Tf[2*j-1, 2*j] = n_dt * (lo_advection_matrix[j, -1] * dFtaudZ(v[j-1], phi[j-1], T[j-1], P[j-1]))/mass_num[j]
            Tf[2*j, 2*j] = 1. + n_dt * (lo_advection_matrix[j, 0] * dFtaudtau(v[j], phi[j], T[j], P[j]) +
                      sources_num[j, 0] * dGtaudtau(v[j], phi[j], T[j], P[j], phidot[j], psi[j]))/mass_num[j]
            Tf[2*j+1, 2*j] = n_dt * (lo_advection_matrix[j, 0] * dFtaudZ(v[j], phi[j], T[j], P[j]) +
                      sources_num[j, 0] * dGtaudZ(v[j], phi[j], T[j], P[j], phidot[j], psi[j]))/mass_num[j]
            Tf[2*j+2, 2*j] = n_dt * (lo_advection_matrix[j, 1] * dFtaudtau(v[j+1], phi[j+1], T[j+1], P[j+1]))/mass_num[j]
            Tf[2*j+3, 2*j] = n_dt * (lo_advection_matrix[j, 1] * dFtaudZ(v[j+1], phi[j+1], T[j+1], P[j+1]))/mass_num[j]
            
            Tf[2*j-2, 2*j+1] = n_dt * (gradient_num_plus[j] * derivative_plus_num[j] * (-dpdtau(v[j-1], phi[j-1], T[j-1], P[j-1])))/mass_num[j]
            Tf[2*j-1, 2*j+1] = n_dt * (lo_advection_matrix[j, -1] +
                                gradient_num_plus[j] * derivative_plus_num[j] * (- dpdZ(v[j-1], phi[j-1], T[j-1], P[j-1]))) / mass_num[j]
            Tf[2*j, 2*j+1] = n_dt * (gradient_num_plus[j] * derivative_plus_num[j] * (dpdtau(v[j], phi[j], T[j], P[j])) + gradient_num_minus[j] * derivative_minus_num[j+1] * (- dpdtau(v[j], phi[j], T[j], P[j])) + sources_num[j, 0] * dGZdtau(v[j], phi[j], T[j], P[j], phidot[j], psi[j]))/mass_num[j]
            Tf[2*j+1, 2*j+1] = 1. + n_dt * (lo_advection_matrix[j, 0]  + gradient_num_plus[j] * derivative_plus_num[j] * (dpdZ(v[j], phi[j], T[j], P[j])) + gradient_num_minus[j] * derivative_minus_num[j+1] * (- dpdZ(v[j], phi[j], T[j], P[j])) + sources_num[j, 0] * dGZdZ(v[j], phi[j], T[j], P[j], phidot[j], psi[j]))/mass_num[j]
            Tf[2*j+2, 2*j+1] = n_dt * ((gradient_num_minus[j] * derivative_minus_num[j+1] * (dpdtau(v[j+1], phi[j+1], T[j+1], P[j+1])))/mass_num[j])
            Tf[2*j+3, 2*j+1] = n_dt * (lo_advection_matrix[j, 1] +
                                (gradient_num_minus[j] * derivative_minus_num[j+1] * (dpdZ(v[j+1], phi[j+1], T[j+1], P[j+1]))) / mass_num[j])
        
        Tf[2*(n_N-1)-2, 2*(n_N-1)] = n_dt*(lo_advection_matrix[n_N-1, -1] * dFtaudtau(v[n_N-2], phi[n_N-2], T[n_N-2], P[n_N-2]))/mass_num[n_N-1] 
        Tf[2*(n_N-1)-1, 2*(n_N-1)] = n_dt*(lo_advection_matrix[n_N-1, -1] * dFtaudZ(v[n_N-2], phi[n_N-2], T[n_N-2], P[n_N-2]))/mass_num[n_N-1]
        Tf[2*(n_N-1), 2*(n_N-1)] = 1. + n_dt * (lo_advection_matrix[n_N-1, 0] * dFtaudtau(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1]) +
                       sources_num[n_N-1][0] * dGtaudtau(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1], phidot[n_N-1], psi[n_N-1]))/mass_num[n_N-1]
        Tf[2*(n_N-1)+1, 2*(n_N-1)] = n_dt * (lo_advection_matrix[n_N-1, 0] * dFtaudZ(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1]) +
                       sources_num[n_N-1][0] * dGtaudZ(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1], phidot[n_N-1], psi[n_N-1]))/mass_num[n_N-1]
        
        Tf[2*(n_N-1)-2, 2*(n_N-1)+1] = n_dt * (gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (-dpdtau(v[n_N-2], phi[n_N-2], T[n_N-2], P[n_N-2])))/mass_num[n_N-1]
        Tf[2*(n_N-1)-1, 2*(n_N-1)+1] = n_dt * (lo_advection_matrix[n_N-1, -1] +
                                gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (- dpdZ(v[n_N-2], phi[n_N-2], T[n_N-2], P[n_N-2]))) / mass_num[n_N-1]         
        Tf[2*(n_N-1), 2*(n_N-1)+1] = n_dt * ((gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (dpdtau(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1]))) + sources_num[n_N-1][0] * dGZdtau(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1], phidot[n_N-1], psi[n_N-1]))/mass_num[n_N-1]
        Tf[2*(n_N-1)+1, 2*(n_N-1)+1] = 1 + n_dt * (lo_advection_matrix[n_N-1, 0] +
                            gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (dpdZ(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1])) + sources_num[n_N-1][0] * dGZdZ(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1], phidot[n_N-1], psi[n_N-1]))/mass_num[n_N-1]
    
    
        for j in prange(2 * n_N, schedule='static'):
            for k in range(-3,4):
                if j >= -k and j < 2*n_N - k:
                    Tf_banded[3+k,j] = Tf[j+k,j]
                else: 
                    Tf_banded[3+k,j] = 0  
                    
    dU = solve_banded((3, 3), Tf_banded, fU)
    for j in range(n_N):
       tau[j] = U[2*j] - dU[2*j]
       Z[j] = U[2*j + 1] - dU[2*j + 1]



@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
@cython.initializedcheck(False)
@cython.binding(False)
@cython.nonecheck(False) 
def lo_newton_fast(np.ndarray[DTYPE_t, ndim=1] tau_old,
              np.ndarray[DTYPE_t, ndim=1] tau,
              np.ndarray[DTYPE_t, ndim=1] taudot,
              np.ndarray[DTYPE_t, ndim=1] Z_old,
              np.ndarray[DTYPE_t, ndim=1] Z,
              np.ndarray[DTYPE_t, ndim=1] Zdot,
              np.ndarray[DTYPE_t, ndim=2] Tf_banded,
              np.ndarray[DTYPE_t, ndim=1] phi,
              np.ndarray[DTYPE_t, ndim=1] phidot,
              np.ndarray[DTYPE_t, ndim=1] psi,
              np.ndarray[DTYPE_t, ndim=1] T,
              np.ndarray[DTYPE_t, ndim=1] v,
              np.ndarray[DTYPE_t, ndim=1] P,
              np.ndarray[DTYPE_t, ndim=2] lo_advection_matrix):
    cdef double[:, ::1] lo_advection_matrix_num = lo_advection_matrix
    cdef Py_ssize_t j
    with nogil:
        #cdef double[::1] U_old = np.zeros(2.*n_N)
        #cdef double[::1] U = np.zeros(2.*n_N)
        #cdef double[::1] fU = np.zeros(2.*n_N)
        for j in prange(n_N, schedule='static'):
            U_old[2*j] = tau_old[j]
            U_old[2*j + 1] = Z_old[j]
            U[2*j] = tau[j]
            U[2*j+1] = Z[j]
            fU[2*j] = tau[j] - tau_old[j] + n_dt * taudot[j]  
            fU[2*j + 1] = Z[j] - Z_old[j] + n_dt * Zdot[j]    
        
        Tf_banded[0,0] = 0.
        Tf_banded[1,0] = 0.
        Tf_banded[2,0] = 0.
        Tf_banded[3,0] = 1. + n_dt * (lo_advection_matrix_num[0, 0] * dFtaudtau(v[0], phi[0], T[0], P[0]) +
                      sources_num[0, 0] * dGtaudtau(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
        Tf_banded[4, 0] = n_dt * (lo_advection_matrix_num[0, 0] * dFtaudZ(v[0], phi[0], T[0], P[0]) +
                      sources_num[0, 0] * dGtaudZ(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
        Tf_banded[5, 0] = n_dt * (lo_advection_matrix_num[0, 1] * dFtaudtau(v[1], phi[1], T[1], P[1]))/mass_num[0]
        Tf_banded[6, 0] = n_dt * (lo_advection_matrix_num[0, 1] * dFtaudZ(v[1], phi[1], T[1], P[1]))/mass_num[0]
        
        Tf_banded[0,1] = 0.
        Tf_banded[1,1] = 0.
        Tf_banded[2,1] = n_dt * (gradient_num_plus[0] * derivative_plus_num[0] * (dpdtau(v[0], phi[0], T[0], P[0])) + gradient_num_minus[0] * derivative_minus_num[1] * (- dpdtau(v[0], phi[0], T[0], P[0])) + sources_num[0][0] * dGZdtau(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
        Tf_banded[3,1] = 1 + n_dt * (lo_advection_matrix_num[0, 0] + gradient_num_plus[0] * derivative_plus_num[0] * (dpdZ(v[0], phi[0], T[0], P[0])) + gradient_num_minus[0] * derivative_minus_num[1] * (- dpdZ(v[0], phi[0], T[0], P[0])) + sources_num[0][0] * dGZdZ(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
        Tf_banded[4, 1] = n_dt * ((gradient_num_minus[0] * derivative_minus_num[1] * (dpdtau(v[1], phi[1], T[1], P[1])))/mass_num[0])
        Tf_banded[5, 1] = n_dt * (lo_advection_matrix_num[0, 1] +
                                (gradient_num_minus[0] * derivative_minus_num[1] * (dpdZ(v[1], phi[1], T[1], P[1]))) / mass_num[0])                 
        Tf_banded[6, 1] = 0
        
        for j in prange(1, n_N-1, schedule='static'):
            Tf_banded[0,2*j] = 0.
            Tf_banded[1,2*j] = n_dt * (lo_advection_matrix_num[j, -1] * dFtaudtau(v[j-1], phi[j-1], T[j-1], P[j-1]))/mass_num[j]
            Tf_banded[2,2*j] = n_dt * (lo_advection_matrix_num[j, -1] * dFtaudZ(v[j-1], phi[j-1], T[j-1], P[j-1]))/mass_num[j]
            Tf_banded[3,2*j] = 1. + n_dt * (lo_advection_matrix_num[j, 0] * dFtaudtau(v[j], phi[j], T[j], P[j]) +
                      sources_num[j, 0] * dGtaudtau(v[j], phi[j], T[j], P[j], phidot[j], psi[j]))/mass_num[j]
            Tf_banded[4,2*j] = n_dt * (lo_advection_matrix_num[j, 0] * dFtaudZ(v[j], phi[j], T[j], P[j]) +
                      sources_num[j, 0] * dGtaudZ(v[j], phi[j], T[j], P[j], phidot[j], psi[j]))/mass_num[j]
            Tf_banded[5,2*j] = n_dt * (lo_advection_matrix_num[j, 1] * dFtaudtau(v[j+1], phi[j+1], T[j+1], P[j+1]))/mass_num[j]
            Tf_banded[6,2*j] = n_dt * (lo_advection_matrix_num[j, 1] * dFtaudZ(v[j+1], phi[j+1], T[j+1], P[j+1]))/mass_num[j]
            
            Tf_banded[0,2*j+1] = n_dt * (gradient_num_plus[j] * derivative_plus_num[j] * (-dpdtau(v[j-1], phi[j-1], T[j-1], P[j-1])))/mass_num[j]
            Tf_banded[1, 2*j+1] =  n_dt * (lo_advection_matrix_num[j, -1] +
                                gradient_num_plus[j] * derivative_plus_num[j] * (- dpdZ(v[j-1], phi[j-1], T[j-1], P[j-1]))) / mass_num[j]
            Tf_banded[2, 2*j+1] = n_dt * (gradient_num_plus[j] * derivative_plus_num[j] * (dpdtau(v[j], phi[j], T[j], P[j])) + gradient_num_minus[j] * derivative_minus_num[j+1] * (- dpdtau(v[j], phi[j], T[j], P[j])) + sources_num[j, 0] * dGZdtau(v[j], phi[j], T[j], P[j], phidot[j], psi[j]))/mass_num[j]
            Tf_banded[3, 2*j+1] = 1 + n_dt * (lo_advection_matrix_num[j, 0] + gradient_num_plus[j] * derivative_plus_num[j] * (dpdZ(v[j], phi[j], T[j], P[j])) + gradient_num_minus[j] * derivative_minus_num[j+1] * (- dpdZ(v[j], phi[j], T[j], P[j])) + sources_num[j, 0] * dGZdZ(v[j], phi[j], T[j], P[j], phidot[j], psi[j]))/mass_num[j]
            Tf_banded[4, 2*j+1] = n_dt * ((gradient_num_minus[j] * derivative_minus_num[j+1] * (dpdtau(v[j+1], phi[j+1], T[j+1], P[j+1])))/mass_num[j])
            Tf_banded[5, 2*j+1] = n_dt * (lo_advection_matrix_num[j, 1] +
                                (gradient_num_minus[j] * derivative_minus_num[j+1] * (dpdZ(v[j+1], phi[j+1], T[j+1], P[j+1]))) / mass_num[j])
            Tf_banded[6, 2*j+1] = 0.
            
        Tf_banded[0, 2*(n_N-1)] = 0.
        Tf_banded[1, 2*(n_N-1)] = n_dt*(lo_advection_matrix_num[n_N-1][-1] * dFtaudtau(v[n_N-2], phi[n_N-2], T[n_N-2], P[n_N-2]))/mass_num[n_N-1] 
        Tf_banded[2, 2*(n_N-1)] = n_dt*(lo_advection_matrix_num[n_N-1][-1] * dFtaudZ(v[n_N-2], phi[n_N-2], T[n_N-2], P[n_N-2]))/mass_num[n_N-1]
        Tf_banded[3, 2*(n_N-1)] = 1. + n_dt * (lo_advection_matrix_num[n_N-1][0] * dFtaudtau(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1]) +
                       sources_num[n_N-1][0] * dGtaudtau(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1], phidot[n_N-1], psi[n_N-1]))/mass_num[n_N-1]
        Tf_banded[4, 2*(n_N-1)] = n_dt * (lo_advection_matrix_num[n_N-1][0] * dFtaudZ(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1]) +
                       sources_num[n_N-1][0] * dGtaudZ(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1], phidot[n_N-1], psi[n_N-1]))/mass_num[n_N-1]
        Tf_banded[5, 2*(n_N-1)] = 0.
        Tf_banded[6, 2*(n_N-1)] = 0.
        Tf_banded[0, 2*(n_N-1)+1] = n_dt * (gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (-dpdtau(v[n_N-2], phi[n_N-2], T[n_N-2], P[n_N-2])))/mass_num[n_N-1]
        Tf_banded[1, 2*(n_N-1)+1] = n_dt * (lo_advection_matrix_num[n_N-1, -1] +
                                gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (- dpdZ(v[n_N-2], phi[n_N-2], T[n_N-2], P[n_N-2]))) / mass_num[n_N-1]         
        Tf_banded[2, 2*(n_N-1)+1] = n_dt * ((gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (dpdtau(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1]))) + sources_num[n_N-1][0] * dGZdtau(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1], phidot[n_N-1], psi[n_N-1]))/mass_num[n_N-1]
        Tf_banded[3, 2*(n_N-1)+1] = 1 + n_dt * (lo_advection_matrix_num[n_N-1, 0] +
                            gradient_num_plus[n_N-1] * derivative_plus_num[n_N-1] * (dpdZ(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1])) + sources_num[n_N-1][0] * dGZdZ(v[n_N-1], phi[n_N-1], T[n_N-1], P[n_N-1], phidot[n_N-1], psi[n_N-1]))/mass_num[n_N-1]
        Tf_banded[4, 2*(n_N-1)+1] = 0.
        Tf_banded[5, 2*(n_N-1)+1] = 0.
        Tf_banded[6, 2*(n_N-1)+1] = 0.
            
    dU = solve_banded((3, 3), Tf_banded, fU, check_finite=False, overwrite_ab=True, overwrite_b=True)
    for j in range(n_N):
       tau[j] = U[2*j] - dU[2*j]
       Z[j] = U[2*j + 1] - dU[2*j + 1]
       
"""
@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
def lo_newton_thomas(np.ndarray[DTYPE_t, ndim=1] tau_old,
              np.ndarray[DTYPE_t, ndim=1] tau,
              np.ndarray[DTYPE_t, ndim=1] taudot,
              np.ndarray[DTYPE_t, ndim=1] Ftau,
              np.ndarray[DTYPE_t, ndim=1] Z_old,
              np.ndarray[DTYPE_t, ndim=1] Z,
              np.ndarray[DTYPE_t, ndim=1] Zdot,
              np.ndarray[DTYPE_t, ndim=1] FZ,
              np.ndarray[DTYPE_t, ndim=1] phi,
              np.ndarray[DTYPE_t, ndim=1] phidot,
              np.ndarray[DTYPE_t, ndim=1] psi,
              np.ndarray[DTYPE_t, ndim=1] T,
              np.ndarray[DTYPE_t, ndim=1] v,
              np.ndarray[DTYPE_t, ndim=1] P,
              np.ndarray[DTYPE_t, ndim=2] lo_advection_matrix):
              
    #cdef double[::1] U_old = np.zeros(2*n_N)
    #cdef double[::1] U = np.zeros(2*n_N)
    #cdef double[::1] fU = np.zeros(2*n_N)
    
    cdef double[::1] U_i = np.zeros(2)
    cdef double[::1] U_ip = np.zeros(2)
    cdef double[::1] U_im = np.zeros(2)
    cdef double[::1] fU_i = np.zeros(2)
    cdef double[::1] dU_i = np.zeros(2)
    cdef double[:, ::1] T_i = [[0,0],[0,0]]
    cdef double[:, ::1] T_im = [[0,0],[0,0]]
    cdef double[:, ::1] T_ip = [[0,0],[0,0]]
    cdef double det_i
    

    
    #i=0
    U_i[0] = tau[0]
    U_i[1] = Z[0]
    U_i_p[0] = tau[1]
    U_i_p[1] = Z[1]
    
    T_i[0,0] = (lo_advection_matrix[0][0]*dFtaudtau(v[0], phi[0], T[0], P[0]) +
                  sources_num[0][0] * dGtaudtau(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
    T_i[1,0] = (lo_advection_matrix[0][0]*dFtaudZ(v[0], phi[0], T[0], P[0]) +
                  sources_num[0][0] * dGtaudZ(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
    T_i[0,1] = (lo_advection_matrix[0][0]*dFZdtau(v[0], phi[0], T[0], P[0]) +
                  sources_num[0][0] * dGZdtau(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
    T_i[1,1] = (lo_advection_matrix[0][0]*dFZdZ(v[0], phi[0], T[0], P[0]) +
                  sources_num[0][0] * dGZdZ(v[0], phi[0], T[0], P[0], phidot[0], psi[0]))/mass_num[0]
                  
    T_ip[0,0] = (lo_advection_matrix[0][1]*dFtaudtau(v[1], phi[1], T[1], P[1]))/mass_num[0]
    T_ip[1,0] = (lo_advection_matrix[0][1]*dFtaudZ(v[1], phi[1], T[1], P[1]))/mass_num[0]
    T_ip[0,1] = (lo_advection_matrix[0][1]*dFZdtau(v[1], phi[1], T[1], P[1]))/mass_num[0]
    T_ip[1,1] = (lo_advection_matrix[0][1]*dFZdZ(v[1], phi[1], T[1], P[1]))/mass_num[0]
    
    det_i = T_i[0,0] * T_i[1,1]  - T_i[1,0] * T_i[0,1]        
    T_i_inv[0,0] = T_i[1,1]/det_i
    T_i_inv[0,1] = - T_i[0,1]/det_i
    T_i_inv[1,0] = - T_i[1,0]/det_i
    T_i_inv[1,1] = T_i[0,0]/det_i
    
    fU_i[0] = (tau[0] - tau_old[0] - dt*(lo_advection_matrix[0][0] * Ftau[0] + lo_advection_matrix[0][1] * Ftau[1] - source_matrix[0][0] * Gtau[0])/mass_num[0])/dt
    fU_i[1] = (Z[0] - Z_old[0] - dt*(lo_advection_matrix[0][0] * FZ[0] + lo_advection_matrix[0][1] * FZ[1] - source_matrix[0][0] * GZ[0])/mass_num[0])/dt
    
    dU_i = - np.matmul(np.matmul(T_i_inv, T_ip), U_ip) + np.matmul(T_i_inv, fU_i)/dt
    
    tau[0] = U_i[0] - dU_i[0]
    Z[0] = U_i[1] - dU_i[1]
    
    #i
    U_i_m[0] = tau[i-1]
    U_i_m[1] = Z[i-1]
    U_i[0] = tau[i]
    U_i[1] = Z[i]
    U_i_p[0] = tau[i+1]
    U_i_p[1] = Z[i+1]
    
    T_im[0,0] = (lo_advection_matrix[i][-1]*dFtaudtau(v[i-1], phi[i-1], T[i-1], P[i-1]))/mass_num[i]
    T_im[1,0] = (lo_advection_matrix[i][-1]*dFtaudZ(v[i-1], phi[i-1], T[i-1], P[i-1]))/mass_num[i]
    T_im[0,1] = (lo_advection_matrix[i][-1]*dFZdtau(v[i-1], phi[i-1], T[i-1], P[i-1]))/mass_num[i]
    T_im[1,1] = (lo_advection_matrix[i][-1]*dFZdZ(v[i-1], phi[i-1], T[i-1], P[i-1]))/mass_num[i]
    
    
    T_i[0,0] = (lo_advection_matrix[i][0]*dFtaudtau(v[i], phi[i], T[i], P[i]) +
                  sources_num[i][0] * dGtaudtau(v[i], phi[i], T[i], P[i], phidot[i], psi[i]))/mass_num[i]
    T_i[1,0] = (lo_advection_matrix[i][0]*dFtaudZ(v[i], phi[i], T[i], P[i]) +
                  sources_num[i][0] * dGtaudZ(v[i], phi[i], T[i], P[i], phidot[i], psi[i]))/mass_num[i]
    T_i[0,1] = (lo_advection_matrix[i][0]*dFZdtau(v[i], phi[i], T[i], P[i]) +
                  sources_num[i][0] * dGZdtau(v[i], phi[i], T[i], P[i], phidot[i], psi[i]))/mass_num[i]
    T_i[1,1] = (lo_advection_matrix[i][0]*dFZdZ(v[i], phi[i], T[i], P[i]) +
                  sources_num[i][0] * dGZdZ(v[i], phi[i], T[i], P[i], phidot[i], psi[i]))/mass_num[i]
                  
    T_ip[0,0] = (lo_advection_matrix[i][1]*dFtaudtau(v[i+1], phi[i+1], T[i+1], P[i+1]))/mass_num[i]
    T_ip[1,0] = (lo_advection_matrix[i][1]*dFtaudZ(v[i+1], phi[i+1], T[i+1], P[i+1]))/mass_num[i]
    T_ip[0,1] = (lo_advection_matrix[i][1]*dFZdtau(v[i+1], phi[i+1], T[i+1], P[i+1]))/mass_num[i]
    T_ip[1,1] = (lo_advection_matrix[i][1]*dFZdZ(v[i+1], phi[i+1], T[i+1], P[i+1]))/mass_num[i]
     
    
    cdef int j 
    for j in range(n_N):
        U_old[2*j] = tau_old[j]
        U_old[2*j + 1] = Z_old[j]
        U[2*j] = tau[j]
        U[2*j+1] = Z[j]
        fU[2*j] = tau[j] - tau_old[j] + dt * taudot[j]  
        fU[2*j + 1] = Z[j] - Z_old[j] + dt * Zdot[j]

    
    for j in range(n_N):
       tau[j] = U[2*j] - dU[2*j]
       Z[j] = U[2*j + 1] - dU[2*j + 1]

"""
@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
def update_phidot(np.ndarray[DTYPE_t, ndim=1] phi,
                  np.ndarray[DTYPE_t, ndim=1] phidot,
                  np.ndarray[DTYPE_t, ndim=1] psi,
                  np.ndarray[DTYPE_t, ndim=1] v,
                  np.ndarray[DTYPE_t, ndim=1] T,
                  double dt):
    cdef Py_ssize_t j
    with nogil:
        phidot[0] = ((1 + 0.5 * dt * n_eta * gam(v[0]))**(-1) *
                         ((1 - 0.5 * dt * n_eta * gam(v[0])) * phidot[0] -
                          dt * (dVTdphi_mod(phi[0], T[0]) -
                          (laplacian_num[0, 1] * (phi[1] - phi[0]) -
                           n_eta * gam(v[0]) * v[0] * kinetic_num[0] * psi[0]) /
                          kinetic_num[0])))
        
        for j in prange(1, n_N-1, schedule='static'):
            phidot[j] = ((1 + 0.5 * dt * n_eta * gam(v[j]))**(-1) *
                         ((1 - 0.5 * dt * n_eta * gam(v[j])) * phidot[j] -
                          dt * (dVTdphi_mod(phi[j], T[j]) -
                          (laplacian_num[j, 1] * (phi[j+1] - phi[j]) +
                           laplacian_num[j, -1] * (phi[j] - phi[j-1]) -
                           n_eta * gam(v[j]) * v[j] *kinetic_num[j]* psi[j]) /
                          kinetic_num[j])))
                          
        phidot[n_N-1] = ((1 + 0.5 * dt * n_eta * gam(v[n_N-1]))**(-1) *
                         ((1 - 0.5 * dt * n_eta * gam(v[n_N-1])) * phidot[n_N-1] -
                          dt * (dVTdphi_mod(phi[n_N-1], T[n_N-1]) -
                          (laplacian_num[n_N-1, -1] * (phi[n_N-1] - phi[n_N-2]) -
                           n_eta * gam(v[n_N-1]) * v[n_N-1] * kinetic_num[n_N-1] * psi[n_N-1]
                           ) /
                          kinetic_num[n_N-1])))

# Module-level buffers for block Thomas algorithm
# Each cell has a 2x2 matrix (C_tilde) and 2-vector (d_tilde)
# Stored as flat arrays: [cell0_00, cell0_01, cell0_10, cell0_11, cell1_00, ...]

DEF MAX_N = 10000  # your grid size

cdef double _C_tilde[MAX_N][4]   # modified superdiagonal 2x2 blocks
cdef double _d_tilde[MAX_N][2]   # modified RHS 2-vectors

# 2x2 matrix operations — all inline, no allocation

@cython.cdivision(True)
@cython.wraparound(False)   # Deactivate negative indexing.
@cython.boundscheck(False)  # Deactivate bounds checking
cdef inline void mat2_inv(double* A, double* Ainv) noexcept nogil:
    """Invert 2x2 matrix A, store in Ainv. A = [a00 a01 / a10 a11]"""
    cdef double det = A[0]*A[3] - A[1]*A[2]
    cdef double inv_det = 1.0 / det
    Ainv[0] =  A[3] * inv_det
    Ainv[1] = -A[1] * inv_det
    Ainv[2] = -A[2] * inv_det
    Ainv[3] =  A[0] * inv_det

@cython.cdivision(True)
@cython.wraparound(False)   # Deactivate negative indexing.
@cython.boundscheck(False)  # Deactivate bounds checking
cdef inline void mat2_mul(double* A, double* B, double* C) noexcept nogil:
    """C = A @ B, all 2x2"""
    C[0] = A[0]*B[0] + A[1]*B[2]
    C[1] = A[0]*B[1] + A[1]*B[3]
    C[2] = A[2]*B[0] + A[3]*B[2]
    C[3] = A[2]*B[1] + A[3]*B[3]

@cython.cdivision(True)
@cython.wraparound(False)   # Deactivate negative indexing.
@cython.boundscheck(False)  # Deactivate bounds checking
cdef inline void mat2_sub(double* A, double* B, double* C) noexcept nogil:
    """C = A - B, all 2x2"""
    C[0] = A[0] - B[0]
    C[1] = A[1] - B[1]
    C[2] = A[2] - B[2]
    C[3] = A[3] - B[3]

@cython.cdivision(True)
@cython.wraparound(False)   # Deactivate negative indexing.
@cython.boundscheck(False)  # Deactivate bounds checking
cdef inline void mat2_vec(double* A, double* x, double* b) noexcept nogil:
    """b = A @ x, A is 2x2, x and b are 2-vectors"""
    b[0] = A[0]*x[0] + A[1]*x[1]
    b[1] = A[2]*x[0] + A[3]*x[1]

@cython.cdivision(True)
@cython.wraparound(False)   # Deactivate negative indexing.
@cython.boundscheck(False)  # Deactivate bounds checking
cdef inline void vec2_sub(double* a, double* b, double* c) noexcept nogil:
    """c = a - b, 2-vectors"""
    c[0] = a[0] - b[0]
    c[1] = a[1] - b[1]

@cython.cdivision(True)
@cython.wraparound(False)   # Deactivate negative indexing.
@cython.boundscheck(False)  # Deactivate bounds checking
def lo_newton_thomas(
        double[::1] tau_old,
        double[::1] tau,
        double[::1] taudot,
        double[::1] Z_old,
        double[::1] Z,
        double[::1] Zdot,
        double[::1] phi,
        double[::1] phidot,
        double[::1] psi,
        double[::1] T,
        double[::1] v,
        double[::1] P,
        double[:, ::1] lo_advection_matrix):
    """
    Block Thomas algorithm solving the 2x2 block tridiagonal Newton system:

        [B_0  C_0                  ] [dU_0]   [f_0]
        [A_1  B_1  C_1             ] [dU_1] = [f_1]
        [     A_2  B_2  C_2        ] [dU_2]   [f_2]
        [          ...             ] [...]    [...]
        [               A_N  B_N  ] [dU_N]   [f_N]

    where dU_j = [dtau_j, dZ_j], each block is 2x2.

    Block structure read from Tf_banded:
        B_j diagonal block:
            [3,2j]   [4,2j]       ->  [[dFtau/dtau,  dFtau/dZ ],
            [2,2j+1] [3,2j+1]         [ dFZ/dtau,    dFZ/dZ   ]]

        A_j subdiagonal block (couples to j-1):
            [1,2j]   [2,2j]       ->  [[...], [...]]
            [0,2j+1] [1,2j+1]

        C_j superdiagonal block (couples to j+1):
            [5,2j]   [6,2j]       ->  [[...], [...]]
            [4,2j+1] [5,2j+1]
    """

    cdef int j
    cdef int N = tau.shape[0]   # n_N

    # Local 2x2 temporaries — stack allocated, no heap
    cdef double A[4]       # subdiagonal block
    cdef double B[4]       # diagonal block
    cdef double C[4]       # superdiagonal block
    cdef double Binv[4]    # inverse of modified diagonal
    cdef double tmp[4]     # scratch
    cdef double f[2]       # RHS vector for this block
    cdef double tmp2[2]    # scratch vector
    cdef double dU[2]      # solution at this block

    # ----------------------------------------------------------------
    # 1. Build RHS vector f_j = [tau_j - tau_old_j + dt*taudot_j,
    #                             Z_j   - Z_old_j   + dt*Zdot_j  ]
    #    and blocks A_j, B_j, C_j from the derivative functions,
    #    matching exactly the structure of Tf_banded in lo_newton_fast.
    # ----------------------------------------------------------------
    # We perform the forward sweep inline, building blocks on the fly
    # from the derivative functions rather than from a pre-built Tf_banded.
    # This avoids storing the full banded matrix.

    # ----------------------------------------------------------------
    # Forward sweep  j = 0
    # ----------------------------------------------------------------

    # B_0
    B[0] = 1.0 + n_dt * (lo_advection_matrix[0, 0] * dFtaudtau(v[0], phi[0], T[0], P[0]) +
                          sources_num[0, 0] * dGtaudtau(v[0], phi[0], T[0], P[0], phidot[0], psi[0])) / mass_num[0]
    B[1] = n_dt * (lo_advection_matrix[0, 0] * dFtaudZ(v[0], phi[0], T[0], P[0]) +
                   sources_num[0, 0] * dGtaudZ(v[0], phi[0], T[0], P[0], phidot[0], psi[0])) / mass_num[0]
    B[2] = n_dt * (lo_advection_matrix[0, 0] * dFtaudtau(v[0], phi[0], T[0], P[0])   # dFZ/dtau row
                   + sources_num[0, 0] * dGZdtau(v[0], phi[0], T[0], P[0], phidot[0], psi[0])) / mass_num[0]
    B[3] = 1.0 + n_dt * (lo_advection_matrix[0, 0]
                          + sources_num[0, 0] * dGZdZ(v[0], phi[0], T[0], P[0], phidot[0], psi[0])) / mass_num[0]

    # C_0
    C[0] = n_dt * lo_advection_matrix[0, 1] * dFtaudtau(v[1], phi[1], T[1], P[1]) / mass_num[0]
    C[1] = n_dt * lo_advection_matrix[0, 1] * dFtaudZ(v[1], phi[1], T[1], P[1])   / mass_num[0]
    C[2] = n_dt * lo_advection_matrix[0, 1] / mass_num[0]   # dFZ row: lo_adv coefficient only
    C[3] = 0.0

    # f_0
    f[0] = tau[0] - tau_old[0] + n_dt * taudot[0]
    f[1] = Z[0]   - Z_old[0]   + n_dt * Zdot[0]

    # B_tilde_0 = B_0 (no A block at j=0)
    # C_tilde_0 = B_0^{-1} @ C_0
    # d_tilde_0 = B_0^{-1} @ f_0
    mat2_inv(B, Binv)
    mat2_mul(Binv, C, _C_tilde[0])
    mat2_vec(Binv, f, _d_tilde[0])

    # ----------------------------------------------------------------
    # Forward sweep  j = 1 .. N-2
    # ----------------------------------------------------------------
    for j in range(1, N - 1):

        # A_j — subdiagonal block (couples cell j to cell j-1)
        A[0] = n_dt * lo_advection_matrix[j, -1] * dFtaudtau(v[j-1], phi[j-1], T[j-1], P[j-1]) / mass_num[j]
        A[1] = n_dt * lo_advection_matrix[j, -1] * dFtaudZ(v[j-1], phi[j-1], T[j-1], P[j-1])   / mass_num[j]
        A[2] = n_dt * lo_advection_matrix[j, -1] / mass_num[j]
        A[3] = 0.0

        # B_j — diagonal block
        B[0] = 1.0 + n_dt * (lo_advection_matrix[j, 0] * dFtaudtau(v[j], phi[j], T[j], P[j]) +
                              sources_num[j, 0] * dGtaudtau(v[j], phi[j], T[j], P[j], phidot[j], psi[j])) / mass_num[j]
        B[1] = n_dt * (lo_advection_matrix[j, 0] * dFtaudZ(v[j], phi[j], T[j], P[j]) +
                       sources_num[j, 0] * dGtaudZ(v[j], phi[j], T[j], P[j], phidot[j], psi[j])) / mass_num[j]
        B[2] = n_dt * (sources_num[j, 0] * dGZdtau(v[j], phi[j], T[j], P[j], phidot[j], psi[j])) / mass_num[j]
        B[3] = 1.0 + n_dt * (lo_advection_matrix[j, 0] +
                              sources_num[j, 0] * dGZdZ(v[j], phi[j], T[j], P[j], phidot[j], psi[j])) / mass_num[j]

        # C_j — superdiagonal block
        C[0] = n_dt * lo_advection_matrix[j, 1] * dFtaudtau(v[j+1], phi[j+1], T[j+1], P[j+1]) / mass_num[j]
        C[1] = n_dt * lo_advection_matrix[j, 1] * dFtaudZ(v[j+1], phi[j+1], T[j+1], P[j+1])   / mass_num[j]
        C[2] = n_dt * lo_advection_matrix[j, 1] / mass_num[j]
        C[3] = 0.0

        # f_j
        f[0] = tau[j] - tau_old[j] + n_dt * taudot[j]
        f[1] = Z[j]   - Z_old[j]   + n_dt * Zdot[j]

        # Eliminate A_j using previous C_tilde_{j-1}:
        # B_tilde_j = B_j - A_j @ C_tilde_{j-1}
        mat2_mul(A, _C_tilde[j-1], tmp)
        mat2_sub(B, tmp, B)          # B now holds B_tilde_j

        # d_tilde_j = B_tilde_j^{-1} @ (f_j - A_j @ d_tilde_{j-1})
        mat2_vec(A, _d_tilde[j-1], tmp2)
        f[0] -= tmp2[0]
        f[1] -= tmp2[1]

        mat2_inv(B, Binv)
        mat2_mul(Binv, C, _C_tilde[j])
        mat2_vec(Binv, f, _d_tilde[j])

    # ----------------------------------------------------------------
    # Forward sweep  j = N-1 (last block, no C block)
    # ----------------------------------------------------------------
    j = N - 1

    A[0] = n_dt * lo_advection_matrix[j, -1] * dFtaudtau(v[j-1], phi[j-1], T[j-1], P[j-1]) / mass_num[j]
    A[1] = n_dt * lo_advection_matrix[j, -1] * dFtaudZ(v[j-1], phi[j-1], T[j-1], P[j-1])   / mass_num[j]
    A[2] = n_dt * lo_advection_matrix[j, -1] / mass_num[j]
    A[3] = 0.0

    B[0] = 1.0 + n_dt * (lo_advection_matrix[j, 0] * dFtaudtau(v[j], phi[j], T[j], P[j]) +
                          sources_num[j, 0] * dGtaudtau(v[j], phi[j], T[j], P[j], phidot[j], psi[j])) / mass_num[j]
    B[1] = n_dt * (lo_advection_matrix[j, 0] * dFtaudZ(v[j], phi[j], T[j], P[j]) +
                   sources_num[j, 0] * dGtaudZ(v[j], phi[j], T[j], P[j], phidot[j], psi[j])) / mass_num[j]
    B[2] = n_dt * sources_num[j, 0] * dGZdtau(v[j], phi[j], T[j], P[j], phidot[j], psi[j]) / mass_num[j]
    B[3] = 1.0 + n_dt * (lo_advection_matrix[j, 0] +
                          sources_num[j, 0] * dGZdZ(v[j], phi[j], T[j], P[j], phidot[j], psi[j])) / mass_num[j]

    f[0] = tau[j] - tau_old[j] + n_dt * taudot[j]
    f[1] = Z[j]   - Z_old[j]   + n_dt * Zdot[j]

    mat2_mul(A, _C_tilde[j-1], tmp)
    mat2_sub(B, tmp, B)

    mat2_vec(A, _d_tilde[j-1], tmp2)
    f[0] -= tmp2[0]
    f[1] -= tmp2[1]

    mat2_inv(B, Binv)
    mat2_vec(Binv, f, _d_tilde[j])
    # C_tilde[N-1] not needed — no next block

    # ----------------------------------------------------------------
    # Back substitution
    # ----------------------------------------------------------------
    # dU_{N-1} = d_tilde_{N-1}
    tau[j] -= _d_tilde[j][0]
    Z[j]   -= _d_tilde[j][1]

    for j in range(N - 2, -1, -1):
        # dU_j = d_tilde_j - C_tilde_j @ dU_{j+1}
        dU[0] = tau[j+1]   # already updated = -delta
        dU[1] = Z[j+1]
        # We need the Newton delta, not the updated value.
        # So store deltas separately:
        # Actually rewrite to store delta explicitly:
        pass

    # ----------------------------------------------------------------
    # Cleaner back substitution using explicit delta arrays
    # (reuse _d_tilde in-place as delta storage)
    # ----------------------------------------------------------------
    # _d_tilde[N-1] already holds dU_{N-1}
    tau[N-1] -= _d_tilde[N-1][0]
    Z[N-1]   -= _d_tilde[N-1][1]

    for j in range(N - 2, -1, -1):
        # _d_tilde[j+1] holds delta_{j+1}, use it to correct delta_j
        mat2_vec(_C_tilde[j], _d_tilde[j+1], tmp2)
        _d_tilde[j][0] -= tmp2[0]
        _d_tilde[j][1] -= tmp2[1]
        tau[j] -= _d_tilde[j][0]
        Z[j]   -= _d_tilde[j][1]
