# %% Importing Cython for decorators.
cimport cython
# end: Importing Cython for decorators.

# %% Importing Cython array support.
#from cpython cimport array
#from cython cimport view
#import array
# end: Importing Cython array support.

# %% Import dynamic allocation functions.
from cpython.mem cimport PyMem_Malloc, PyMem_Realloc, PyMem_Free
from cython.parallel import prange, threadid
from openmp cimport omp_get_max_threads
# end: Import dynamic allocation functions.

# %% Importing used function.
from libc.math cimport fmax, fmin, fabs
from libc.stdlib cimport malloc, free
# end: Importing used functions.

# %% Importing Cython array support.
from cpython cimport array
from cython cimport view
import array
# end: Importing Cython array support.

# %% Import numpy.
import numpy as np
cimport numpy as np
# end: Import numpy.

# %% Import rescaled quantities.
from lattice import N, r, dr, dt
# end: Import rescaled quantities.

# %% Import rescaled quantities.
from Cscaled cimport tauZphi2Tpv_mod
# end: Import rescaled quantities.

# %% Import matrices of the high order integration scheme.
from matrices_high_order import advection_matrix
# end: Import matrices of the high order integration scheme.

# %% Import matrices of the high order integration scheme.
from flux_corrected_transport import maxima_matrix
# end: Import matrices of the high order integration scheme.

# %% Importing characteristic variables.
from Ccharacteristic_variables cimport T_matrices
# end: Importing characteristic variables.

# %% Fixing a datatype for numpy arrays.
DTYPE = np.double
ctypedef np.double_t DTYPE_t
# end: Fixing a datatype for numpy arrays.

cdef Py_ssize_t n_N = N

r_num_np = np.array(r, dtype=float)
cdef double[::1] r_num = r_num_np

advection_num_np = np.array(advection_matrix, dtype=DTYPE)
cdef double[:, ::1] advection_num = advection_num_np

maxima_num_np = np.array(maxima_matrix, dtype=DTYPE)
cdef double[::1] maxima_num = maxima_num_np


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def antidiffusive_matrix(np.ndarray[DTYPE_t, ndim=2] KL,
                         np.ndarray[DTYPE_t, ndim=1] FH,
                         np.ndarray[DTYPE_t, ndim=1] FL,
                         const double dt,
                         np.ndarray[DTYPE_t, ndim=2] A):
    cdef Py_ssize_t j
    with nogil:
        A[0, 2] = 0.  # index -1 = 2
        A[0, 0] = 0.
        A[0, 1] = -dt * (advection_num[0, 1] * FH[1] -
                         advection_num[1, 2] * FH[0] - # index -1 = 2
                         KL[0, 1] * FL[1] +
                         KL[1, 2] * FL[0]) # index -1 = 2
        for j in prange(1, n_N - 1, schedule='static'):
            A[j, 2] = -dt * (advection_num[j, 2] * FH[j - 1] - # index -1 = 2
                             advection_num[j - 1, 1] * FH[j] -
                             KL[j, 2] * FL[j - 1] + # index -1 = 2
                             KL[j - 1, 1] * FL[j])
            A[j, 0] = 0.
            A[j, 1] = -dt * (advection_num[j, 1] * FH[j + 1] -
                             advection_num[j + 1, 2] * FH[j] -  # index -1 = 2
                            KL[j, 1] * FL[j + 1] +
                            KL[j + 1, 2] * FL[j]) # index -1 = 2
        A[n_N-1, 2] =  -dt * (advection_num[n_N-1, 2] * FH[n_N - 2] -  # index -1 = 2
                            advection_num[n_N - 2, 1] * FH[n_N-1] -
                          KL[n_N-1, 2] * FL[n_N - 2] + # index -1 = 2
                          KL[n_N - 2, 1] * FL[n_N-1])
        A[n_N-1, 0] = 0.
        A[n_N-1, 1] = 0.

@cython.boundscheck(False)  # Deactivate bounds checking
def prelimiting(np.ndarray[DTYPE_t, ndim=2] A,
                np.ndarray[DTYPE_t, ndim=1] u):
    cdef Py_ssize_t j
    with nogil:
        if A[0, 1] * (u[0] - u[1]) < 0.:
            A[0, 1] = 0.
        for j in prange(1, n_N - 1, schedule='static'):
            if A[j, -1] * (u[j] - u[j - 1]) < 0.:
                A[j, -1] = 0.
            if A[j, 1] * (u[j] - u[j + 1]) < 0.:
                A[j, 1] = 0.
        if A[n_N-1, -1] * (u[n_N-1] - u[n_N-2]) < 0.:
            A[n_N-1, -1] = 0.
        
@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
def trans_antidiffusive_matrix(np.ndarray[DTYPE_t, ndim=2] A1,
                               np.ndarray[DTYPE_t, ndim=2] A2,
                               np.ndarray[DTYPE_t, ndim=2] tau,
                               np.ndarray[DTYPE_t, ndim=2] Z,
                               np.ndarray[DTYPE_t, ndim=2] phi,
                               np.ndarray[DTYPE_t, ndim=2] AT1,
                               np.ndarray[DTYPE_t, ndim=2] AT2):
    cdef double T
    cdef double P
    cdef double v
    cdef double *T_mat = <double*> PyMem_Malloc(4 * sizeof(double))
    cdef double *T_inv = <double*> PyMem_Malloc(4 * sizeof(double))
    tauZphi2Tpv_mod(tau[0][0], Z[0][0], phi[0][0], &T, &P, &v)
    T_matrices(v, phi[0][0], T, T_mat, T_inv)
    AT1[0][0] = T_inv[0] * A1[0][0] + T_inv[1] * A2[0][0]
    AT2[0][0] = T_inv[2] * A1[0][0] + T_inv[3] * A2[0][0]
    tauZphi2Tpv_mod(tau[0][1], Z[0][1], phi[0][1], &T, &P, &v)
    T_matrices(v, phi[0][1], T, T_mat, T_inv)
    AT1[0][1] = T_inv[0] * A1[0][1] + T_inv[1] * A2[0][1]
    AT2[0][1] = T_inv[2] * A1[0][1] + T_inv[3] * A2[0][1]
    cdef int i
    cdef int j
    for i in range(1, n_N-1):
        for j in [-1, 0, 1]:
            tauZphi2Tpv_mod(tau[i][j], Z[i][j], phi[i][j], &T, &P, &v)
            T_matrices(v, phi[i][j], T, T_mat, T_inv)
            AT1[i][j] = T_inv[0] * A1[i][j] + T_inv[1] * A2[i][j]
            AT2[i][j] = T_inv[2] * A1[i][j] + T_inv[3] * A2[i][j]
    tauZphi2Tpv_mod(tau[N-1][2], Z[N-1][2], phi[N-1][2], &T, &P, &v)  # index -1 = 2
    T_matrices(v, phi[N-1][2], T, T_mat, T_inv)  # index -1 = 2
    AT1[N-2][2] = T_inv[0] * A1[N-1][2] + T_inv[1] * A2[N-1][2]  # index -1 = 2
    AT2[N-2][2] = T_inv[2] * A1[N-1][2] + T_inv[3] * A2[N-1][2]  # index -1 = 2
    tauZphi2Tpv_mod(tau[N-1][0], Z[N-1][0], phi[N-1][0], &T, &P, &v)
    T_matrices(v, phi[N-1][0], T, T_mat, T_inv)
    AT1[N-1][0] = T_inv[0] * A1[N-1][0] + T_inv[1] * A2[N-1][0]
    AT2[N-1][0] = T_inv[2] * A1[N-1][0] + T_inv[3] * A2[N-1][0]

    PyMem_Free(T_mat)
    PyMem_Free(T_inv)

cdef array.array P1_plus_array = array.array('d')
cdef array.array P1_minus_array = array.array('d')
cdef array.array P2_plus_array = array.array('d')
cdef array.array P2_minus_array = array.array('d')
array.resize(P1_plus_array, n_N + 1)
array.resize(P1_minus_array, n_N + 1)
array.resize(P2_plus_array, n_N + 1)
array.resize(P2_minus_array, n_N + 1)
cdef double[:] P1_plus = P1_plus_array
cdef double[:] P1_minus = P1_minus_array
cdef double[:] P2_plus = P2_plus_array
cdef double[:] P2_minus = P2_minus_array

cdef array.array R1_plus_array = array.array('d')
cdef array.array R1_minus_array = array.array('d')
cdef array.array R2_plus_array = array.array('d')
cdef array.array R2_minus_array = array.array('d')
array.resize(R1_plus_array, n_N + 1)
array.resize(R1_minus_array, n_N + 1)
array.resize(R2_plus_array, n_N + 1)
array.resize(R2_minus_array, n_N + 1)
cdef double[:] R1_plus = R1_plus_array
cdef double[:] R1_minus = R1_minus_array
cdef double[:] R2_plus = R2_plus_array
cdef double[:] R2_minus = R2_minus_array

# cdef array.array tau_prim_array = array.array('d', [0, 0, 0, 0, 0])
# cdef array.array Z_prim_array = array.array('d', [0, 0, 0, 0, 0])
# cdef double[:] tau_prim = tau_prim_array
# cdef double[:] Z_prim = Z_prim_array

cdef array.array tau_old_array = array.array('d', [0, 0, 0, 0, 0])
cdef array.array Z_old_array = array.array('d', [0, 0, 0, 0, 0])
cdef double[:] tau_old = tau_old_array
cdef double[:] Z_old = Z_old_array


@cython.cdivision(True)
@cython.boundscheck(False)  # Deactivate bounds checking
def limit_fluxes(np.ndarray[DTYPE_t, ndim=2] A1_prim,
                 np.ndarray[DTYPE_t, ndim=2] A2_prim,
                 np.ndarray[DTYPE_t, ndim=1] tau,
                 np.ndarray[DTYPE_t, ndim=1] Z,
                 np.ndarray[DTYPE_t, ndim=1] phi,
                 np.ndarray[DTYPE_t, ndim=1] v,
                 np.ndarray[DTYPE_t, ndim=1] tau_L,
                 np.ndarray[DTYPE_t, ndim=1] Z_L,
                 np.ndarray[DTYPE_t, ndim=1] phi_L,
                 # np.ndarray[double, ndim=2] tau_bar,
                 # np.ndarray[double, ndim=2] Z_bar,
                 # np.ndarray[double, ndim=2] phi_bar,
                 np.ndarray[DTYPE_t, ndim=2] alpha_limiter1,
                 np.ndarray[DTYPE_t, ndim=2] alpha_limiter2,
                 np.ndarray[DTYPE_t, ndim=2] limited_flux_tau,
                 np.ndarray[DTYPE_t, ndim=2] limited_flux_Z,
                 const double dr, const double dt):
    P_vectors(A1_prim, P1_plus, P1_minus)
    P_vectors(A2_prim, P2_plus, P2_minus)

    # cdef double *T_mat = <double*> PyMem_Malloc(4 * sizeof(double))
    # cdef double *T_inv = <double*> PyMem_Malloc(4 * sizeof(double))
    
    cdef int n_threads = omp_get_max_threads()
    cdef int tid
    cdef double* tau_prim
    cdef double* tau_old
    cdef double* Z_prim
    cdef double* Z_old
    
    cdef double* _tau_prim_buf = <double*> malloc(n_threads * 5 * sizeof(double))
    cdef double* _tau_old_buf  = <double*> malloc(n_threads * 5 * sizeof(double))
    cdef double* _Z_prim_buf   = <double*> malloc(n_threads * 5 * sizeof(double))
    cdef double* _Z_old_buf    = <double*> malloc(n_threads * 5 * sizeof(double))
    
    cdef Py_ssize_t i
    cdef int j
    cdef int k
    cdef int j_start
    cdef int j_stop
    cdef int k_start
    cdef int k_stop
    cdef double T
    cdef double P
    #cdef double v
    cdef double Q1_plus
    cdef double Q1_minus
    cdef double Q2_plus
    cdef double Q2_minus
    with nogil:
        # for i in range(1, n_N + 1):
        for i in prange(1, n_N + 1, schedule='static'):
            tid      = threadid()
            tau_prim = _tau_prim_buf + tid * 5 + 2
            tau_old  = _tau_old_buf  + tid * 5 + 2
            Z_prim   = _Z_prim_buf   + tid * 5 + 2
            Z_old    = _Z_old_buf    + tid * 5 + 2
            
            if i == 0:
                # indexes = [0, 1]
                j_start = 0
                j_stop = 2
                # neighbours = [0, 1]
                k_start = 0
                k_stop = 2
            if i == 1:
                # indexes = [0, 1]
                j_start = 0
                j_stop = 2
                # neighbours = [0, 1, 2]
                k_start = 0
                k_stop = 3
            elif i == n_N:
                # indexes = [-1, 0]
                j_start = -1
                j_stop = 1
                # neighbours = [-1, 0]
                k_start = -1
                k_stop = 1
            elif i == n_N - 1:
                # indexes = [-1, 0]
                j_start = -1
                j_stop = 1
                # neighbours = [-2, -1, 0]
                k_start = -2
                k_stop = 1
            else:
                # indexes = [-1, 0, 1]
                j_start = -1
                j_stop = 2
                # neighbours = [-2, -1, 0, 1, 2]
                k_start = -2
                k_stop = 3
            # for j in indexes:
            #     tauZphi2Tpv_mod(tau_bar[i][j], Z_bar[i][j], phi_bar[i][j],
            #                     &T, &P, &v)
            #     T_matrices(v, phi_bar[i][j], T, T_mat, T_inv)
            # for k in neighbours:
            for k in range(k_start, k_stop):
                tau_prim[k] = tau_L[i + k] * r_num[i + k]**2
                tau_old[k] = tau[i + k] * r_num[i + k]**2
                Z_prim[k] = Z_L[i + k] * r_num[i + k]**2
                Z_old[k] = Z[i + k] *  r_num[i + k]**2
                # print("tau_prim =", tau_prim[k], "i =", i, "k =", k)
                # print("tau_old =", tau_old[k], "i =", i, "k =", k)
                # print("Z_prim =", Z_prim[k], "i =", i, "k =", k)
                # print("Z_old =", Z_old[k], "i =", i, "k =", k)
            Q1_plus = dr * Q_values_plus(tau_old, tau_prim, i, v[i], dr, dt) / r_num[i]**2
                           #Q_values_plus(tau_old, i)) / maxima_num[i]
            Q1_minus = dr * Q_values_minus(tau_old, tau_prim, i, v[i], dr, dt) / r_num[i]**2
                            #Q_values_minus(tau_old, i)) / maxima_num[i]
            Q2_plus = dr * Q_values_plus(Z_old, Z_prim, i, v[i], dr, dt) / r_num[i]**2
                           #Q_values_plus(Z_old, i)) / maxima_num[i]
            Q2_minus = dr * Q_values_minus(Z_old, Z_prim, i, v[i], dr, dt) / r_num[i]**2
                            #Q_values_minus(Z_old, i)) / maxima_num[i]
            R1_plus[i] = R_values(Q1_plus, P1_plus[i])
            R1_minus[i] = R_values(Q1_minus, P1_minus[i])
            R2_plus[i] = R_values(Q2_plus, P2_plus[i])
            R2_minus[i] = R_values(Q2_minus, P2_minus[i])
            # print("Q1_plus =", Q1_plus, "i =", i)
            # print("Q1_minus =", Q1_minus, "i =", i)
            # print("Q2_plus =", Q2_plus, "i =", i)
            # print("Q2_minus =", Q2_minus, "i =", i)
            # print("P1_plus =", P1_plus[i], "i =", i)
            # print("P1_minus =", P1_minus[i], "i =", i)
            # print("P2_plus =", P2_plus[i], "i =", i)
            # print("P2_minus =", P2_minus[i], "i =", i)
            # print("R1_plus =", R1_plus[i], "i =", i)
            # print("R1_minus =", R1_minus[i], "i =", i)
            # print("R2_plus =", R2_plus[i], "i =", i)
            # print("R2_minus =", R2_minus[i], "i =", i)
        
    
        alpha_limiter1[0, 0] = 1.
        alpha_limiter1[0, 1] = 1.
        alpha_limiter2[0, 0] = 1.
        alpha_limiter2[0, 1] = 1.
        alpha_limiter1[n_N, 0] = 1.
        alpha_limiter1[n_N, -1] = 1.
        alpha_limiter2[n_N, 0] = 1.
        alpha_limiter2[n_N, -1] = 1.
        # for i in range(0, n_N + 1):
        for i in prange(0, n_N + 1, schedule='static'):
            if i == 0:
                # indexes = [0, 1]
                j_start = 0
                j_stop = 2
            elif i == n_N:
                # indexes = [-1, 0]
                j_start = -1
                j_stop = 1
            else:
                # indexes = [-1, 0, 1]
                j_start = -1
                j_stop = 2
            # for j in indexes:
            for j in range(j_start, j_stop):
                # tauZphi2Tpv_mod(tau_bar[i][j], Z_bar[i][j], phi_bar[i][j],
                #                 &T, &P, &v)
                # T_matrices(v, phi_bar[i][j], T, T_mat, T_inv)
                if A1_prim[i, j] >= 0:
                    alpha_limiter1[i, j] = fmin(R1_plus[i], R1_minus[i + j])
                else:
                    alpha_limiter1[i, j] = fmin(R1_minus[i], R1_plus[i + j])
                if A2_prim[i, j] >= 0:
                    alpha_limiter2[i, j] = fmin(R2_plus[i], R2_minus[i + j])
                else:
                    alpha_limiter2[i, j] = fmin(R2_minus[i], R2_plus[i + j])
                limited_flux_tau[i, j] = A1_prim[i, j] * alpha_limiter1[i, j]
                limited_flux_Z[i, j] = A2_prim[i, j] * alpha_limiter2[i, j]
                A1_prim[i, j] -= limited_flux_tau[i, j]
                A2_prim[i, j] -= limited_flux_Z[i, j]
    free(_tau_prim_buf)
    free(_tau_old_buf)
    free(_Z_prim_buf)
    free(_Z_old_buf)
    # PyMem_Free(T_mat)
    # PyMem_Free(T_inv)


@cython.boundscheck(False)  # Deactivate bounds checking
@cython.wraparound(False)   # Deactivate negative indexing.
cdef inline void P_vectors(np.ndarray[DTYPE_t, ndim=2] A,
                           double[:] P_plus,
                           double[:] P_minus) noexcept:
    cdef Py_ssize_t j
    with nogil:
        P_plus[0] =  fmax(0., A[0, 1])
        P_minus[0] = fmin(0., A[0, 1])
        for j in prange(1, n_N, schedule='static'):
            P_plus[j] = fmax(0., A[j, 2]) + fmax(0., A[j, 1]) # index -1 = 2
            P_minus[j] = fmin(0., A[j, 1]) + fmin(0., A[j, 2]) # index -1 = 2
        P_plus[n_N] = fmax(0., A[n_N, 2]) # index -1 = 2
        P_minus[n_N] = fmin(0., A[n_N, 2]) # index -1 = 2


@cython.boundscheck(False)  # Deactivate bounds checking
#@cython.wraparound(False)   # Deactivate negative indexing.
cdef inline double Q_values_plus(const double* U, const double* U_d,
                                 const int i, const double v,
                                 const double dr, const double dt) noexcept nogil:
    cdef double U_peak_m = 0.
    cdef double q_min_plus = 0.
    cdef double q_min_minus = 0.
    cdef double delta_r = 0.
    cdef double denom = 1.
    cdef double s_rise = 0.
    cdef double s_fall = 0.
    with nogil:
        if i == 0:
            return fmax(U_d[0], U[0]) - U_d[0]
        elif i == n_N:
            return fmax(U_d[0], U[0]) - U_d[0]
        else:
            if v > 0:
                s_rise = (U[-1] - U[-2]) / dr
                s_fall = (U[1] - U[0]) / dr
                if s_rise > 0. and s_fall < 0. and U[-1] - U[-2] > U[0] - U[-1] and U[1] - U[0] < U[0] - U[-1]:
                    denom = s_rise - s_fall
                    #delta_r = dr * ((U[0] - U[-1]) + (U[1] - U[0])) / (U[-1] - U[-2] + U[1] - U[0])
                    delta_r = (U[0] - U[-1] - s_fall * dr) / denom
                    if delta_r > dt:
                        U_peak_m = fmax(fmax(U[-1], (U[-1] - U[-2]) * dt / dr), (U[0] - U[-1]) * dt / dr)
                    else:
                        #U_peak_m = ((U[-1] - U[-2]) * U[0] + (U[1] - U[0]) * U[-1])/(U[1] - U[0] + U[-1] - U[-2])
                        U_peak_m = U[-1] + s_rise * delta_r
                else:
                    U_peak_m = fmax(U[0], U[0] + (U[0] - U[-1]) * dt / dr)
                    
                    
                q_max_minus = fmax(U[0], U_peak_m)
                return fmax(U_d[0], q_max_minus) - U_d[0]  
                
            elif v < 0:
                s_rise = (U[0] - U[-1]) / dr
                s_fall = (U[2] - U[1]) / dr
                if s_rise > 0. and s_fall < 0. and U[0] - U[-1] > U[1] - U[0] and U[2] - U[1] < U[1] - U[0]:
                    denom = s_rise - s_fall
                    #delta_r = dr * ((U[1] - U[0]) + (U[2] - U[1])) / (U[0] - U[-1] + U[2] - U[1])
                    delta_r = (U[1] - U[0] - s_fall * dr) / denom
                    if delta_r > dt:
                        U_peak_p = fmax(fmax(U[0], (U[0] - U[-1]) * dt / dr), (U[1] - U[0]) * dt / dr)
                    else:
                        #U_peak_p = ((U[0] - U[-1]) * U[1] + (U[2] - U[1]) * U[0])/(U[2] - U[1] + U[0] - U[1])
                        U_peak_p = U[0] + s_rise * delta_r
                else:
                    U_peak_p = fmax(U[0], U[0] + (U[1] - U[0]) * dt / dr)
                    
                q_max_plus = fmax(U[0], U_peak_p)
                return fmax(U_d[0], q_max_plus) - U_d[0]
            else:
                U_peak_m = fmax(U[-1], U[-1] + (U[0] - U[-1]) * dt / dr)
                q_max_minus = fmax(U[0], U_peak_m)
                U_peak_p = fmax(U[0], U[0] + (U[1] - U[0]) * dt / dr)
                q_max_plus = fmax(U[0], U_peak_p)
                return fmax(fmax(U_d[0], q_max_minus), q_max_plus) - U_d[0]


@cython.boundscheck(False)  # Deactivate bounds checking
#@cython.wraparound(False)   # Deactivate negative indexing.
cdef inline double Q_values_minus(const double* U, const double* U_d,
                                  const int i, const double v,
                                  const double dr, const double dt) noexcept nogil:
    cdef double U_peak_m = 0.
    cdef double q_min_plus = 0.
    cdef double q_min_minus = 0.
    cdef double delta_r = 0.
    cdef double denom = 1.
    cdef double s_rise = 0.
    cdef double s_fall = 0.
    with nogil:
        if i == 0:
            return fmin(U_d[0], U[0]) - U_d[0]
        elif i == n_N:
            return fmin(U_d[0], U[0]) - U_d[0]
        else:
            if v > 0:
                s_rise = (U[1] - U[0]) / dr
                s_fall = (U[-1] - U[-2]) / dr
                if s_fall < 0. and s_rise > 0. and U[-1] - U[-2] < U[0] - U[-1] and U[1] - U[0] > U[0] - U[-1]:
                    denom = s_fall - s_rise
                    #delta_r = dr * ((U[0] - U[-1]) + (U[1] - U[0])) / (U[-1] - U[-2] + U[1] - U[0])
                    delta_r = (U[0] - U[-1] - s_rise * dr) / denom
                    if delta_r > dt:
                        U_peak_m = fmin(fmin(U[-1], (U[-1] - U[-2]) * dt / dr), (U[0] - U[-1]) * dt / dr)
                    else:
                       # U_peak_m = ((U[-1] - U[-2]) * U[0] + (U[1] - U[0]) * U[-1])/(U[1] - U[0] + U[-1] - U[-2])
                        U_peak_m = U[-1] + s_fall * delta_r
                else:
                    U_peak_m = fmin(U[0], U[0] + (U[0] - U[-1]) * dt / dr)        
                    
                q_min_minus = fmin(U[0], U_peak_m)
                return fmin(U_d[0], q_min_minus) - U_d[0] 
                
            elif v < 0:
                s_rise = (U[2] - U[1]) / dr
                s_fall = (U[0] - U[-1]) / dr
                if s_fall < 0. and s_rise > 0. and U[0] - U[-1] < U[1] - U[0] and U[2] - U[1] > U[1] - U[0]:
                    denom = s_fall - s_rise
                    #delta_r = dr * ((U[1] - U[0]) + (U[2] - U[1])) / (U[0] - U[-1] + U[2] - U[1])
                    delta_r = (U[1] - U[0] - s_rise * dr) / denom
                    if delta_r > dt:
                        U_peak_p = fmin(fmin(U[0], (U[0] - U[-1]) * dt / dr), (U[1] - U[0]) * dt / dr)
                    else:
                        #U_peak_p = ((U[0] - U[-1]) * U[1] + (U[2] - U[1]) * U[0])/(U[2] - U[1] + U[0] - U[1])
                        U_peak_p = U[0] + s_fall * delta_r
                else:
                    U_peak_p = fmin(U[0],  U[0] + (U[1] - U[0]) * dt / dr)
                    
                q_min_plus = fmin(U[0], U_peak_p)
                return fmin(U_d[0], q_min_plus) - U_d[0]
            else:
                U_peak_m = fmin(U[-1], U[-1] + (U[0] - U[-1]) * dt / dr)                   
                q_min_minus = fmin(U[0], U_peak_m)
                U_peak_p = fmin(U[0],  U[0] + (U[1] - U[0]) * dt / dr)
                q_min_plus = fmin(U[0], U_peak_p)     
                return fmin(fmin(U_d[0], q_min_minus), q_min_plus) - U_d[0]


@cython.cdivision(True)
cdef inline double R_values(const double Q, const double P) noexcept nogil:
    cdef double R = 1.
    if P != 0.:
        R = fmin(1., Q / P)
    else:
        R = 1.
    return R

# def Ubar(U):
#     U_matrix = np.ndarray((N + 1, 3))
#     U_matrix[0][0] = U[0]
#     U_matrix[0][1] = 0.5 * (U[0] + U[1])
#     for j in range(1, N):
#         U_matrix[j][-1] = 0.5 * (U[j] + U[j-1])
#         U_matrix[j][0] = U[j]
#         U_matrix[j][1] = 0.5 * (U[j] + U[j+1])
#     U_matrix[N][-1] = 0.5 * (U[N] + U[N-1])
#     U_matrix[N][0] = U[N]
#     return U_matrix

@cython.boundscheck(False)
@cython.cdivision(True)
def apply_sources(np.ndarray[DTYPE_t, ndim=1] tau,
                  np.ndarray[DTYPE_t, ndim=1] Z,
                  np.ndarray[DTYPE_t, ndim=1] Gtau,
                  np.ndarray[DTYPE_t, ndim=1] GZ,
                  np.ndarray[DTYPE_t, ndim=1] mass,
                  double dt):
    """tau[:n] -= dt * Gtau[:n] / mass[:n]; same for Z."""
    cdef Py_ssize_t i
    for i in prange(n_N, nogil=True, schedule='static'):
        tau[i] -= dt * Gtau[i] / mass[i]
        Z[i] -= dt * GZ[i] / mass[i]

@cython.boundscheck(False)
@cython.cdivision(True)
def apply_fluxes(np.ndarray[DTYPE_t, ndim=1] tau, 
                 np.ndarray[DTYPE_t, ndim=1] Z,
                 np.ndarray[DTYPE_t, ndim=2] Ftau,
                 np.ndarray[DTYPE_t, ndim=2] FZ,
                 np.ndarray[DTYPE_t, ndim=1] mass):
    """Add the row sums of the limited fluxes; rows 0 and N-1 are boundaries."""
    cdef Py_ssize_t i
    tau[0] += (Ftau[0, 0] + Ftau[0, 1]) / mass[0]
    Z[0] += (FZ[0, 0] + FZ[0, 1]) / mass[0]
    for i in prange(1, n_N - 1, nogil=True, schedule='static'):
        tau[i] += (Ftau[i, -1] + Ftau[i, 0] + Ftau[i, 1]) / mass[i]
        Z[i] += (FZ[i, -1] + FZ[i, 0] + FZ[i, 1]) / mass[i]
    tau[n_N - 1] += (Ftau[N - 1, -1] + Ftau[N - 1, 0]) / mass[N - 1]
    Z[n_N - 1] += (FZ[N - 1, -1] + FZ[N - 1, 0]) / mass[N - 1]


@cython.boundscheck(False)
@cython.cdivision(True)
def check(np.ndarray[DTYPE_t, ndim=1] tau, 
          np.ndarray[DTYPE_t, ndim=1] Z,
          np.ndarray[DTYPE_t, ndim=2] antidiffusive_flux_tau,
          np.ndarray[DTYPE_t, ndim=2] antidiffusive_flux_Z,
          np.ndarray[DTYPE_t, ndim=2] limited_flux_tau,
          np.ndarray[DTYPE_t, ndim=2] limited_flux_Z,
          np.ndarray[DTYPE_t, ndim=1] mass,
          double precision):
    cdef Py_ssize_t bad = 0
    cdef double r
    for i in prange(n_N - 1, nogil=True, schedule='static'):
        for k in range(-1, 2):
            if fabs(antidiffusive_flux_tau[i, k] / mass[i]) > precision * fabs(tau[i]):
                r = fabs(limited_flux_tau[i, k] / antidiffusive_flux_tau[i, k])
                if r > precision:      # False for NaN
                    bad += 1
            if fabs(antidiffusive_flux_Z[i, k] / mass[i]) > precision * fabs(Z[i]):
                r = fabs(limited_flux_Z[i, k] / antidiffusive_flux_Z[i, k])
                if r > precision:      # False for NaN
                    bad += 1
    return bad == 0
