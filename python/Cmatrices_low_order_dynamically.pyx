# %% Importing Cython for decorators.
cimport cython
# end: Importing Cython for decorators.

# %% Import dynamic allocation functions.
from cython.parallel import prange
# end: Import dynamic allocation functions.

# %% Import numpy.
import numpy as np
cimport numpy as np
# end: Import numpy.

# %% Importing used function.
from libc.math cimport fmax
# end: Importing used functions.

# %% Import rescaled quantities.
from lattice import N
# end: Import rescaled quantities.

# %% Import matrices of the high order integration scheme.
from matrices_high_order import advection_matrix as high_order_advection_matrix
# end: Import matrices of the high order integration scheme.

cdef Py_ssize_t n_N = N

high_order_advection_num_np = np.array(high_order_advection_matrix, dtype=float)
cdef double[:, ::1] advection_num = high_order_advection_num_np

# @cython.boundscheck(False)  # Deactivate bounds checking
# def advection(np.ndarray[double, ndim=1] velocity,
#               np.ndarray[double, ndim=2] KL):
#     cdef Py_ssize_t j
#     cdef double Djm1
#     cdef double Dj0
#     cdef double Djp1
#     cdef double D01
#     cdef double DNNm
#     with nogil:
#         D01 = fmax(fmax(0., -advection_num[0, 1] * velocity[1]),
#                                -advection_num[1, -1] * velocity[0])
#         KL[0, 0] = advection_num[0, 0] * velocity[0] - D01
#         KL[0, 1] = advection_num[0, 1] * velocity[1] + D01
#         for j in prange(1, n_N-1, schedule='static'):
#             Djm1 = fmax(fmax(0., -advection_num[j, -1] * velocity[j - 1]),
#                         -advection_num[j - 1, 1] * velocity[j])
#             Djp1 = fmax(fmax(0., -advection_num[j, 1] * velocity[j + 1]),
#                         -advection_num[j + 1, -1] * velocity[j])
#             Dj0 = - Djm1 - Djp1
#             KL[j, -1] = advection_num[j, -1] * velocity[j - 1] + Djm1
#             KL[j, 0] = advection_num[j, 0] * velocity[j] + Dj0
#             KL[j, 1] = advection_num[j, 1] * velocity[j + 1] + Djp1
#         DNNm1 = fmax(fmax(0., -advection_num[n_N, -1] * velocity[n_N - 1]),
#                                  -advection_num[n_N - 1, 1] * velocity[n_N])
#         KL[n_N, -1] = advection_num[n_N, -1] * velocity[n_N - 1] + DNNm1
#         KL[n_N, 0] = advection_num[n_N, 0] * velocity[n_N - 1] - DNNm1
# @cython.boundscheck(False)  # Deactivate bounds checking
# def advection(np.ndarray[double, ndim=1] velocity,
#               np.ndarray[double, ndim=2] KL,
#               np.ndarray[double, ndim=2] advection_num):
#     cdef Py_ssize_t j
#     cdef double Djm1
#     cdef double Dj0
#     cdef double Djp1
#     cdef double D01
#     cdef double DNNm
#     with nogil:
#         D01 = fmax(fmax(0., -advection_num[0, 1] * velocity[1]),
#                                -advection_num[1, -1] * velocity[0])
#         KL[0, 0] = advection_num[0, 0] * velocity[0] - D01
#         KL[0, 1] = advection_num[0, 1] * velocity[1] + D01
#         for j in prange(1, n_N-1, schedule='static'):
#             Djm1 = fmax(fmax(0., -advection_num[j, -1] * velocity[j - 1]),
#                         -advection_num[j - 1, 1] * velocity[j])
#             Djp1 = fmax(fmax(0., -advection_num[j, 1] * velocity[j + 1]),
#                         -advection_num[j + 1, -1] * velocity[j])
#             Dj0 = - Djm1 - Djp1
#             KL[j, -1] = advection_num[j, -1] * velocity[j - 1] + Djm1
#             KL[j, 0] = advection_num[j, 0] * velocity[j] + Dj0
#             KL[j, 1] = advection_num[j, 1] * velocity[j + 1] + Djp1
#         DNNm1 = fmax(fmax(0., -advection_num[n_N, -1] * velocity[n_N - 1]),
#                                  -advection_num[n_N - 1, 1] * velocity[n_N])
#         KL[n_N, -1] = advection_num[n_N, -1] * velocity[n_N - 1] + DNNm1
#         KL[n_N, 0] = advection_num[n_N, 0] * velocity[n_N - 1] - DNNm1

@cython.boundscheck(False)
def advection(np.ndarray[double, ndim=1] velocity,
              np.ndarray[double, ndim=2] KL,
              np.ndarray[double, ndim=2] A):
    cdef Py_ssize_t j
    cdef double D, Dm, Dp, DN

    #KL[:, :] = 0.0                       # rows the Python version leaves unset

    with nogil:
        D = fmax(fmax(0.0, A[0, 1] * velocity[1]), A[1, -1] * velocity[0])
        KL[0, 0] = A[0, 0] * velocity[0] + D
        KL[0, 1] = A[0, 1] * velocity[1] - D

        for j in prange(1, n_N - 1, schedule='static'):
            Dm = fmax(fmax(0.0, A[j, -1] * velocity[j - 1]), A[j - 1, 1] * velocity[j])
            Dp = fmax(fmax(0.0, A[j, 1] * velocity[j + 1]), A[j + 1, -1] * velocity[j])
            KL[j, -1] = A[j, -1] * velocity[j - 1] - Dm
            KL[j, 0] = A[j, 0] * velocity[j] + Dm + Dp
            KL[j, 1] = A[j, 1] * velocity[j + 1] - Dp

        DN = fmax(fmax(0.0, A[n_N - 1, -1] * velocity[n_N - 2]), A[n_N - 2, 1] * velocity[n_N - 1])
        KL[n_N - 1, -1] = A[n_N - 1, -1] * velocity[n_N - 2] - DN
        KL[n_N - 1, 0] = A[n_N - 1, 0] * velocity[n_N - 1] + DN
