# %% Importing Cython for decorators.
cimport cython
# end: Importing Cython for decorators.

cdef inline double mass(double r_j, double r_jp1) noexcept nogil:
    return (r_jp1**3 - r_j**3) / 3.

cdef inline double adv_sub(double r_j, double c_alpha) noexcept nogil:
    return -0.5 * r_j**2 * (1. - c_alpha)

cdef inline double adv_diag(double r_j, double r_jp1, double c_alpha) noexcept nogil:
    return 0.5 * r_jp1**2 * (1. - c_alpha) - 0.5 * r_j**2 * (1. + c_alpha)

cdef inline double adv_sup(double r_jp1, double c_alpha) noexcept nogil:
    return 0.5 * r_jp1**2 * (1. + c_alpha)

cdef inline double grad_plus(double r_j, double r_jp1) noexcept nogil:
    return (r_jp1**2 + 2.*r_jp1*r_j + 3.*r_j**2) * (r_jp1 - r_j) / 12.

cdef inline double grad_minus(double r_j, double r_jp1) noexcept nogil:
    return (3.*r_jp1**2 + 2.*r_jp1*r_j + r_j**2) * (r_jp1 - r_j) / 12.