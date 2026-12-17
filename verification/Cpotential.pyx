"""
Polynomial benchmark potential for the verification suite (replaces the project's Cpotential).

Krajewski, Lewicki & Zych, PRD 108 (2023) 103523 (arXiv:2303.18216), Eq. (3):
    V(phi, T) = 1/2 gamma (T^2 - T0^2) phi^2 - 1/3 delta T phi^3 + 1/4 lam phi^4
plus the radiation term -a T^4 (a = pi^2/90 g*), so that Cthermo's p = -VT gives p = a T^4 - V.

The C interface is identical to the project's Cpotential.pxd (same functions, same declarations),
so the project's compiled Cthermo / Cscaled / Cevolution_functions link to this module unchanged.
"""

# %% Importing Cython for decorators.
cimport cython
# end: Importing Cython for decorators.

# %% Importing mathematical constants.
from libc.math cimport pi
# end: Importing mathematical constants.

# %% Importing parameters of the model.
from parameters import gamma as pygamma
from parameters import T0 as pyT0
from parameters import delta as pydelta
from parameters import lam as pylam
from parameters import gstar as pygstar
# end: Importing parameters of the model.

cdef double g_ = pygamma
cdef double T0sq = pyT0 * pyT0
cdef double dl = pydelta
cdef double lam = pylam
gstar = pygstar
cdef double a_rad = pi * pi / 90. * pygstar


# %% Zero-temperature part of the potential.
cpdef inline double V0(const double phi) noexcept:
    return -0.5 * g_ * T0sq * phi * phi + 0.25 * lam * phi * phi * phi * phi


cpdef inline double dV0dphi(const double phi) noexcept:
    return -g_ * T0sq * phi + lam * phi * phi * phi


cpdef inline double mh2(const double phi) noexcept:
    return -g_ * T0sq + 3. * lam * phi * phi


cpdef inline double dmh2dphi(const double phi) noexcept:
    return 6. * lam * phi


# %% Temperature-dependent part, including the radiation term -a T^4.
@cython.cdivision(True)
cpdef inline double Vtherm(const double phi, const double T) noexcept:
    return -a_rad * T * T * T * T + 0.5 * g_ * T * T * phi * phi - dl * T * phi * phi * phi / 3.


cpdef inline double VT(const double field, const double temp) noexcept:
    return V0(field) + Vtherm(field, temp)


@cython.cdivision(True)
cpdef inline double dVTdphi(const double field, const double T) noexcept:
    return g_ * (T * T - T0sq) * field - dl * T * field * field + lam * field * field * field


@cython.cdivision(True)
cpdef inline double dVTdT(const double field, const double T) noexcept:
    return -4. * a_rad * T * T * T + g_ * T * field * field - dl * field * field * field / 3.


@cython.cdivision(True)
cpdef inline double d2VTdphidT(const double field, const double T):
    return 2. * g_ * T * field - dl * field * field


@cython.cdivision(True)
cpdef inline double d2VTdT2(const double field, const double T) noexcept:
    return -12. * a_rad * T * T + g_ * field * field


@cython.cdivision(True)
cpdef inline double d3VTdT3(const double field, const double T) noexcept:
    return -24. * a_rad * T
