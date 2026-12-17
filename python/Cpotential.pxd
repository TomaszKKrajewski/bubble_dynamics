"""
Created on Tue Apr 26 10:37:54 2022

@author: Tomasz Krajewski
"""

cdef double gstar

cpdef double V0(const double phi) noexcept nogil

cpdef double dV0dphi(const double phi) noexcept nogil

cpdef double mh2(const double phi) noexcept nogil

cpdef double dmh2dphi(const double phi) noexcept nogil

cpdef double Vtherm(const double phi, const double T) noexcept nogil

cpdef double VT(const double field, const double temp) noexcept nogil

cpdef double dVTdphi(const double field, const double temp) noexcept nogil

cpdef double dVTdT(const double field, const double temp) noexcept nogil

cpdef double d2VTdphidT(const double field, const double temp) noexcept nogil

cpdef double d2VTdT2(const double field, const double temp) noexcept nogil

cpdef double d3VTdT3(const double field, const double temp) noexcept nogil
