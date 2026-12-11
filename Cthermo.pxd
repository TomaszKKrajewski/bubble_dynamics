"""
Created on Tue Apr 26 10:37:54 2022

@author: Tomasz Krajewski
"""

cpdef double eps(const double field, const double temp) noexcept nogil

cpdef double p(const double field, const double temp) noexcept nogil

cpdef double w(const double field, const double temp) noexcept nogil

cpdef double dpdT(const double field, const double temp) noexcept nogil

cpdef double d2pdT(const double field, const double temp) noexcept nogil

cpdef double depsdT(const double field, const double temp) noexcept nogil

cpdef double d2epsdT(const double field, const double temp) noexcept nogil

cpdef double dwdT(const double field, const double temp) noexcept nogil

cpdef double d2wdT(const double field, const double temp) noexcept nogil

cpdef double gam(const double vel) noexcept nogil

cpdef double dgamdv(const double v) noexcept nogil

cpdef double Gf_tau(const double phi, const double dphidt,
                   const double dphidr, const double T, const double v) noexcept nogil

cpdef double Gf_Z(const double phi, const double dphidt, 
                 const double dphidr, const double T, const double v) noexcept nogil

cpdef double dtaudp(const double v, const double field, const double temp) noexcept nogil

cpdef double dZdp(const double v, const double field, const double temp) noexcept nogil

cpdef double dtaudT(const double v, const double field, const double temp) noexcept nogil

cpdef double dtaudv(const double v, const double field, const double temp, const double P) noexcept nogil

cpdef double dvdtau(const double v, const double field, const double temp, const double P) noexcept nogil   

cpdef double dvdZ(const double v, const double field, const double temp, const double P) noexcept nogil

cpdef double dTdtau(const double v, const double field, const double temp, const double P) noexcept nogil

cpdef double dTdZ(const double v, const double field, const double temp, const double P) noexcept nogil

cpdef double dpdtau(const double v, const double field, const double temp, const double P) noexcept nogil

cpdef double dpdZ(const double v, const double field, const double temp, const double P) noexcept nogil

cpdef double dZdv(const double v, const double field, const double temp) noexcept nogil

cpdef double dZdT(const double v, const double field, const double temp) noexcept nogil

cpdef double dFtaudtau(const double v, const double field, const double temp, const double P) noexcept nogil

cpdef double dFtaudZ(const double v, const double field, const double temp, const double P) noexcept nogil

cpdef double dGtaudtau(const double v, const double phi, const double T, const double P, const double dphidt, const double dphidr) noexcept nogil

cpdef double dGtaudZ(const double v, const double phi, const double T, const double P, const double dphidt, const double dphidr) noexcept nogil

cpdef double dGZdtau(const double v, const double phi, const double T, const double P, const double dphidt, const double dphidr) noexcept nogil

cpdef double dGZdZ(const double v, const double phi, const double T, const double P, const double dphidt, const double dphidr) noexcept nogil
