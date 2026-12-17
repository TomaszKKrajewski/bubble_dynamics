#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 26 10:37:54 2022

@author: Tomasz Krajewski
"""

# %% Importing mathematical constants.
from numpy import pi
# end: Importing mathematical constants.

# %% Import package for numerical computations.
import numpy as np
# end: Import package for numerical computations.

# %% Import package for dynamical compilation of Cython code.
import pyximport
pyximport.install(inplace=True, language_level='3', build_in_temp=False)
# end: Import package for dynamical compilation of Cython code.

# %% Import thermally corrected potential and its derivatives.
from Cpotential import VT, dVTdphi, dVTdT, d2VTdT2
# end: Import thermally corrected potential and its derivatives.

# %% Importing functions from C implementation.
from Cthermo import eps, p, w, dpdT, depsdT, dwdT, gam
# end: Importing functions from C implementation.

eps = np.vectorize(eps)
p = np.vectorize(p)
w = np.vectorize(w)
dpdT = np.vectorize(dpdT)
depsdT = np.vectorize(depsdT)
dwdT = np.vectorize(dwdT)
gam = np.vectorize(gam)


# %% Defining friction source for tau.
def Gf_tau(phi, dpdt, dpdr, T, v):
    G = dVTdphi(phi, T) * dpdt + eta * gam(v) * (dpdt + v * dpdr) * dpdt
    return G


# %% Defining friction source for Z.
def Gf_Z(phi, dpdt, dpdr, T, v):
    G = - dVTdphi(phi, T) * dpdr - eta * gam(v) * (dpdt + v * dpdr) * dpdr
    return G
    
##########################################

def dvdtau(field, temp, v, p):
    return (1 - v**2)**2 / (2 * (eps(field, temp) + p) * v)
   
def dpdtau(v):
    return (1 - v**2) / (v**2)
    
def dTdtau(field, temp, v):
    return (gam(v)**2 * (depsdT(field, temp) + dpdT(field, temp)))**(-1)

def dFtaudtau(v):
    return 1 + dpdtau(v)
    
def dGtaudtau(field, temp, v, p, dfdt, dfdr):
    return (d2VTdphidT(field, temp) * dTdtau(field, temp, v) * dfdt 
           + eta * 2*v/(1 - v**2)**2 * dvdtau(field, temp, v, p) * (dfdt + v * dfdr) * dfdt
           + eta * gam(v) * (dfdt + dvdtau(field, temp, v, p) * dfdr) * dfdt)

#vec_phi = np.arange(0,800,0.1)
#vec_V = VT(vec_phi, Tn)
#vec_dVdphi = dVTdphi(vec_phi,Tn)
#vec_dVdT = dVTdT(vec_phi,Tn)
#np.savez_compressed('potential_check', phi = vec_phi, V = vec_V, dVdphi = vec_dVdphi, dVdT = vec_dVdT)
