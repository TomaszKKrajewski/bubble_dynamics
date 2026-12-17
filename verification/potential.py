"""Vectorised polynomial potential at Tn (replaces the project's potential.py on sys.path).

Provides what bubble.py and run.py import: V, dV (at Tn) and the vectorised VT derivatives.
Unlike the project's version it does not import the thermal-function modules (not needed here).
"""
import numpy as np

from Cpotential import V0, VT, dVTdphi, dVTdT, d2VTdphidT, d2VTdT2, d3VTdT3
from parameters import Tn

V0 = np.vectorize(V0)
VT = np.vectorize(VT)
dVTdphi = np.vectorize(dVTdphi)
dVTdT = np.vectorize(dVTdT)
d2VTdphidT = np.vectorize(d2VTdphidT)
d2VTdT2 = np.vectorize(d2VTdT2)
d3VTdT3 = np.vectorize(d3VTdT3)

_V_false = float(VT(0.0, Tn))


def V(phi):
    """Potential at Tn, shifted so that the false vacuum phi = 0 has V = 0."""
    return VT(phi, Tn) - _V_false


def dV(phi):
    return dVTdphi(phi, Tn)


def dVdT(phi):
    return dVTdT(phi, Tn)
