"""Initial state (replaces the project's initialization.py on sys.path).

Same as the project's: critical bubble profile, T = Tn and v = 0 everywhere,
P, tau, Z from the equation of state. (No bare try/except, no array printing.)
"""
import numpy as np

from parameters import Tn
from lattice import r
from bubble import vt, phi_tw
from thermo import p, w, gam

phi0 = phi_tw
phi = phi0
T = Tn * np.ones(r.size)
v = 0. * np.ones(r.size)
P = p(phi0, T)
tau = w(phi0, T) * gam(v)**2 - P
Z = w(phi0, T) * gam(v)**2 * v
P_off = 0 * np.ones(r.size)
