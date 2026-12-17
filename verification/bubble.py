"""Critical bubble at Tn for the polynomial potential (replaces the project's bubble.py on sys.path).

Same outputs as the project's bubble.py: vt (broken-phase minimum at Tn) and phi_tw (critical
profile on the lattice). The bounce comes from CosmoTransitions; outside its radial range phi = 0.
"""
import warnings

import numpy as np
from scipy import interpolate
from cosmoTransitions.tunneling1D import SingleFieldInstanton

from lattice import r
from parameters import Tn, gamma, T0, delta, lam
from potential import V, dV

m2 = gamma * (Tn**2 - T0**2)
disc = (delta * Tn)**2 - 4. * lam * m2
vt = (delta * Tn + np.sqrt(disc)) / (2. * lam)     # broken-phase minimum at Tn
vb = (delta * Tn - np.sqrt(disc)) / (2. * lam)     # top of the barrier

# run.py turns every warning into an error; keep that strictness for the evolution, not the bounce.
with warnings.catch_warnings():
    warnings.simplefilter("default")
    instanton = SingleFieldInstanton(vt, 0., V, dV)
    profile = instanton.findProfile()
    S3 = float(instanton.findAction(profile))

fphi = interpolate.interp1d(profile.R, profile.Phi, bounds_error=False,
                            fill_value=(profile.Phi[0], 0.))
phi_tw = np.asarray(fphi(r), dtype=float)

R_half = float(np.interp(0.5 * vt, profile.Phi[::-1], profile.R[::-1]))   # where phi = vt/2
wall_width = float(0.5 * vt / np.max(np.abs(np.gradient(profile.Phi, profile.R))))

print(f"[bubble] Tn = {Tn} GeV: vt = {vt:.3f}, barrier at {vb:.3f}, phi(0) = {profile.Phi[0]:.3f}, "
      f"R(phi = vt/2) = {R_half:.3f} GeV^-1, wall half-width ~ {wall_width:.3f} GeV^-1, "
      f"S3/Tn = {S3 / Tn:.1f}", flush=True)
