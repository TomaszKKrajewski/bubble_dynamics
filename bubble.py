#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Apr 26 10:33:07 2022

@author: Tomasz Krajewski
"""

# %% Import package for numerical computations.
import numpy as np
# end: Import package for numerical computations.

# %% Import procedure for interpolation.
from scipy import interpolate
# end: Import procedure for interpolation.

# %% Import CosmoTransistions.
from cosmoTransitions.tunneling1D import SingleFieldInstanton
# end: Import CosmoTransistions.

from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from scaled import GeV
from lattice import r, rmax

# %% Importing the potetnial of the model.
from potential import V, dV
# end: Importing the potetnial of the model.

xi = np.linspace(0,20000,1000000)
Vs = V(xi)
dVs = dV(xi)
Vmin = np.amin(Vs)
print("Vmin = ", Vmin)
vt = xi[np.where(Vs == Vmin)[0]][0]  # Find location of the global minimum.
print("vt =", vt)
vb = SingleFieldInstanton(vt, 0., V, dV).findBarrierLocation()
print("vb =", vb)
profile = SingleFieldInstanton(vt, 0., V, dV).findProfile(npoints=len(r), 
                                                          xtol=1e-9,
                                                          phitol=1e-9)
#profile = SingleFieldInstanton(vt, 0., V, dV, phi_bar=vb).findProfile(npoints=1000)
fphi = interpolate.interp1d(profile.R, profile.Phi,
                            fill_value=(0), bounds_error=False)


def thin_wall(r, v0, L, r0):
    return v0/2*(-np.tanh((r-r0)/L) + 1.)


fit = curve_fit(thin_wall, profile.R, profile.Phi,
                bounds=(0, [1.5 * vt, 1, 1]))[0]

columnwidth = 420

def get_figsize(columnwidth, wf=0.5, hf=(5.**0.5-1.0) / 2.0):
    r"""Parameters:
      - wf [float]:  width fraction in columnwidth units
      - hf [float]:  height fraction in columnwidth units.
                     Set by default to golden ratio.
      - columnwidth [float]: width of the column in latex. Get this from LaTeX
                             using \showthe\columnwidth
    Returns:  [fig_width,fig_height]: that should be given to matplotlib
    """
    fig_width_pt = columnwidth * wf
    inches_per_pt = 1.0 / 72.27               # Convert pt to inch
    fig_width = fig_width_pt * inches_per_pt  # width in inches
    fig_height = fig_width * hf      # height in inches
    return [fig_width, fig_height]

print("max(profile.R) = ", np.max(profile.R))

phi_tw = []
for i in range(len(r)):
    # if r[i]/1.01 > profile.R[-1]:
    #phi_tw.append(thin_wall(r[i] / 1.01 / GeV**(-1), fit[0], fit[1], fit[2]))
    # else:
    # phi_tw.append(fphi(r[i]/1.01))
    if r[i] < np.max(profile.R):
        phi_tw.append(fphi(r[i]))
    else:
        phi_tw.append(thin_wall(r[i] / 1.01 / GeV**(-1), fit[0], fit[1], fit[2]))
phi_tw = np.array(phi_tw)
np.savez_compressed('critical_bubble', r=r, phi=phi_tw)

if __name__=='__main__':
    plt.style.use('jcap.mplstyle')
    plt.figure(figsize = get_figsize(columnwidth))
    plt.plot(r / GeV, thin_wall(r / GeV, fit[0], fit[1], fit[2])/vt,
             label="thin-wall approximation", lw = 0.75, c = "deepskyblue")
    plt.scatter(profile.R, profile.Phi/vt, s=1, label="Numerical profile", marker = "." ,zorder=5, facecolors='none', edgecolors='crimson')
    plt.xlim(0, rmax)
    plt.xlabel("$r$ [GeV$^{-1}$]")
    plt.ylabel("$\\phi/v$")
    plt.legend()
    plt.grid(lw = 0.5)
    plt.savefig('phi0.pdf')
    plt.close()
    
    plt.figure()
    plt.plot(r, phi_tw)
    plt.plot(r, phi_tw)
    plt.savefig('critical_bubble_test.png')
