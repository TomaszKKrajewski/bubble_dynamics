"""Lattice for a verification case (replaces the project's lattice.py on sys.path).

Same construction as the project's lattice.py; dr, dt and the box size R come from the case JSON.
"""
import os

import numpy as np

from models import load_case

_case = load_case(os.environ["VERIF_CASE"])

GeV = 1

c_alpha = 0.
c_beta = 0.
c_gamma = 0.

rmin = 0. * GeV**(-1)
rmax = _case["R"] * GeV**(-1)
dr = _case["dr"] * GeV**(-1)
dt = _case["dt"] * GeV**(-1)
N = int(np.floor((rmax - rmin) / dr + 1e-9))

r = np.array(range(0, N + 1)) * dr
