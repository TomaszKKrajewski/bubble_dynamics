"""Model parameters for a verification case (replaces the project's parameters.py on sys.path).

Values come from the case JSON named by the VERIF_CASE environment variable (set by run_case.py).
Exposes the names the project's modules import: eta, index, Tn, Tc, v0, centred_fluxes (case key,
default False).
"""
import os

from models import broken_minimum, load_case

_case = load_case(os.environ["VERIF_CASE"])

Tc = _case["Tc"]
T0 = _case["T0"]
gamma = _case["gamma"]
delta = _case["delta"]
lam = _case["lam"]
Tn = _case["Tn"]
gstar = _case["gstar"]

# -----------friction, as in the project's parameters.py (eta in GeV)---------------
eta = _case["eta_over_Tc"] * Tc

index = 0                                       # run.py writes to benchmarks_data/point_<index>/
centred_fluxes = bool(_case.get("centred_fluxes", False))   # fluid step of run.py (project parameters.py)
v0 = broken_minimum(_case, Tn)                  # imported (unused) by Cthermo.pyx
