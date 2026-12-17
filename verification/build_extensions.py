"""Compile the verification suite's polynomial Cpotential and check that the solver links to it.

Run once, and again after editing Cpotential.pyx:   python build_extensions.py

The project's own modules (Cthermo, Cscaled, Cevolution_functions, ...) are then imported on top of
it: their C-level imports of VT, dVTdphi, ... must resolve against the polynomial module, and a few
values are compared with the closed-form potential.
"""
import json
import math
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)

case = {"model": "M2", "eta_over_Tc": 0.5, "dr": 0.05, "dt": 0.005, "R": 5.0, "t_max": 1.0}
with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
    json.dump(case, fh)
os.environ["VERIF_CASE"] = fh.name
os.chdir(HERE)
sys.path[:0] = [HERE, PROJECT]

import _build_env
_build_env.configure_compiler()

import pyximport
pyximport.install(inplace=True, language_level='3', build_in_temp=False,
                  setup_args={'script_args': ['--force']})

# The project's compiled Cpotential (conformal model) would otherwise be found first by Python's
# normal importer; let pyximport handle this one import so verification/Cpotential.pyx is built.
finder = next(f for f in sys.meta_path if type(f).__name__ == "PyxImportMetaFinder")
sys.meta_path.remove(finder)
sys.meta_path.insert(0, finder)
import Cpotential
sys.meta_path.remove(finder)
sys.meta_path.append(finder)
assert os.path.dirname(os.path.abspath(Cpotential.__file__)) == HERE, Cpotential.__file__
print("built", Cpotential.__file__)

import Cthermo, Csolver, Cscaled, Cevolution_functions, Cflux_corrected_transport  # noqa: E401,F401
from models import MODELS
p = MODELS["M2"]
a = math.pi ** 2 / 90 * p["gstar"]
for phi, T in [(0.0, 80.0), (150.0, 80.0), (405.0, 90.0)]:
    V = -a * T**4 + 0.5 * p["gamma"] * (T**2 - p["T0"]**2) * phi**2 - p["delta"] * T * phi**3 / 3 + 0.25 * p["lam"] * phi**4
    assert math.isclose(Cpotential.VT(phi, T), V, rel_tol=1e-12, abs_tol=1e-6), (phi, T)
    assert math.isclose(Cthermo.p(phi, T), -V, rel_tol=1e-12, abs_tol=1e-6), (phi, T)
print("Cthermo, Csolver, Cscaled, Cevolution_functions, Cflux_corrected_transport link to the polynomial "
      "Cpotential; values match the closed form.")
os.remove(fh.name)
