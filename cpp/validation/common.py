"""Shared helpers of the validation scripts: paths, running the C++ executable, loading the Python
implementation of a model (project root for the conformal model, verification/ for M1/M2)."""
import json
import os
import shutil
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
CPP = os.path.dirname(HERE)
PROJECT = os.path.dirname(CPP)
VERIF = os.path.join(PROJECT, "verification")
EXE = os.path.join(CPP, "bin", "field_fluid.exe" if os.name == "nt" else "field_fluid")
CONFIGS = {"conformal": os.path.join(CPP, "configs", "conformal_BL.cfg"),
           "M1": os.path.join(CPP, "configs", "polynomial_M2.cfg"),
           "M2": os.path.join(CPP, "configs", "polynomial_M2.cfg")}


def config_args(model):
    """Config file and overrides selecting `model` (conformal, M1 or M2)."""
    return [CONFIGS[model]] + ([f"model_preset={model}"] if model in ("M1", "M2") else [])


def run_exe(args, exe=None, quiet=False, **kwargs):
    exe = exe or EXE
    if not os.path.exists(exe):
        raise SystemExit(f"{exe} not found: build it first (cpp/build.ps1 or cpp/build.sh)")
    kwargs.setdefault("stdout", subprocess.DEVNULL if quiet else None)
    return subprocess.run([exe, *args], check=True, **kwargs)


def prepare_project_cwd(folder):
    """A scratch working directory in which the project's Python code can be imported: it reads
    interpolation_coefficients.npy from the working directory and writes generated SymPy code
    into ./thermal_functions/."""
    os.makedirs(os.path.join(folder, "thermal_functions"), exist_ok=True)
    shutil.copy(os.path.join(PROJECT, "interpolation_coefficients.npy"), folder)
    os.chdir(folder)


def setup_python_model(model, workdir, case=None):
    """Make `import Cpotential`, `import Cevolution_functions`, ... load the Python/Cython code of
    `model`: the project's own modules (conformal) or verification/'s stand-ins (M1, M2), which read
    the case JSON written to workdir (lattice and friction from `case`)."""
    if model == "conformal":
        prepare_project_cwd(workdir)
        sys.path.insert(0, PROJECT)
        return None
    case = dict({"model": model, "eta_over_Tc": 0.0, "dr": 0.02, "dt": 0.002, "R": 23.0, "t_max": 1.0},
                **(case or {}))
    path = os.path.join(workdir, "case.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(case, fh)
    os.environ["VERIF_CASE"] = path
    sys.path[:0] = [VERIF, PROJECT]
    return path


def rel_error(c, p):
    """Largest |c - p| / max(|p|, 1e-12 max|p|) and where it occurs."""
    c, p = np.asarray(c, float), np.asarray(p, float)
    scale = np.maximum(np.abs(p), 1e-12 * np.max(np.abs(p)) if p.size and np.max(np.abs(p)) > 0 else 1e-300)
    err = np.abs(c - p) / scale
    bad = ~np.isfinite(c) | ~np.isfinite(p)
    err[bad & (np.isfinite(c) != np.isfinite(p))] = np.inf
    err[bad & ~np.isfinite(c) & ~np.isfinite(p)] = 0.0
    i = int(np.argmax(err)) if err.size else 0
    return (float(err[i]) if err.size else 0.0), i
