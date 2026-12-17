"""The model functions on the GPU against the host code and the Python/Cython code.

For each model (conformal B-L, M1, M2) the same points as cpp/validation/compare_functions.py: V_T and
its five derivatives on a (phi, T) grid, the thermal functions J_b0..J_b3 on 1e-6 < z < 1e6
(conformal model) and the T, p, v solver on states with |v| up to 0.95:

  gpu     field_fluid_cuda --dump-functions        evaluated on the GPU
  msvc    field_fluid_cuda --dump-functions-host   the C++ code, built by MSVC (host part of the CUDA build)
  g++     cpp/bin/field_fluid --dump-functions     the C++ code, g++ build
  python  the project's Cython modules             (compare_functions.py --exe ... --json-out ...)

Reported per function and pair: the fraction of bit-identical values and the largest relative
difference (relative to max(|value|, 1e-12 max|value|), as in compare_functions.py). The solver
states (tau, Z) are made by the host code of each executable, so for the conformal model the g++
pairs also contain the (tiny) differences of those inputs.

Writes <runs-dir>/device_functions.json (default: cpp/validation/runs/compare).
Usage: python compare_device_functions.py [--cuda-exe PATH] [--cpp-exe PATH] [--runs-dir DIR]
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(os.path.dirname(HERE))
VALID = os.path.join(PROJECT, "cpp", "validation")
sys.path.insert(0, VALID)
from common import EXE, config_args, rel_error  # noqa: E402

CUDA_EXE = os.path.join(PROJECT, "cuda", "bin", "field_fluid_cuda.exe" if os.name == "nt" else "field_fluid_cuda")
FUNCTIONS = ["VT", "dVTdphi", "dVTdT", "d2VTdphidT", "d2VTdT2", "d3VTdT3"]
THERMAL = ["J0", "J1", "J2", "J3"]
SOLVER = [("s_T", "solver T"), ("s_P", "solver p"), ("s_v", "solver v")]
PY_NAME = {"J0": "Jb0", "J1": "Jb1", "J2": "Jb2", "J3": "Jb3"}


def dump(exe, flag, model, path):
    subprocess.run([exe, flag, config_args(model)[0], path] + config_args(model)[1:], check=True,
                   stdout=subprocess.DEVNULL)
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def pair(a, b):
    a, b = np.ascontiguousarray(a, dtype=float), np.ascontiguousarray(b, dtype=float)
    err, _ = rel_error(a, b)
    return dict(bit_identical=float(np.mean(a.view(np.int64) == b.view(np.int64))), max_rel=err)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cuda-exe", default=CUDA_EXE)
    ap.add_argument("--cpp-exe", default=EXE)
    ap.add_argument("--runs-dir", default=os.path.join(VALID, "runs", "compare"))
    args = ap.parse_args()
    out = {}
    with tempfile.TemporaryDirectory(prefix="ff_devfun_") as work:
        for model in ("conformal", "M1", "M2"):
            gpu = dump(args.cuda_exe, "--dump-functions", model, os.path.join(work, f"{model}_gpu.npz"))
            msvc = dump(args.cuda_exe, "--dump-functions-host", model, os.path.join(work, f"{model}_msvc.npz"))
            gxx = dump(args.cpp_exe, "--dump-functions", model, os.path.join(work, f"{model}_gxx.npz"))
            js = os.path.join(work, f"{model}_python.json")
            subprocess.run([sys.executable, os.path.join(VALID, "compare_functions.py"), "--model", model,
                            "--exe", args.cuda_exe, "--json-out", js], stdout=subprocess.DEVNULL)
            with open(js, encoding="utf-8") as fh:
                py = json.load(fh)
            rows = {}
            keys = FUNCTIONS + (THERMAL if "z" in gpu else []) + [k for k, _ in SOLVER]
            for k in keys:
                label = dict(SOLVER).get(k, k)
                rows[label] = {"gpu|msvc": pair(gpu[k], msvc[k]), "gpu|g++": pair(gpu[k], gxx[k]),
                               "msvc|g++": pair(msvc[k], gxx[k]), "points": int(gpu[k].size)}
                p = py.get(PY_NAME.get(k, label))
                if p:
                    rows[label]["gpu|python"] = dict(bit_identical=p["bit_identical"], max_rel=p["max_rel"])
            out[model] = rows
            print(f"\n== {model}: fraction bit-identical / largest relative difference ==")
            print(f"  {'function':12s} {'points':>6s}" + "".join(f"{p:>22s}" for p in
                                                             ("gpu|msvc", "gpu|g++", "msvc|g++", "gpu|python")))
            for label, r in rows.items():
                cells = "".join(f"{100 * r[p]['bit_identical']:9.1f}% {r[p]['max_rel']:9.1e}  " if p in r else f"{'--':>22s}"
                                for p in ("gpu|msvc", "gpu|g++", "msvc|g++", "gpu|python"))
                print(f"  {label:12s} {r['points']:6d} {cells}")
    os.makedirs(args.runs_dir, exist_ok=True)
    path = os.path.join(args.runs_dir, "device_functions.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nwritten", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
