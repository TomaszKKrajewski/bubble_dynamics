"""Compare the C++ potential, thermal functions and primitive-variable solver with the Python/Cython
code, point by point.

The C++ executable tabulates (field_fluid --dump-functions) V_T and its five derivatives on a
(phi, T) grid, the bosonic thermal functions J_b0..J_b3 on 0 < z < 1e6 (conformal model) and the
T, p, v solver on states with |v| up to 0.95, solved from a starting T 3% off. The same points go
through the project's Cython modules: Cpotential (cpdef functions), thermal_functions/
Cbosonic_thermal_functions and Cevolution_functions.update_Tpv (which calls the Csolver routine).

Usage: python compare_functions.py [--model conformal|M1|M2] [--tolerance 1e-12] [--exe PATH]
                                   [--json-out FILE] [--consistent-eos] [--nzp N] [--save-python FILE]
Without --model all three models are checked (each in its own process, since the conformal and
polynomial Cpotential modules share a name). Exit code 0 when every relative error is below the
tolerance. --exe: another executable with the same --dump-functions option (e.g. the CUDA build,
cuda/bin/field_fluid_cuda, which evaluates the tables on the GPU); --json-out (with --model): the
results as JSON. Conformal model only: --consistent-eos sets consistent_eos = 1 in the executable and
parameters.consistent_eos = True for Cpotential.pyx (see docs/eos_consistency.pdf); --nzp changes
n_Z' on both sides (default: parameters.py); --save-python writes the Python/Cython values to an
.npz file (e.g. to check that a rebuilt module gives bit-identical values).
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import config_args, rel_error, run_exe, setup_python_model  # noqa: E402

FUNCTIONS = ["VT", "dVTdphi", "dVTdT", "d2VTdphidT", "d2VTdT2", "d3VTdT3"]


def same_fraction(c, p):
    c, p = np.ascontiguousarray(c, dtype=float), np.ascontiguousarray(p, dtype=float)
    return float(np.mean(c.view(np.int64) == p.view(np.int64))) if c.size else 1.0


def check_model(model, tol, work, exe=None, json_out=None, consistent=False, nzp=None, save_python=None):
    dump = os.path.join(work, "dump.npz")
    extra = []
    if model == "conformal":
        extra = (["consistent_eos=1"] if consistent else []) + ([f"nZp={nzp:g}"] if nzp is not None else [])
    elif consistent or nzp is not None:
        raise SystemExit("--consistent-eos and --nzp apply to the conformal model only")
    run_exe(["--dump-functions", config_args(model)[0], dump] + config_args(model)[1:] + extra, exe=exe, quiet=True)
    d = np.load(dump)
    setup_python_model(model, work)
    if model == "conformal":
        # Cpotential.pyx reads these from the parameters module when it is imported
        import parameters  # noqa: E402
        parameters.consistent_eos = bool(consistent)
        if nzp is not None:
            parameters.nZp = nzp
            parameters.num_boson_dof = parameters.numBosonDof + nzp
    import Cpotential  # noqa: E402  (the model's own module, see setup_python_model)

    rows, worst, saved = [], 0.0, {}
    for name in FUNCTIONS:
        f = getattr(Cpotential, name)
        py = np.array([f(float(p), float(t)) for p, t in zip(d["phi"], d["T"])])
        saved[name] = py
        err, i = rel_error(d[name], py)
        rows.append((name, d[name].size, err, f"phi={d['phi'][i]:.6g}, T={d['T'][i]:.6g}", same_fraction(d[name], py)))
        worst = max(worst, err)

    if "z" in d.files:
        from thermal_functions import Cbosonic_thermal_functions as Jb  # noqa: E402
        for k in range(4):
            f = getattr(Jb, f"Jb{k}_interpolated")
            py = np.array([f(float(z)) for z in d["z"]])
            err, i = rel_error(d[f"J{k}"], py)
            rows.append((f"Jb{k}", d["z"].size, err, f"z={d['z'][i]:.6g}", same_fraction(d[f"J{k}"], py)))
            worst = max(worst, err)

    # T, p, v solver through Cevolution_functions.update_Tpv (nodes 0..N-1 of arrays of N+1)
    import Cevolution_functions as E  # noqa: E402
    from lattice import N  # noqa: E402
    m = d["s_phi"].size
    T_py, P_py, v_py = np.empty(m), np.empty(m), np.empty(m)
    for start in range(0, m, N):
        idx = np.arange(start, min(start + N, m))
        pad = np.concatenate([idx, np.full(N + 1 - idx.size, idx[-1])])
        T = d["s_Tguess"][pad].copy()
        P, v = np.zeros(N + 1), np.zeros(N + 1)
        E.update_Tpv(T, P, v, d["s_phi"][pad].copy(), d["s_tau"][pad].copy(), d["s_Z"][pad].copy())
        T_py[idx], P_py[idx], v_py[idx] = T[:idx.size], P[:idx.size], v[:idx.size]
    for name, c, p in (("solver T", d["s_T"], T_py), ("solver p", d["s_P"], P_py), ("solver v", d["s_v"], v_py)):
        err, i = rel_error(c, p)
        rows.append((name, m, err, f"phi={d['s_phi'][i]:.6g}, T0={d['s_T0'][i]:.6g}, v0={d['s_v0'][i]:.3g}",
                     same_fraction(c, p)))
        worst = max(worst, err)
    if save_python:
        np.savez(save_python, phi=d["phi"], T=d["T"], s_T=T_py, s_P=P_py, s_v=v_py, **saved)
    # how well the solver recovers the state it started from (same for both codes)
    recov, _ = rel_error(d["s_T"], d["s_T0"])

    print(f"\n== {model}: {os.path.basename(exe) if exe else 'C++'} vs Python/Cython (relative errors) ==")
    for name, n, err, where, same in rows:
        print(f"  {name:12s} {n:6d} points  max rel. error {err:9.2e}  bit-identical {100 * same:5.1f}%  "
              f"({'ok' if err <= tol else 'FAIL'}; worst at {where})")
    print(f"  solver recovers the original T to {recov:.1e} (both codes)")
    if json_out:
        with open(json_out, "w", encoding="utf-8") as fh:
            json.dump({name: dict(points=n, max_rel=err, bit_identical=same, worst_at=where)
                       for name, n, err, where, same in rows}, fh, indent=1)
    return worst <= tol


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["conformal", "M1", "M2"])
    ap.add_argument("--tolerance", type=float, default=1e-12)
    ap.add_argument("--exe", help="executable that writes the tables (default: the C++ build)")
    ap.add_argument("--json-out", help="with --model: write the results to this JSON file")
    ap.add_argument("--consistent-eos", action="store_true", help="conformal model: consistent_eos = 1 on both sides")
    ap.add_argument("--nzp", type=float, help="conformal model: n_Z' on both sides (default: parameters.py)")
    ap.add_argument("--save-python", help="with --model: write the Python/Cython values to this .npz file")
    args = ap.parse_args()
    exe = os.path.abspath(args.exe) if args.exe else None
    if args.model:
        work = tempfile.mkdtemp(prefix=f"ff_functions_{args.model}_")
        try:
            json_out = os.path.abspath(args.json_out) if args.json_out else None
            save = os.path.abspath(args.save_python) if args.save_python else None
            return 0 if check_model(args.model, args.tolerance, work, exe, json_out, args.consistent_eos, args.nzp,
                                    save) else 1
        finally:
            os.chdir(os.path.dirname(os.path.abspath(__file__)))
            shutil.rmtree(work, ignore_errors=True)
    failed = 0
    for model in ("conformal", "M1", "M2"):
        conformal_only = []
        if model == "conformal":
            conformal_only = (["--consistent-eos"] if args.consistent_eos else []) + \
                             (["--nzp", str(args.nzp)] if args.nzp is not None else [])
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--model", model,
                            "--tolerance", str(args.tolerance)] + (["--exe", exe] if exe else []) + conformal_only)
        failed += r.returncode != 0
    print(f"\n{3 - failed}/3 models agree within {args.tolerance:g}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
