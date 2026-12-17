"""Check of the experimental executables (build_fct.ps1) on the M2 hybrid of the verification set (eta/Tc = 0.18,
t = 20), all runs from the same Python critical bubble (verification/initialization.py, as compare_runs.py):

1. with the fct keys off, both builds give the results of cpp/bin and cuda/bin bit for bit;
2. low order, FCT and the redesign against the Python drivers, snapshot by snapshot (largest relative
   difference of any field), at dr = 0.02 and (FCT, redesign) 0.01.

  python verification/experiments/fct_port/validate_m2.py --fct DIR --fct2 DIR --fct-dr2 DIR --fct2-dr2 DIR [--work DIR]
DIR: a runs folder of verification/verify.py with the M2 hybrid of the Python driver in DIR/M2_hybrid:
  --fct      driver=verification/experiments/run_fct.py, centred_fluxes=true
  --fct2     driver=verification/experiments/run_fct2.py, centred_fluxes=true, fct_acoustic=1, fct_exp_pre=0.02
  --fct-dr2, --fct2-dr2  the same with dr=0.01, dt=0.001
The low order is verification/runs/verify_centred_fluxes (run.py with centred_fluxes); --lo overrides it.
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
VERIF = os.path.join(PROJECT, "verification")
BUILD = os.environ.get("FF_FCT_BUILD", os.path.join(tempfile.gettempdir(), "ff_fct_build"))
EXE = {"cpp_old": os.path.join(PROJECT, "cpp", "bin", "field_fluid.exe"),
       "cpp": os.path.join(BUILD, "cpp", "bin", "field_fluid.exe"),
       "cuda_old": os.path.join(PROJECT, "cuda", "bin", "field_fluid_cuda.exe"),
       "cuda": os.path.join(BUILD, "cuda", "bin", "field_fluid_cuda.exe")}
CFG = os.path.join(PROJECT, "cpp", "configs", "polynomial_M2.cfg")
KEYS = ["phi", "phidot", "psi", "v", "T", "P", "tau", "Z"]
RED = {"fct": 1, "fct_acoustic": 1, "fct_exp_pre": 0.02}


def python_bubble(work, dr):
    """phi of the Python critical bubble on the lattice with spacing dr (verification/initialization.py)."""
    path = os.path.join(work, f"phi_initial_M2_dr{dr:g}.npy")
    if os.path.exists(path):
        return path
    case_dir = os.path.join(work, f"py_init_{dr:g}")
    os.makedirs(case_dir, exist_ok=True)
    case = dict(model="M2", eta_over_Tc=0.18, t_max=3.0, dr=dr, dt=dr / 10, R=23.0, centred_fluxes=True)
    with open(os.path.join(case_dir, "case.json"), "w", encoding="utf-8") as fh:
        json.dump(case, fh)
    code = ("import os, sys, numpy as np; sys.path[:0] = [{v!r}, {p!r}]; os.chdir({c!r}); import initialization; "
            "np.save({o!r}, np.asarray(initialization.phi, dtype=float))").format(v=VERIF, p=PROJECT, c=case_dir, o=path)
    env = dict(os.environ, VERIF_CASE=os.path.join(case_dir, "case.json"))
    subprocess.run([sys.executable, "-c", code], check=True, env=env, stdout=subprocess.DEVNULL)
    return path


def run(work, name, exe, dr, extra):
    cd = os.path.join(work, "runs", name, "M2_hybrid")
    out = os.path.join(cd, "benchmarks_data", "point_0")
    os.makedirs(out, exist_ok=True)
    case = dict(dr=dr, dt=dr / 10, R=23.0, t_max=20.0, name="M2_hybrid", model="M2", eta_over_Tc=0.18,
                centred_fluxes=True, driver=os.path.basename(exe), **extra)
    with open(os.path.join(cd, "case.json"), "w", encoding="utf-8") as fh:
        json.dump(case, fh, indent=1)
    args = [exe, CFG, "model_preset=M2", "eta_over_Tc=0.18", f"dr={dr}", f"dt={dr / 10}", "R=23", "t_max=20",
            "psteps=500", f"initial_profile={python_bubble(work, dr)}", f"output_dir={out}",
            f"run_info={os.path.join(cd, 'run_info.json')}", "threads=1", "centred_fluxes=1"]
    args += [f"{k}={v}" for k, v in extra.items()]
    t0 = time.time()
    with open(os.path.join(cd, "log.txt"), "w", encoding="utf-8") as log:
        subprocess.run(args, check=True, stdout=log, stderr=log)
    print(f"  ran {name:18s} {time.time() - t0:6.1f} s")
    return cd


def snapshots(cd):
    fs = glob.glob(os.path.join(cd, "benchmarks_data", "point_0", "profiles_step_new*.npz"))
    return {int(re.search(r"new(\d+)\.npz$", f).group(1)): f for f in fs}


def worst_abs(a, b):
    sa, sb = snapshots(a), snapshots(b)
    w = 0.0
    for s in sorted(set(sa) & set(sb)):
        za, zb = np.load(sa[s]), np.load(sb[s])
        for k in za.files:
            if za[k].size:
                w = max(w, float(np.max(np.abs(za[k] - zb[k]))))
    return w, len(set(sa) & set(sb))


def rel_by_time(a, b, dr, times=(1, 5, 10, 20)):
    sa, sb = snapshots(a), snapshots(b)
    out = []
    for t in times:
        s = int(round(t / (dr / 10)))
        if s in sa and s in sb:
            za, zb = np.load(sa[s]), np.load(sb[s])
            n = zb["r"].size - 1
            out.append((t, max(float(np.max(np.abs(za[k][:n] - zb[k][:n])) / max(np.max(np.abs(zb[k][:n])), 1e-300))
                               for k in KEYS)))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("fct", "fct2", "fct-dr2", "fct2-dr2"):
        ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--lo", default=os.path.join(VERIF, "runs", "verify_centred_fluxes"))
    ap.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "ff_fct_validate"))
    a = ap.parse_args()
    py = {"lo": a.lo, "fct": a.fct, "fct2": a.fct2, "fct_dr2": a.fct_dr2, "fct2_dr2": a.fct2_dr2}
    py = {k: os.path.join(v, "M2_hybrid") for k, v in py.items()}
    cases = {"lo": (0.02, {}), "fct": (0.02, {"fct": 1}), "fct2": (0.02, RED), "fct_dr2": (0.01, {"fct": 1}),
             "fct2_dr2": (0.01, RED)}
    print("runs (M2 hybrid, t = 20):")
    cd = {}
    for b in ("cpp_old", "cuda_old"):
        cd[b + "_lo"] = run(a.work, b + "_lo", EXE[b], 0.02, {})
    for b in ("cpp", "cuda"):
        for c, (dr, extra) in cases.items():
            cd[f"{b}_{c}"] = run(a.work, f"{b}_{c}", EXE[b], dr, extra)
    print("\n1. fct keys off against cpp/bin and cuda/bin (largest |difference| of any field, all snapshots):")
    for b in ("cpp", "cuda"):
        w, n = worst_abs(cd[f"{b}_lo"], cd[f"{b}_old_lo"])
        print(f"  {b:5s} {n} snapshots: {w:.3g} -> {'PASS (bit for bit)' if w == 0.0 else 'FAIL'}")
    print("\n2. largest relative difference (worst field) against the Python drivers, at t = 1, 5, 10, 20:")
    for b in ("cpp", "cuda"):
        for c in cases:
            line = "  ".join(f"{e:8.1e}" for _, e in rel_by_time(cd[f"{b}_{c}"], py[c], cases[c][0]))
            print(f"  {b:5s} {c:9s} {line}")


if __name__ == "__main__":
    main()
