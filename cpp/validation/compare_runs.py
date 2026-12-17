"""Compare a C++ time evolution with the project's run.py, snapshot by snapshot.

Both codes start from the same initial field: the Python critical bubble (CosmoTransitions, as in
bubble.py) is saved to phi_initial.npy and handed to the C++ run as initial_profile, so that only
the time stepping is compared. Python runs unchanged:
  M1, M2     verification/run_case.py (polynomial stand-ins of parameters, lattice, potential, bubble);
  conformal  the project's own run.py, parameters.py, lattice.py and bubble.py, started in a scratch
             folder (its outputs, e.g. critical_bubble.npz, go there).
Snapshots are written every 500 steps by both. Differences are reported as max |C++ - Python| over
the nodes 0..N-1 divided by max |Python| (node N is never evolved; run.py leaves uninitialised
memory in tau and Z there).

Usage: python compare_runs.py [--model M2] [--eta-over-Tc 0.4] [--steps 1000] [--keep]
       python compare_runs.py --model conformal --steps 500      (Python takes a few minutes)
       python compare_runs.py --model conformal --steps 500 --consistent-eos
       python compare_runs.py --model M2 --steps 2000 --centred-fluxes
The scratch folder is deleted unless --keep is given. --consistent-eos (conformal model): both codes
with the equation of state consistent with V_T (parameters.consistent_eos = True for run.py,
consistent_eos = 1 for the C++ code; docs/eos_consistency.pdf). --centred-fluxes: both codes with the
centred-flux fluid step (parameters.centred_fluxes = True, or the case key centred_fluxes for M1/M2,
for run.py; centred_fluxes = 1 for the C++ code).
"""
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import PROJECT, VERIF, config_args, prepare_project_cwd, run_exe  # noqa: E402

KEYS = ["phi", "phidot", "psi", "v", "T", "P", "tau", "Z"]
POLY = {"dr": 0.02, "dt": 0.002, "R": 23.0}            # verification/expected.json settings
DT = {"conformal": 1e-6, "M1": POLY["dt"], "M2": POLY["dt"]}


def load_run_case_module():
    spec = importlib.util.spec_from_file_location("run_case", os.path.join(VERIF, "run_case.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def python_reference(model, work, steps, eta, consistent=False, centred=False):
    """Internal mode: dump the Python initial field, then run run.py for `steps` steps."""
    import numpy as np  # noqa: F811
    if model in ("M1", "M2"):
        case_dir = os.path.join(work, "py")
        os.makedirs(case_dir, exist_ok=True)
        case = dict(model=model, eta_over_Tc=eta, t_max=steps * POLY["dt"], **POLY)
        if centred:
            case["centred_fluxes"] = True        # read by verification/parameters.py
        with open(os.path.join(case_dir, "case.json"), "w", encoding="utf-8") as fh:
            json.dump(case, fh)
        os.environ["VERIF_CASE"] = os.path.join(case_dir, "case.json")
        sys.path[:0] = [VERIF, PROJECT]
        os.chdir(case_dir)
        import initialization  # noqa: E402  (verification/initialization.py, runs the bounce)
        np.save(os.path.join(work, "phi_initial.npy"), np.asarray(initialization.phi, dtype=float))
        return load_run_case_module().main(case_dir)

    # conformal: the project's own modules, run in a scratch folder
    rc = load_run_case_module()                      # only for its tqdm stand-in
    case_dir = os.path.join(work, "py")
    os.makedirs(os.path.join(case_dir, "benchmarks_data", "point_1"), exist_ok=True)   # parameters.index = 1
    prepare_project_cwd(case_dir)
    sys.path.insert(0, PROJECT)
    import parameters  # noqa: E402  (Cpotential.pyx reads consistent_eos from it when imported)
    parameters.consistent_eos = bool(consistent)
    parameters.centred_fluxes = bool(centred)        # read by run.py
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None
    sys.modules["tqdm"] = rc.tqdm_standin(steps)
    import initialization  # noqa: E402  (project's: bubble.py + CosmoTransitions)
    np.save(os.path.join(work, "phi_initial.npy"), np.asarray(initialization.phi, dtype=float))
    import runpy
    t0 = time.time()
    status = "ok"
    try:
        runpy.run_path(os.path.join(PROJECT, "run.py"), run_name="__main__")
    except BaseException as exc:  # noqa: BLE001
        status = f"failed: {exc!r}"
    info = {"status": status, "elapsed_s": time.time() - t0, "time_loop": dict(rc.LOOP_STATS)}
    with open(os.path.join(case_dir, "run_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    return 0 if status == "ok" else 1


def snapshot_dir_python(work, model):
    return os.path.join(work, "py", "benchmarks_data", "point_1" if model == "conformal" else "point_0")


def compare(work, model, steps):
    py_dir, cpp_dir = snapshot_dir_python(work, model), os.path.join(work, "cpp")
    rows = []
    for s in range(500, steps + 1, 500):
        a = os.path.join(py_dir, f"profiles_step_new{s}.npz")
        b = os.path.join(cpp_dir, f"profiles_step_new{s}.npz")
        if not (os.path.exists(a) and os.path.exists(b)):
            print(f"  step {s}: snapshot missing ({'python' if not os.path.exists(a) else 'C++'})")
            continue
        p, c = np.load(a), np.load(b)
        n = p["r"].size - 1
        errs = {}
        for k in KEYS:
            scale = np.max(np.abs(p[k][:n]))
            errs[k] = float(np.max(np.abs(c[k][:n] - p[k][:n])) / scale) if scale > 0 else float(
                np.max(np.abs(c[k][:n])))
        rows.append((s, errs, float(np.max(np.abs(p["v"][:n])))))
    print(f"\n  max|C++ - Python| / max|Python| over nodes 0..N-1")
    print("  step  " + "".join(f"{k:>10s}" for k in KEYS) + "     max|v|")
    for s, errs, vmax in rows:
        print(f"  {s:5d} " + "".join(f"{errs[k]:10.1e}" for k in KEYS) + f"  {vmax:9.3e}")
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="M2", choices=["M1", "M2", "conformal"])
    ap.add_argument("--eta-over-Tc", type=float, default=0.4, help="friction for M1/M2 (conformal: 0, as in parameters.py)")
    ap.add_argument("--steps", type=int, default=1000, help="time steps (multiple of 500)")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--keep", action="store_true", help="keep the scratch folder")
    ap.add_argument("--consistent-eos", action="store_true", help="conformal model: EoS consistent with V_T in both codes")
    ap.add_argument("--centred-fluxes", action="store_true", help="both codes with the centred-flux fluid step")
    ap.add_argument("--work", help=argparse.SUPPRESS)
    ap.add_argument("--python-reference", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.consistent_eos and args.model != "conformal":
        raise SystemExit("--consistent-eos applies to the conformal model only")

    if args.python_reference:
        return python_reference(args.model, args.work, args.steps, args.eta_over_Tc, args.consistent_eos,
                                args.centred_fluxes)

    work = tempfile.mkdtemp(prefix=f"ff_compare_{args.model}_")
    print(f"scratch folder: {work}")
    try:
        t0 = time.time()
        r = subprocess.run([sys.executable, os.path.abspath(__file__), "--python-reference", "--model", args.model,
                            "--work", work, "--steps", str(args.steps), "--eta-over-Tc", str(args.eta_over_Tc)]
                           + (["--consistent-eos"] if args.consistent_eos else [])
                           + (["--centred-fluxes"] if args.centred_fluxes else []),
                           stdout=subprocess.DEVNULL if args.model != "conformal" else None)
        print(f"Python run.py: exit code {r.returncode} after {time.time() - t0:.0f} s")
        overrides = [f"initial_profile={os.path.join(work, 'phi_initial.npy')}", "t_max=", f"nsteps={args.steps}",
                     "psteps=500", f"output_dir={os.path.join(work, 'cpp')}", f"threads={args.threads}"]
        if args.consistent_eos:
            overrides.append("consistent_eos=1")
        if args.centred_fluxes:
            overrides.append("centred_fluxes=1")
        if args.model in ("M1", "M2"):
            overrides += [f"eta_over_Tc={args.eta_over_Tc}"] + [f"{k}={v}" for k, v in POLY.items()]
        t0 = time.time()
        run_exe(config_args(args.model) + overrides, quiet=True)
        print(f"C++ field_fluid: {time.time() - t0:.1f} s")

        rows = compare(work, args.model, args.steps)
        info_py = json.load(open(os.path.join(work, "py", "run_info.json"), encoding="utf-8"))
        info_cpp = json.load(open(os.path.join(work, "cpp", "run_info.json"), encoding="utf-8"))
        ms_py = info_py.get("time_loop", {}).get("ms_per_step")
        ms_cpp = info_cpp["time_loop"]["ms_per_step"]
        if ms_py:
            print(f"\n  time per step: Python {ms_py:.2f} ms, C++ {ms_cpp:.3f} ms ({ms_py / ms_cpp:.0f}x faster, "
                  f"{info_cpp['threads']} thread(s))")
        worst = max((max(e.values()) for _, e, _ in rows), default=float("inf"))
        print(f"\n  largest relative difference: {worst:.1e}")
        return 0 if rows and worst < 1e-6 else 1
    finally:
        if args.keep:
            print(f"kept {work}")
        else:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
