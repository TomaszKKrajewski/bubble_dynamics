"""Compare the C++ code with the project's run.py on the whole benchmark set.

Benchmarks: the five cases of the verification set (verification/expected.json: benchmarks M1 and M2
of arXiv:2303.18216, deflagration, hybrid and detonation; N = 1150, 10 000 steps) and the production
model (conformal B-L of parameters.py and lattice.py, N = 10 000), of which the first
--production-steps steps are run (run.py needs about 0.4 s per step there).

For every benchmark, in <runs-dir>/<case>/:
  py/          run.py, unchanged (compare_runs.py --python-reference). phi_initial.npy next to it is
               the critical bubble it started from (bubble.py: CosmoTransitions, default tolerances).
  cpp/         C++ from the same initial field                        C++ vs run.py
  cpp_ulp/     C++ from that field moved by one ulp at every node     sensitivity to rounding
  cpp_msvc/    as cpp/, MSVC build (--msvc-exe)                       sensitivity to compiler/libm
  cpp_serial/  as cpp/, build without OpenMP (--serial-exe)           must be bit-identical to cpp/
  cpp_bounce/  C++ with its own critical bubble (full C++ pipeline)
  threads_<k>/ production only: as cpp/ with k OpenMP threads         must be bit-identical to cpp/
  msvc_threads_<k>/  the same with the MSVC build                     must be bit-identical to cpp_msvc/
               (snapshots deleted after the check unless --keep-thread-runs; run_info.json kept)
  cuda/        CUDA version (cuda/bin/field_fluid_cuda, --cuda-exe), same initial field
  cpp_msvc_recip/  polynomial benchmarks: MSVC build with pow(x, -1) of update_phidot written as 1/x
               (--msvc-recip-exe, cuda/validation/build_msvc_reference.py)   must be bit-identical to cuda/
  gpu_b<k>_g<m>/  CUDA with k threads per block and m steps per CUDA graph (0: no graph)
               must be bit-identical to cuda/ (snapshots deleted as for threads_<k>)

Compared: every snapshot (every 500 steps) and field (phi, phidot, psi, v, T, P, tau, Z) on the nodes
0..N-1 (node N is never evolved, and run.py leaves uninitialised memory in tau and Z there):
max|a - b| / max|b| and the fraction of bit-identical values; for the verification cases also the
stationary wall velocity xi_w, the solution type, v_max and T_max (verification/analyze.py).
Everything goes to <runs-dir>/summary.json; docs/make_cpp_comparison.py turns it into the tables
and figures of docs/cpp_comparison.tex.

Usage: python compare_benchmarks.py [--phases python,cpp,threads,cuda,gpu,compare] [--cases A,B]
           [--production-steps 10000] [--jobs 6] [--msvc-exe PATH] [--serial-exe PATH]
           [--cuda-exe PATH] [--msvc-recip-exe PATH] [--block-sizes 32,64,128,256]
           [--thread-counts 1,2,4,8,20] [--force] [--keep-thread-runs] [--runs-dir DIR]
A phase skips runs that already have results for the requested number of steps (--force reruns
them); C++ runs are redone when the Python initial field is newer than them.
"""
import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import EXE, PROJECT, VERIF, config_args  # noqa: E402

sys.path.insert(0, VERIF)
from analyze import analyse_case  # noqa: E402

KEYS = ["phi", "phidot", "psi", "v", "T", "P", "tau", "Z"]
# (candidate, reference): what each comparison measures
PAIRS = [("cpp", "py"), ("cpp_msvc", "py"), ("cpp_bounce", "py"),
         ("cpp_ulp", "cpp"), ("cpp_msvc", "cpp"), ("cpp_serial", "cpp"),
         ("cuda", "py"), ("cuda", "cpp"), ("cuda", "cpp_msvc"), ("cuda", "cpp_msvc_recip")]
CUDA_EXE = os.path.join(PROJECT, "cuda", "bin", "field_fluid_cuda.exe" if os.name == "nt" else "field_fluid_cuda")
MSVC_RECIP_EXE = os.path.join(PROJECT, "cuda", "validation", "msvc_build", "field_fluid_msvc_recip.exe")


def benchmark_cases(production_steps):
    with open(os.path.join(VERIF, "expected.json"), encoding="utf-8") as fh:
        exp = json.load(fh)
    s = exp["settings"]
    cases = [dict(name=name, model=c["model"], eta_over_Tc=c["eta_over_Tc"], dr=s["dr"], dt=s["dt"], R=s["R"],
                  t_max=s["t_max"], steps=int(round(s["t_max"] / s["dt"])), expected=c)
             for name, c in exp["cases"].items()]
    cases.append(dict(name="production", model="conformal", eta_over_Tc=0.0, dr=1e-5, dt=1e-6, R=0.1,
                      t_max=production_steps * 1e-6, steps=production_steps))
    return cases, exp["fit_from"]


def snapshot_dir(run_dir, model):
    """run.py writes to benchmarks_data/point_<index>: index 0 (verification/parameters.py) or 1
    (parameters.py); the C++ runs use the same layout."""
    return os.path.join(run_dir, "benchmarks_data", "point_1" if model == "conformal" else "point_0")


def snapshot_files(run_dir, model):
    files = glob.glob(os.path.join(snapshot_dir(run_dir, model), "profiles_step_new*.npz"))
    return {int(re.search(r"new(\d+)\.npz$", f).group(1)): f for f in files}


def read_json(path):
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- runs

def run_python(case, case_dir, force):
    """run.py on one benchmark (in its own process; the polynomial and conformal Cpotential modules
    share a name). Saves the initial field to <case_dir>/phi_initial.npy."""
    py = os.path.join(case_dir, "py")
    info = read_json(os.path.join(py, "run_info.json"))
    if not force and info.get("status") == "ok" and info.get("time_loop", {}).get("steps") == case["steps"] \
            and os.path.exists(os.path.join(case_dir, "phi_initial.npy")):
        return "ok (existing)"
    clear_dir(py)
    with open(os.path.join(case_dir, "py_log.txt"), "w", encoding="utf-8") as log:
        subprocess.run([sys.executable, os.path.join(HERE, "compare_runs.py"), "--python-reference",
                        "--model", case["model"], "--work", case_dir, "--steps", str(case["steps"]),
                        "--eta-over-Tc", str(case["eta_over_Tc"])], stdout=log, stderr=subprocess.STDOUT)
    return read_json(os.path.join(py, "run_info.json")).get("status", "missing")


def cpp_overrides(case, run_dir, initial_profile=None, threads=0):
    args = ["t_max=", f"nsteps={case['steps']}", "psteps=500", f"output_dir={snapshot_dir(run_dir, case['model'])}",
            f"run_info={os.path.join(run_dir, 'run_info.json')}", f"threads={threads}"]
    if case["model"] in ("M1", "M2"):
        args += [f"eta_over_Tc={case['eta_over_Tc']}", f"dr={case['dr']}", f"dt={case['dt']}", f"R={case['R']}"]
    if initial_profile:
        args.append(f"initial_profile={initial_profile}")
    return args


def clear_dir(path):
    """Empty a run folder. A cloud-synced folder (e.g. Google Drive) can hold a file open for a
    moment, so retry, and in the end delete what can be deleted."""
    for _ in range(5):
        shutil.rmtree(path, ignore_errors=True)
        if not os.path.exists(path):
            break
        time.sleep(1.0)
    for root, _, files in os.walk(path, topdown=False):
        for f in files:
            try:
                os.remove(os.path.join(root, f))
            except OSError:
                pass
    os.makedirs(path, exist_ok=True)


def run_cpp(case, case_dir, variant, exe, initial_profile=None, threads=0, force=False, extra=()):
    run_dir = os.path.join(case_dir, variant)
    info_path = os.path.join(run_dir, "run_info.json")
    phi_path = os.path.join(case_dir, "phi_initial.npy")
    stale = os.path.exists(info_path) and os.path.exists(phi_path) and \
        os.path.getmtime(info_path) < os.path.getmtime(phi_path)
    info = read_json(info_path)
    if not force and not stale and info.get("status") == "ok" and info.get("nsteps") == case["steps"]:
        return info
    clear_dir(run_dir)
    with open(os.path.join(run_dir, "case.json"), "w", encoding="utf-8") as fh:   # for analyze.py
        json.dump({k: case[k] for k in ("name", "model", "eta_over_Tc", "dr", "dt", "R", "t_max")}, fh, indent=1)
    with open(os.path.join(run_dir, "log.txt"), "w", encoding="utf-8") as log:
        cmd = [exe, *config_args(case["model"]), *cpp_overrides(case, run_dir, initial_profile, threads), *extra]
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    return read_json(info_path) or {"status": "missing"}


def ulp_profile(case_dir):
    """The Python initial field with every nonzero value moved up by one ulp."""
    phi = np.load(os.path.join(case_dir, "phi_initial.npy"))
    out = os.path.join(case_dir, "phi_initial_ulp.npy")
    np.save(out, np.where(phi != 0.0, np.nextafter(phi, np.inf), phi))
    return out


# ---------------------------------------------------------------- comparisons

def compare_runs(cand_dir, ref_dir, model):
    """Per snapshot: max|a - b| / max|b| per field (nodes 0..N-1) and the fraction of bit-identical
    values over all fields."""
    a_files, b_files = snapshot_files(cand_dir, model), snapshot_files(ref_dir, model)
    rows = []
    for step in sorted(set(a_files) & set(b_files)):
        a, b = np.load(a_files[step]), np.load(b_files[step])
        n = b["r"].size - 1
        rel, same, total = {}, 0, 0
        for k in KEYS:
            x, y = np.asarray(a[k][:n], dtype=float), np.asarray(b[k][:n], dtype=float)
            scale = float(np.max(np.abs(y)))
            diff = float(np.max(np.abs(x - y)))
            rel[k] = diff / scale if scale > 0 else diff
            same += int(np.count_nonzero(x.view(np.int64) == y.view(np.int64)))
            total += n
        grid_same = all(np.array_equal(a[k][:n + 1], b[k][:n + 1]) for k in ("r", "xi"))
        rows.append(dict(step=step, rel=rel, bit_identical=same / total, grid_identical=bool(grid_same),
                         max_abs_v=float(np.max(np.abs(b["v"][:n])))))
    out = dict(steps=[r["step"] for r in rows], rows=rows)
    if rows:
        out["max_rel"] = {k: max(r["rel"][k] for r in rows) for k in KEYS}
        out["max_rel_all"] = max(out["max_rel"].values())
        out["final_rel"] = rows[-1]["rel"]
        out["bit_identical_final"] = rows[-1]["bit_identical"]
        out["bit_identical_min"] = min(r["bit_identical"] for r in rows)
        out["first_step_not_identical"] = next((r["step"] for r in rows if r["bit_identical"] < 1.0), None)
    return out


def bitwise_identical(cand_dir, ref_dir, model):
    """True when every array of every snapshot is bit-for-bit the same (all keys, all nodes)."""
    a_files, b_files = snapshot_files(cand_dir, model), snapshot_files(ref_dir, model)
    if not a_files or set(a_files) != set(b_files):
        return False, 0
    for step in a_files:
        a, b = np.load(a_files[step]), np.load(b_files[step])
        if set(a.files) != set(b.files):
            return False, len(a_files)
        for k in a.files:
            if a[k].tobytes() != b[k].tobytes():
                return False, len(a_files)
    return True, len(a_files)


def observables(run_dir, fit_from):
    res, _ = analyse_case(run_dir, fit_from)
    keep = ("status", "xi_w", "drift", "type_by_xi", "type_by_profile", "v_max", "T_max_over_Tc", "noise_rms",
            "R_wall_final", "alpha", "c_J")
    return {k: res.get(k) for k in keep}


def bounce_comparison(case, case_dir):
    """Initial fields of the two codes: the Python bubble (CosmoTransitions as called by bubble.py)
    against the C++ bounce."""
    phi_py = np.load(os.path.join(case_dir, "phi_initial.npy"))
    out_dir = snapshot_dir(os.path.join(case_dir, "cpp_bounce"), case["model"])
    cb = os.path.join(out_dir, "critical_bubble.npz")
    if not os.path.exists(cb):
        return {}
    phi_cpp = np.load(cb)["phi"]
    b = np.load(os.path.join(out_dir, "bounce_profile.npz"))
    vt = float(b["vt"][0])
    d = np.abs(phi_cpp - phi_py)
    j = int(np.argmax(d))
    r = np.load(cb)["r"]
    res = dict(phi0_py=float(phi_py[0]), phi0_cpp=float(phi_cpp[0]), vt=vt, S3_over_T_cpp=float(b["S3"][0] / b["T"][0]),
               rel_dphi0=float((phi_py[0] - phi_cpp[0]) / phi_cpp[0]), max_dphi_over_vt=float(d[j] / vt),
               r_max_dphi=float(r[j]), virial=float(b["virial"][0]))
    m = re.search(r"S3/Tn = ([0-9.]+)", open(os.path.join(case_dir, "py_log.txt"), encoding="utf-8",
                                               errors="replace").read()) if os.path.exists(
        os.path.join(case_dir, "py_log.txt")) else None
    if m:
        res["S3_over_T_py_log"] = float(m.group(1))       # verification/bubble.py prints it to 0.1
    return res


def initial_plasma_comparison(case, case_dir):
    """P, tau, Z that each code computes from the same initial phi (only the production model's
    initialization.py saves them, as critical_plasma.npz)."""
    a = os.path.join(case_dir, "py", "critical_plasma.npz")
    b = os.path.join(snapshot_dir(os.path.join(case_dir, "cpp"), case["model"]), "critical_plasma.npz")
    if not (os.path.exists(a) and os.path.exists(b)):
        return {}
    p, c = np.load(a), np.load(b)
    out = {}
    for k in ("P", "tau", "Z"):
        y, x = np.asarray(p[k], dtype=float), np.asarray(c[k], dtype=float)
        scale = float(np.max(np.abs(y)))
        diff = float(np.max(np.abs(x - y)))
        out[k] = dict(max_rel=diff / scale if scale > 0 else diff,
                      bit_identical=float(np.mean(x.view(np.int64) == y.view(np.int64))))
    return out


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phases", default="python,cpp,threads,cuda,gpu,compare")
    ap.add_argument("--cases", help="comma-separated subset of the benchmark names")
    ap.add_argument("--production-steps", type=int, default=10000,
                    help="steps of the production model (multiple of 500; run.py: about 1 hour for 10000)")
    ap.add_argument("--jobs", type=int, default=6, help="Python runs at the same time")
    ap.add_argument("--msvc-exe", help="C++ executable built with MSVC (cl /std:c++17 /O2 /EHsc /openmp src\\*.cpp)")
    ap.add_argument("--serial-exe", help="C++ executable built without OpenMP (build.ps1 -NoOpenMP)")
    ap.add_argument("--cuda-exe", default=CUDA_EXE if os.path.exists(CUDA_EXE) else None,
                    help="CUDA build (cuda/build.ps1); default cuda/bin/field_fluid_cuda if built")
    ap.add_argument("--msvc-recip-exe", default=MSVC_RECIP_EXE if os.path.exists(MSVC_RECIP_EXE) else None,
                    help="MSVC build with 1/x in update_phidot (cuda/validation/build_msvc_reference.py)")
    ap.add_argument("--block-sizes", default="32,64,128,256", help="CUDA threads per block for the gpu phase")
    ap.add_argument("--thread-counts", default="1,2,4,8,20")
    ap.add_argument("--keep-thread-runs", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs", "compare"))
    args = ap.parse_args()
    phases = set(args.phases.split(","))
    cases, fit_from = benchmark_cases(args.production_steps)
    if args.cases:
        wanted = set(args.cases.split(","))
        cases = [c for c in cases if c["name"] in wanted]
    os.makedirs(args.runs_dir, exist_ok=True)
    cdir = {c["name"]: os.path.join(args.runs_dir, c["name"]) for c in cases}

    if "python" in phases:
        print(f"run.py on {len(cases)} benchmark(s), {args.jobs} at a time ...", flush=True)
        t0 = time.time()
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            futs = {c["name"]: pool.submit(run_python, c, cdir[c["name"]], args.force) for c in cases}
            for name, f in futs.items():
                print(f"  {name:18s} {f.result()}", flush=True)
        print(f"  ({time.time() - t0:.0f} s)")

    ready = [c for c in cases if read_json(os.path.join(cdir[c["name"]], "py", "run_info.json")).get("status") == "ok"
             and os.path.exists(os.path.join(cdir[c["name"]], "phi_initial.npy"))]
    for c in cases:
        if c not in ready:
            print(f"  {c['name']}: no finished run.py reference yet, skipped")

    if "cpp" in phases:
        for c in ready:
            d = cdir[c["name"]]
            phi = os.path.join(d, "phi_initial.npy")
            jobs = [("cpp", EXE, phi), ("cpp_ulp", EXE, ulp_profile(d)), ("cpp_bounce", EXE, None)]
            if args.msvc_exe:
                jobs.append(("cpp_msvc", args.msvc_exe, phi))
            if args.serial_exe:
                jobs.append(("cpp_serial", args.serial_exe, phi))
            for variant, exe, init in jobs:
                info = run_cpp(c, d, variant, exe, init, force=args.force)
                print(f"  {c['name']:18s} {variant:11s} {info.get('status', '?'):6s} "
                      f"{info.get('time_loop', {}).get('ms_per_step', float('nan')):8.3f} ms/step, "
                      f"{info.get('threads', '?')} thread(s)", flush=True)

    if "threads" in phases:
        builds = [("threads", EXE, "cpp")] + ([("msvc_threads", args.msvc_exe, "cpp_msvc")] if args.msvc_exe else [])
        for c in ready:
            if c["model"] != "conformal":
                continue
            d = cdir[c["name"]]
            for prefix, exe, ref in builds:
                for k in [int(x) for x in args.thread_counts.split(",")]:
                    variant = f"{prefix}_{k}"
                    info = run_cpp(c, d, variant, exe, os.path.join(d, "phi_initial.npy"), threads=k, force=True)
                    same, n = bitwise_identical(os.path.join(d, variant), os.path.join(d, ref), c["model"])
                    with open(os.path.join(d, variant, "bitwise.json"), "w", encoding="utf-8") as fh:
                        json.dump({"reference": ref, "bit_identical_to_reference": same, "snapshots": n}, fh)
                    print(f"  {c['name']:18s} {variant:15s}: {info['time_loop']['ms_per_step']:8.3f} ms/step, "
                          f"bit-identical to {ref}/: {same} ({n} snapshots)", flush=True)
                    if not args.keep_thread_runs:
                        shutil.rmtree(os.path.join(d, variant, "benchmarks_data"), ignore_errors=True)

    cuda_ok = bool(args.cuda_exe) and os.path.exists(args.cuda_exe)
    if ("cuda" in phases or "gpu" in phases) and not cuda_ok:
        print("CUDA executable not found (build it with cuda/build.ps1 or pass --cuda-exe): cuda/gpu phases skipped")

    if "cuda" in phases and cuda_ok:
        for c in ready:
            d = cdir[c["name"]]
            phi = os.path.join(d, "phi_initial.npy")
            jobs = [("cuda", args.cuda_exe, phi)]
            if args.msvc_recip_exe and c["model"] != "conformal":   # eta = 0 there: pow(1, -1) = 1/1
                jobs.append(("cpp_msvc_recip", args.msvc_recip_exe, phi))
            for variant, exe, init in jobs:
                info = run_cpp(c, d, variant, exe, init, force=args.force)
                gpu = info.get("gpu", {})
                print(f"  {c['name']:18s} {variant:15s} {info.get('status', '?'):6s} "
                      f"{info.get('time_loop', {}).get('ms_per_step', float('nan')):8.4f} ms/step"
                      + (f" (kernels {gpu['kernel_ms_per_step']:.4f}), {gpu.get('name')}" if gpu else
                         f", {info.get('threads', '?')} thread(s)"), flush=True)

    if "gpu" in phases and cuda_ok:
        for c in ready:
            d = cdir[c["name"]]
            for bs in [int(x) for x in args.block_sizes.split(",")]:
                for graph in (250, 0):
                    variant = f"gpu_b{bs}_g{graph}"
                    info = run_cpp(c, d, variant, args.cuda_exe, os.path.join(d, "phi_initial.npy"), force=True,
                                   extra=[f"block_size={bs}", f"graph_steps={graph}"])
                    same, n = bitwise_identical(os.path.join(d, variant), os.path.join(d, "cuda"), c["model"])
                    with open(os.path.join(d, variant, "bitwise.json"), "w", encoding="utf-8") as fh:
                        json.dump({"reference": "cuda", "bit_identical_to_reference": same, "snapshots": n}, fh)
                    print(f"  {c['name']:18s} {variant:15s}: {info['time_loop']['ms_per_step']:8.4f} ms/step, "
                          f"bit-identical to cuda/: {same} ({n} snapshots)", flush=True)
                    if not args.keep_thread_runs:
                        shutil.rmtree(os.path.join(d, variant, "benchmarks_data"), ignore_errors=True)

    if "compare" in phases:
        summary_path = os.path.join(args.runs_dir, "summary.json")
        summary = read_json(summary_path) or {}
        summary.update(generated=time.strftime("%Y-%m-%d %H:%M:%S"), exe=EXE, msvc_exe=args.msvc_exe,
                       serial_exe=args.serial_exe, cuda_exe=args.cuda_exe, msvc_recip_exe=args.msvc_recip_exe,
                       fit_from=fit_from)
        summary.setdefault("cases", {})
        for c in ready:
            d = cdir[c["name"]]
            py_info = read_json(os.path.join(d, "py", "run_info.json"))
            entry = dict(model=c["model"], eta_over_Tc=c["eta_over_Tc"], steps=c["steps"], dr=c["dr"], dt=c["dt"],
                         R=c["R"], expected=c.get("expected"),
                         python=dict(status=py_info.get("status"), elapsed_s=py_info.get("elapsed_s"),
                                     ms_per_step=py_info.get("time_loop", {}).get("ms_per_step")),
                         runs={}, comparisons={}, threads={})
            for variant in ("cpp", "cpp_ulp", "cpp_msvc", "cpp_serial", "cpp_bounce", "cuda", "cpp_msvc_recip"):
                info = read_json(os.path.join(d, variant, "run_info.json"))
                if info:
                    entry["runs"][variant] = dict(status=info.get("status"), threads=info.get("threads"), N=info.get("N"),
                                                  ms_per_step=info.get("time_loop", {}).get("ms_per_step"),
                                                  seconds=info.get("time_loop", {}).get("seconds"))
                    if info.get("gpu"):
                        entry["runs"][variant]["gpu"] = info["gpu"]
            for cand, ref in PAIRS:
                if os.path.isdir(os.path.join(d, cand)) and os.path.isdir(os.path.join(d, ref)):
                    entry["comparisons"][f"{cand}|{ref}"] = compare_runs(os.path.join(d, cand), os.path.join(d, ref),
                                                                         c["model"])
            if os.path.isdir(os.path.join(d, "cpp_serial")):
                entry["serial_bitwise"] = bitwise_identical(os.path.join(d, "cpp_serial"), os.path.join(d, "cpp"),
                                                            c["model"])[0]
            for cand, ref in (("cuda", "cpp_msvc_recip"), ("cuda", "cpp_msvc"), ("cuda", "cpp"), ("cuda", "py")):
                if os.path.isdir(os.path.join(d, cand)) and os.path.isdir(os.path.join(d, ref)):
                    entry.setdefault("bitwise", {})[f"{cand}|{ref}"] = bitwise_identical(
                        os.path.join(d, cand), os.path.join(d, ref), c["model"])[0]
            for gdir in sorted(glob.glob(os.path.join(d, "gpu_b*_g*"))):
                m = re.search(r"gpu_b(\d+)_g(\d+)$", gdir)
                info, bw = read_json(os.path.join(gdir, "run_info.json")), read_json(os.path.join(gdir, "bitwise.json"))
                entry.setdefault("gpu_settings", {})[f"{m.group(1)}/{m.group(2)}"] = dict(
                    block_size=int(m.group(1)), graph_steps=int(m.group(2)),
                    ms_per_step=info.get("time_loop", {}).get("ms_per_step"),
                    kernel_ms_per_step=info.get("gpu", {}).get("kernel_ms_per_step"),
                    bit_identical=bw.get("bit_identical_to_reference"), snapshots=bw.get("snapshots"))
            for prefix in ("threads", "msvc_threads"):
                for tdir in sorted(glob.glob(os.path.join(d, f"{prefix}_*"))):
                    k = int(tdir.rsplit("_", 1)[1])
                    info, bw = read_json(os.path.join(tdir, "run_info.json")), read_json(os.path.join(tdir, "bitwise.json"))
                    entry.setdefault(prefix, {})[str(k)] = dict(
                        ms_per_step=info.get("time_loop", {}).get("ms_per_step"), reference=bw.get("reference", "cpp"),
                        bit_identical=bw.get("bit_identical_to_reference", bw.get("bit_identical_to_cpp")),
                        snapshots=bw.get("snapshots"))
            if c["model"] != "conformal":
                entry["observables"] = {v: observables(os.path.join(d, v), fit_from)
                                        for v in ("py", "cpp", "cpp_ulp", "cpp_msvc", "cpp_bounce", "cuda",
                                                  "cpp_msvc_recip")
                                        if os.path.isdir(os.path.join(d, v))}
            entry["bounce"] = bounce_comparison(c, d)
            entry["initial_plasma"] = initial_plasma_comparison(c, d)
            summary["cases"][c["name"]] = entry
        with open(summary_path, "w", encoding="utf-8") as fh:
            json.dump(summary, fh, indent=1, default=float)

        print(f"\nmax over snapshots of max|C++ - run.py| / max|run.py| (nodes 0..N-1); summary in {summary_path}")
        print(f"  {'benchmark':18s} {'comparison':22s}" + "".join(f"{k:>9s}" for k in KEYS) + "  bit-ident.")
        for name, e in summary["cases"].items():
            for pair, comp in e["comparisons"].items():
                if "max_rel" not in comp:
                    continue
                print(f"  {name:18s} {pair:22s}" + "".join(f"{comp['max_rel'][k]:9.1e}" for k in KEYS)
                      + f"  {100 * comp['bit_identical_final']:6.1f}%")
        print(f"\n  {'benchmark':18s} {'xi_w run.py':>12s} {'C++ same':>12s} {'C++ bounce':>12s} {'CUDA':>12s}  types")
        for name, e in summary["cases"].items():
            ob = e.get("observables")
            if not ob:
                continue
            xs = [ob.get(v, {}).get("xi_w", float("nan")) for v in ("py", "cpp", "cpp_bounce", "cuda")]
            types = "/".join(ob.get(v, {}).get("type_by_xi", "-") for v in ("py", "cpp", "cpp_bounce", "cuda"))
            print(f"  {name:18s} {xs[0]:12.8f} {xs[1]:12.8f} {xs[2]:12.8f} {xs[3]:12.8f}  {types}")
        for name, e in summary["cases"].items():
            if e.get("bitwise"):
                print(f"  {name:18s} bit for bit: " + ", ".join(f"{k} {v}" for k, v in e["bitwise"].items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
