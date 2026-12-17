"""Bit-for-bit check of the lean version (human_redable/) against the code it replaces (cpp/, cuda/).

With --current, two builds of the lean version are checked against each other instead.

Runs both programs on the same cases and compares, byte for byte, every array both write
(critical_bubble.npz, critical_plasma.npz and each snapshot profiles_step_new<k>.npz), plus the
bounce numbers, step count and status in run_info.json. Built with the same compiler and flags, the
two do the same floating-point operations in the same order, so the results must be identical.

    python human_redable/validate.py [--ref EXE] [--lean EXE] [--current [--long]] [--lean-args KEY=VALUE ...]
                                     [--args KEY=VALUE ...] [--work DIR] [--only NAME ...]

--ref and --lean default to cpp/bin/field_fluid.exe and human_redable/bin/field_fluid.exe. For the CUDA
programs give cuda/bin/field_fluid_cuda.exe and human_redable/bin/field_fluid_cuda.exe, with backend=cpu
in --args for their CPU time loop; --args are added to the arguments of both programs in every case,
after --lean-args, which only the lean program gets (default fct=0: cpp/ and cuda/ have no flux-corrected
transport, so what is compared is the upwind step). For the flux-corrected transport compare with the test
port that verification/experiments/fct_port/build_fct.ps1 builds, with its keys for both programs and, in
the lean one, the admissibility limiter and the L-stable source step off (the port has neither):
    --ref %TEMP%/ff_fct_build/cpp/bin/field_fluid.exe --lean-args fct_admissible=0 implicit_source=0
    --args centred_fluxes=1 fct=1 fct_acoustic=1 fct_exp_pre=0.02
--current compares two builds of the lean version, --ref being the other one (e.g. a copy of bin/ before a
change): both programs get the arguments of the lean one (the benchmarks M1 and M2 from configs/, no fct=0),
and run_info.json is compared whole but for the times, the output folder and the threads of conformal_1thread.
--long (with --current) adds two cases on the conformal lattice (12 000 and 10 000 steps), where the stiff branch
of the L-stable source step and the admissibility limiter act.
The runs go to DIR (default: <system temp folder>/field_fluid_validate), outside the project folder;
each case starts from an empty folder.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
M1, M2, CONFORMAL = (os.path.join(HERE, "configs", name)
                     for name in ("polynomial_M1.cfg", "polynomial_M2.cfg", "conformal_BL.cfg"))
PRESET_M2 = os.path.join(ROOT, "cpp", "configs", "polynomial_M2.cfg")  # cpp/'s config, with model_preset = M2
BENCHMARK = os.path.join(ROOT, "cuda", "runs", "benchmark_g04_nZp80", "conformal_BL_g04_nZp80.cfg")
PROFILE = "<profile>"  # stands for a .npy file with the critical bubble of configs/polynomial_M2.cfg


def both(*args):
    return list(args), list(args)


# name: (arguments of the reference program, arguments of the lean one)
CASES = {
    "M2_deflagration": both(M2),
    "M1_eta0.1": both(M1),
    "M2_eta0.18": both(M2, "eta_over_Tc=0.18"),
    "M2_centred_schedule": both(M2, "centred_fluxes=1", "eta_schedule=0:40, 5:20 10:30", "last_snapshots=3",
                                "psteps=1000"),
    "M2_unstable": both(M2, "dt=0.05", "t_max=", "nsteps=3000", "psteps=1"),  # both must stop at the same step
    "M2_initial_profile": both(M2, f"initial_profile={PROFILE}", "t_max=4"),
    "conformal": both(CONFORMAL, "nsteps=2000", "psteps=500"),
    # the lean program on one thread: the result must not depend on the threads
    "conformal_1thread": ([CONFORMAL, "nsteps=1000", "psteps=500"],
                          [CONFORMAL, "nsteps=1000", "psteps=500", "threads=1"]),
    "benchmark_g04_nZp80": both(BENCHMARK, "t_max=", "nsteps=600", "psteps=200", "eta=1000"),
}
# cpp/ and cuda/ take the benchmarks M1 and M2 by name (cpp/'s model_preset, which the lean version left out for
# the coefficients written out in configs/polynomial_M*.cfg): their arguments in these two cases, but with --current
FROZEN_REF = {"M2_deflagration": [PRESET_M2], "M1_eta0.1": [PRESET_M2, "model_preset=M1", "eta_over_Tc=0.1"]}
# --long: the point g_BL = 0.3 with the consistent EoS, where the stiff branch of the L-stable source step (z < -1)
# acts (eta = 3e4 GeV) and the admissibility limiter cuts (eta = 1e4 GeV); cpp/ and cuda/ have neither
LONG_CASES = {
    "conformal_stiff": both(CONFORMAL, "consistent_eos=1", "eta_over_Tc=", "eta=30000", "nsteps=12000", "psteps=2000"),
    "conformal_limiter": both(CONFORMAL, "consistent_eos=1", "eta_over_Tc=", "eta=10000", "nsteps=10000",
                              "psteps=2500"),
}
LIMITER_KEYS = {"limiter1_m", "limiter1_0", "limiter1_p", "limiter2_m", "limiter2_0", "limiter2_p"}  # not kept
BOUNCE_KEYS = ["vt", "vt_grid", "phi_top", "phi_bar", "rscale", "phi0", "S3", "virial", "r_match", "m_false",
               "bisections"]
# --current: the keys of run_info.json (flattened: "time_loop.steps") left out of the comparison, the times and the
# output folder, and in conformal_1thread the threads
CURRENT_IGNORED = {"elapsed_s", "time_loop.seconds", "time_loop.ms_per_step", "gpu.kernel_seconds",
                   "gpu.kernel_ms_per_step", "config.output_dir"}
CASE_IGNORED = {"conformal_1thread": {"threads", "config.threads"}}


def run(exe, args, out_dir):
    """Exit code and run_info.json (None if there is none) of one run in an empty out_dir."""
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir)
    with open(os.path.join(out_dir, "log.txt"), "w", encoding="utf-8") as log:
        rc = subprocess.run([exe, *args, f"output_dir={out_dir}"], stdout=log, stderr=subprocess.STDOUT).returncode
    info = os.path.join(out_dir, "run_info.json")
    if not os.path.exists(info):
        return rc, None
    with open(info, encoding="utf-8") as fh:
        return rc, json.load(fh)


def profile(ref, work):
    """The critical bubble of configs/polynomial_M2.cfg, from the original program, as a .npy file."""
    out = os.path.join(work, "profile")
    rc, _ = run(ref, [M2, "t_max=", "nsteps=0"], out)
    if rc != 0:
        raise RuntimeError(f"the original program failed to make the profile (exit code {rc}, see {out})")
    with np.load(os.path.join(out, "critical_bubble.npz")) as z:
        np.save(os.path.join(out, "phi.npy"), z["phi"])
    return os.path.join(out, "phi.npy")


def difference(a, b):
    if a.shape != b.shape:
        return f"shapes {a.shape} and {b.shape}"
    d = np.abs(a - b)
    bad = ~((a == b) | (np.isnan(a) & np.isnan(b)))
    return f"{int(bad.sum())} values, max |diff| {np.nanmax(d):.3g} at index {int(np.nanargmax(d))}"


def compare_arrays(ref_dir, lean_dir):
    """Number of arrays compared and a list of the differences."""
    npz = lambda d: {f for f in os.listdir(d) if f.endswith(".npz")}
    ref_files, lean_files = npz(ref_dir) - {"bounce_profile.npz"}, npz(lean_dir)
    problems = []
    if ref_files != lean_files:
        problems.append(f"files only in the original: {sorted(ref_files - lean_files)}, "
                        f"only in the lean version: {sorted(lean_files - ref_files)}")
    arrays = 0
    for name in sorted(ref_files & lean_files):
        with np.load(os.path.join(ref_dir, name)) as a, np.load(os.path.join(lean_dir, name)) as b:
            if set(a.files) - LIMITER_KEYS != set(b.files):
                problems.append(f"{name}: keys {sorted(a.files)} and {sorted(b.files)}")
            for key in sorted(set(a.files) & set(b.files)):
                arrays += 1
                if a[key].shape != b[key].shape or a[key].tobytes() != b[key].tobytes():
                    problems.append(f"{name}[{key}]: {difference(a[key], b[key])}")
    return arrays, problems


def compare_info(info_ref, info_lean):
    problems = []
    for key in ("status", "nsteps", "snapshots", "N"):
        if info_ref.get(key) != info_lean.get(key):
            problems.append(f"run_info {key}: {info_ref.get(key)} and {info_lean.get(key)}")
    if info_ref["time_loop"]["steps"] != info_lean["time_loop"]["steps"]:
        problems.append(f"steps {info_ref['time_loop']['steps']} and {info_lean['time_loop']['steps']}")
    s_ref, s_lean = info_ref["initial_state"], info_lean["initial_state"]
    for key in BOUNCE_KEYS:
        if key in s_ref and s_ref[key] != s_lean.get(key):
            problems.append(f"bounce {key}: {s_ref[key]!r} and {s_lean.get(key)!r}")
    return problems


def flatten(info, prefix=""):
    """run_info.json as {"status": "ok", ..., "time_loop.steps": 2000, ...}."""
    flat = {}
    for key, value in info.items():
        if isinstance(value, dict):
            flat.update(flatten(value, prefix + key + "."))
        else:
            flat[prefix + key] = value
    return flat


def compare_whole_info(info_ref, info_lean, ignored):
    """--current: every key of run_info.json but the ignored ones, in both files with the same value."""
    a, b = flatten(info_ref), flatten(info_lean)
    problems = []
    for key in sorted((set(a) | set(b)) - ignored):
        if key not in a or key not in b:
            problems.append(f"run_info {key}: only in the {'lean' if key in b else 'reference'} program's")
        elif a[key] != b[key]:
            problems.append(f"run_info {key}: {a[key]!r} and {b[key]!r}")
    return problems


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--ref", default=os.path.join(ROOT, "cpp", "bin", "field_fluid.exe"))
    p.add_argument("--lean", default=os.path.join(HERE, "bin", "field_fluid.exe"))
    p.add_argument("--current", action="store_true",
                   help="--ref is another build of the lean version: the same arguments to both, run_info.json whole")
    p.add_argument("--long", action="store_true", help="with --current: the two long cases too")
    p.add_argument("--lean-args", nargs="*", default=None,
                   help="key=value arguments for the lean program only, before --args (default: fct=0; "
                        "none with --current)")
    p.add_argument("--args", nargs="*", default=[], help="key=value arguments for both programs in every case")
    p.add_argument("--work", default=os.path.join(tempfile.gettempdir(), "field_fluid_validate"))
    p.add_argument("--only", nargs="*", help="case names (default: all)")
    args = p.parse_args()
    if args.long and not args.current:
        p.error("--long needs --current: cpp/ and cuda/ have neither the L-stable source step nor the limiter")
    if args.lean_args is None:
        args.lean_args = [] if args.current else ["fct=0"]
    cases = dict(CASES, **(LONG_CASES if args.long else {}))
    unknown = sorted(set(args.only or []) - set(cases))
    if unknown:
        p.error(f"unknown case(s) {unknown}" + (" (the long cases need --current --long)"
                                                 if set(unknown) & set(LONG_CASES) else ""))
    args.ref, args.lean = os.path.abspath(args.ref), os.path.abspath(args.lean)

    failures = 0
    for name, (ref_args, lean_args) in cases.items():
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        if not args.current:
            ref_args = FROZEN_REF.get(name, ref_args)
        ref_args, lean_args = ref_args + args.args, lean_args + args.lean_args + args.args
        if any(PROFILE in a for a in ref_args + lean_args):
            path = profile(args.ref, args.work)
            ref_args, lean_args = ([a.replace(PROFILE, path) for a in x] for x in (ref_args, lean_args))
        ref_dir, lean_dir = os.path.join(args.work, name, "ref"), os.path.join(args.work, name, "lean")
        rc_ref, info_ref = run(args.ref, ref_args, ref_dir)
        rc_lean, info_lean = run(args.lean, lean_args, lean_dir)

        arrays, problems = compare_arrays(ref_dir, lean_dir)
        if rc_ref != rc_lean:
            problems.append(f"exit codes {rc_ref} and {rc_lean}")
        cuts = ""
        if info_ref is None or info_lean is None:
            problems.append("no run_info.json from " + " and ".join(
                who for who, info in (("the original", info_ref), ("the lean version", info_lean)) if info is None))
            ms, steps, status = "", "?", "?"
        else:
            if args.current:
                problems += compare_whole_info(info_ref, info_lean, CURRENT_IGNORED | CASE_IGNORED.get(name, set()))
                cuts = f", {info_lean['time_loop'].get('fct_admissible_cuts', '?')} cuts"
            else:
                problems += compare_info(info_ref, info_lean)
            ms = "ms/step {:.3f} -> {:.3f}".format(*(i["time_loop"]["ms_per_step"] for i in (info_ref, info_lean)))
            steps, status = info_lean["time_loop"]["steps"], info_lean["status"]

        print(f"{name:20s} {'identical' if not problems else 'DIFFERENT':9s} {arrays:4d} arrays, {steps:>5} steps "
              f"({status}{cuts}), {ms}  [{time.time() - t0:.0f} s]")
        for line in problems[:12]:
            print("    " + line)
        failures += bool(problems)
    print("all identical" if not failures else f"{failures} case(s) differ")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
