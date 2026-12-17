"""Verification set (verification/expected.json) with the C++ code.

Same cases, settings, analysis and pass criteria as verification/verify.py: one deflagration, hybrid
and detonation of benchmark M2 and a deflagration/detonation pair of M1 (arXiv:2303.18216). Each case
runs the full C++ pipeline (bounce + evolution); verification/analyze.py extracts the stationary wall
velocity xi_w and the solution type. A case passes when it finishes, its type matches and
|xi_w - expected| <= tolerance (0.01).

Usage: python verify_cpp.py [--jobs N] [--threads T] [--force] [--tolerance 0.01] [--runs-dir DIR]
                            [--set KEY=VALUE ...]   (extra settings, e.g. --set centred_fluxes=1)
Results: <runs-dir>/<case>/ with case.json, run_info.json and benchmarks_data/point_0/*.npz
(default runs-dir: cpp/validation/runs/verify), plus verification_set.png and
verification_profiles.png.
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import HERE, VERIF, config_args, run_exe  # noqa: E402

sys.path.insert(0, VERIF)
from analyze import analyse_case, load_reference, paper_value, plot_fig5, plot_fig6  # noqa: E402


def run_case(case, case_dir, threads, force, extra=()):
    info_path = os.path.join(case_dir, "run_info.json")
    if not force and os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as fh:
            return case["name"], json.load(fh).get("status", "?") + " (existing)", 0.0
    os.makedirs(case_dir, exist_ok=True)
    with open(os.path.join(case_dir, "case.json"), "w", encoding="utf-8") as fh:
        json.dump(case, fh, indent=1)
    out_dir = os.path.join(case_dir, "benchmarks_data", "point_0")
    overrides = [f"eta_over_Tc={case['eta_over_Tc']}", f"dr={case['dr']}", f"dt={case['dt']}", f"R={case['R']}",
                 f"t_max={case['t_max']}", "psteps=500", f"output_dir={out_dir}", f"run_info={info_path}",
                 f"threads={threads}", *extra]
    t0 = time.time()
    with open(os.path.join(case_dir, "log.txt"), "w", encoding="utf-8") as log:
        try:
            run_exe(config_args(case["model"]) + overrides, stdout=log, stderr=log)
        except Exception as exc:  # noqa: BLE001  (status is in run_info.json; failure shows in the table)
            log.write(f"\n{exc!r}\n")
    status = "?"
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as fh:
            status = json.load(fh).get("status", "?")
    return case["name"], status, time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=5, help="cases run at the same time")
    ap.add_argument("--threads", type=int, default=0, help="OpenMP threads per case (default: cores / jobs)")
    ap.add_argument("--force", action="store_true", help="rerun cases that already have results")
    ap.add_argument("--tolerance", type=float, default=None)
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs", "verify"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="extra config setting for every case, e.g. centred_fluxes=1 (repeat)")
    args = ap.parse_args()

    with open(os.path.join(VERIF, "expected.json"), encoding="utf-8") as fh:
        expected = json.load(fh)
    tol = args.tolerance if args.tolerance is not None else expected["tolerance_xi_w"]
    threads = args.threads or max(1, (os.cpu_count() or 2) // args.jobs)
    cases = [dict(expected["settings"], name=name, model=c["model"], eta_over_Tc=c["eta_over_Tc"])
             for name, c in expected["cases"].items()]

    print(f"verification set (C++): {len(cases)} cases, {args.jobs} at a time, {threads} thread(s) each, "
          f"results in {args.runs_dir}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_case, c, os.path.join(args.runs_dir, c["name"]), threads, args.force, args.set)
                   for c in cases]
        for f in futures:
            name, status, el = f.result()
            print(f"  ran {name:22s} {status:20s} {el:6.1f} s")
    print(f"runs finished after {time.time() - t0:.0f} s\n")

    reference = load_reference()
    results, traces, failures = [], {}, 0
    print(f"{'case':22s} {'type':>13s} {'expected':>13s} {'xi_w':>7s} {'expected':>9s} {'diff':>7s} "
          f"{'paper':>7s} {'ms/step':>8s}  result")
    for c in cases:
        res, tr = analyse_case(os.path.join(args.runs_dir, c["name"]), fit_from=expected["fit_from"])
        exp = expected["cases"][c["name"]]
        xi = res.get("xi_w", float("nan"))
        diff = xi - exp["xi_w"]
        ok = res["status"] == "ok" and res.get("type_by_xi") == exp["type"] and abs(diff) <= tol
        failures += not ok
        paper = paper_value(reference[c["model"]], c["eta_over_Tc"])[0] if c["model"] in reference else float("nan")
        ms = res.get("ms_per_step") or float("nan")
        print(f"{c['name']:22s} {res.get('type_by_xi', '-'):>13s} {exp['type']:>13s} {xi:7.4f} {exp['xi_w']:9.4f} "
              f"{diff:7.4f} {paper:7.3f} {ms:8.3f}  {'PASS' if ok else 'FAIL'}"
              f"{'' if res['status'] == 'ok' else ' (run ' + res['status'] + ')'}")
        results.append(res)
        if tr is not None:
            traces[res["name"]] = tr
    plot_fig5(results, traces, os.path.join(args.runs_dir, "verification_set.png"),
              title="verification set (C++)", reference=reference)
    plot_fig6([os.path.join(args.runs_dir, c["name"]) for c in cases],
              os.path.join(args.runs_dir, "verification_profiles.png"), results)
    print(f"\n{len(cases) - failures}/{len(cases)} passed (tolerance on xi_w: {tol}); plots in {args.runs_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
