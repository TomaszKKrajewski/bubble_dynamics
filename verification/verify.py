"""Verification check: run the verification set and compare it with the expected results.

The set (expected.json) holds one deflagration, one hybrid and one detonation of benchmark M2 and a
deflagration/detonation pair of M1 from arXiv:2303.18216, all with the fast lattice settings
(about 5 minutes per case; the cases run in parallel).

A case passes when its run finishes, its solution type (from xi_w against c_s and c_J) matches, and
its stationary wall velocity xi_w is within the tolerance of the expected value. The paper's value
(Fig. 5) is printed alongside for reference. Exit code 0 when every case passes.

Usage: python verify.py [--jobs N] [--force] [--tolerance 0.01] [--runs-dir DIR] [--set KEY=VALUE ...]
       --force reruns cases that already have results (do this after changing the code).
       --set adds a key to every case, e.g. --set centred_fluxes=true (the centred-flux fluid step).
"""
import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from analyze import analyse_case, load_reference, paper_value, plot_fig5, plot_fig6  # noqa: E402
from run_suite import run_one  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--force", action="store_true", help="rerun cases even if results exist")
    ap.add_argument("--tolerance", type=float, default=None, help="allowed |xi_w - expected| (default: expected.json)")
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs", "verify"))
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="extra case key for every case (JSON value, e.g. centred_fluxes=true; repeat)")
    args = ap.parse_args()
    args.runs_dir = os.path.abspath(args.runs_dir)   # each case runs with its own folder as working directory

    extra = {}
    for item in args.set:
        key, _, value = item.partition("=")
        try:
            extra[key] = json.loads(value)
        except json.JSONDecodeError:
            extra[key] = value
    with open(os.path.join(HERE, "expected.json"), encoding="utf-8") as fh:
        expected = json.load(fh)
    tol = args.tolerance if args.tolerance is not None else expected["tolerance_xi_w"]
    settings = expected["settings"]
    cases = [dict(settings, name=name, model=c["model"], eta_over_Tc=c["eta_over_Tc"], **extra)
             for name, c in expected["cases"].items()]

    print(f"verification set: {len(cases)} cases, {args.jobs} parallel job(s), results in {args.runs_dir}")
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, c, os.path.join(args.runs_dir, c["name"]), args.force) for c in cases]
        for f in futures:
            name, status, el = f.result()
            print(f"  ran {name:22s} {status:30s} {el:6.0f} s")
    print(f"runs finished after {time.time() - t0:.0f} s\n")

    reference = load_reference()
    results, traces, failures = [], {}, 0
    print(f"{'case':22s} {'type':>13s} {'expected':>13s} {'xi_w':>7s} {'expected':>9s} {'diff':>7s} "
          f"{'paper':>7s} {'noise':>7s}  result")
    for c in cases:
        res, tr = analyse_case(os.path.join(args.runs_dir, c["name"]), fit_from=expected["fit_from"])
        exp = expected["cases"][c["name"]]
        xi = res.get("xi_w", float("nan"))
        diff = xi - exp["xi_w"]
        ok = (res["status"] == "ok" and res.get("type_by_xi") == exp["type"] and abs(diff) <= tol)
        failures += not ok
        paper = paper_value(reference[c["model"]], c["eta_over_Tc"])[0] if c["model"] in reference else float("nan")
        print(f"{c['name']:22s} {res.get('type_by_xi', '-'):>13s} {exp['type']:>13s} {xi:7.3f} {exp['xi_w']:9.3f} "
              f"{diff:7.3f} {paper:7.3f} {res.get('noise_rms', float('nan')):7.4f}  "
              f"{'PASS' if ok else 'FAIL'}{'' if res['status'] == 'ok' else ' (run ' + res['status'] + ')'}")
        results.append(res)
        if tr is not None:
            traces[res["name"]] = tr
    plot_fig5(results, traces, os.path.join(args.runs_dir, "verification_set.png"),
              title="verification set", reference=reference)
    plot_fig6([os.path.join(args.runs_dir, c["name"]) for c in cases],
              os.path.join(args.runs_dir, "verification_profiles.png"), results)
    print(f"\n{len(cases) - failures}/{len(cases)} passed (tolerance on xi_w: {tol}); plots: "
          f"verification_set.png (xi_w vs eta), verification_profiles.png (v, w over time) in {args.runs_dir}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
