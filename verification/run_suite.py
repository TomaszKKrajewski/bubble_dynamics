"""Run a suite of verification cases in parallel, one process per case.

A suite file (suites/<name>.json) lists cases; "defaults" fill in missing keys:
    {"defaults": {"dr": 0.02, "dt": 0.004, "R": 45.0, "t_max": 40.0},
     "cases": [{"name": "M2_deflagration", "model": "M2", "eta_over_Tc": 0.5}, ...]}
A "scan" entry expands to one case per (model, eta/Tc) pair:
    "scan": {"models": ["M1", "M2"], "eta_over_Tc": [0.01, 0.02, ...]}

Each case runs run_case.py in runs/<suite>/<case>/ with its output in log.txt. Cases whose
run_info.json says "ok" are skipped unless --force is given.

Usage: python run_suite.py suites/<name>.json [--jobs N] [--force] [--only NAME ...]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))


def expand(suite):
    defaults = suite.get("defaults", {})
    cases = [dict(defaults, **c) for c in suite.get("cases", [])]
    scan = suite.get("scan")
    if scan:
        for model in scan["models"]:
            for eta in scan["eta_over_Tc"]:
                cases.append(dict(defaults, model=model, eta_over_Tc=eta, name=f"{model}_eta{eta:.4f}"))
    names = [c["name"] for c in cases]
    if len(names) != len(set(names)):
        raise SystemExit("case names in the suite are not unique")
    return cases


def run_one(case, case_dir, force):
    info_path = os.path.join(case_dir, "run_info.json")
    if not force and os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as fh:
            if json.load(fh).get("status") == "ok":
                return case["name"], "skipped (done)", 0.0
    os.makedirs(case_dir, exist_ok=True)
    with open(os.path.join(case_dir, "case.json"), "w", encoding="utf-8") as fh:
        json.dump({k: v for k, v in case.items()}, fh, indent=1)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    t0 = time.time()
    with open(os.path.join(case_dir, "log.txt"), "w", encoding="utf-8") as log:
        rc = subprocess.call([sys.executable, "-u", os.path.join(HERE, "run_case.py"), case_dir],
                             stdout=log, stderr=subprocess.STDOUT, env=env, cwd=case_dir)
    return case["name"], "ok" if rc == 0 else f"FAILED (exit {rc}, see log.txt)", time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("suite")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs"))
    args = ap.parse_args()

    with open(args.suite, encoding="utf-8") as fh:
        suite = json.load(fh)
    name = os.path.splitext(os.path.basename(args.suite))[0]
    cases = expand(suite)
    if args.only:
        cases = [c for c in cases if c["name"] in args.only]
    root = os.path.join(args.runs_dir, name)
    print(f"suite {name}: {len(cases)} case(s), {args.jobs} parallel job(s), output in {root}", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        futures = [pool.submit(run_one, c, os.path.join(root, c["name"]), args.force) for c in cases]
        failed = 0
        for f in futures:
            cname, status, el = f.result()
            failed += status.startswith("FAILED")
            print(f"  {cname:28s} {status:32s} {el:7.0f} s   (total {time.time() - t0:.0f} s)", flush=True)
    print(f"done in {time.time() - t0:.0f} s, {failed} failed", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
