"""Cross-check of full production runs of different codes (CUDA, the C++ builds), snapshot by snapshot.

Reads several run folders of the same case (profiles_step_new<k>.npz, run_info.json, log.txt), each
given as NAME=DIR, and
  * for every pair of runs and every snapshot both have: the largest relative difference of each
    array (max |a - b| over the nodes 0..N-1 divided by max |b|, as cpp/validation/compare_runs.py;
    node N is never evolved), the fraction of bit-identical values and the difference of the wall
    positions R_w (outermost radius where phi falls through v_t/2); for the last snapshot also where
    the differences are: the largest relative difference over the arrays in each of 100 bins in r;
  * for every run: non-finite values, the wall at the end (R_w, xi_w = dR_w/dt, gamma_w, width
    from 3/4 to 1/4 of v_t), the largest |v|, the range of T/T_n, and the time per 10 000 steps
    from the progress lines of log.txt;
  * writes everything to one JSON file (docs/make_cpp_comparison.py turns it into the figure and
    table of the report) and prints a summary.
Pairs are written as "a|b" (a against b, relative to max |b|).

Usage (from the project folder):
  python cuda/validation/compare_production_runs.py --out cuda/runs/production_100k_crosscheck/cross_check.json
      --run cuda=cuda/runs/production_100k --run gxx=DIR --run msvc=DIR [--run cuda_ulp=DIR]
"""
import argparse
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_production import VT_PRODUCTION, crossing, load, log_timing, snapshot_steps  # noqa: E402

KEYS = ["phi", "phidot", "psi", "v", "T", "P", "tau", "Z"]
NBINS = 100     # bins in r for the profile of the differences at the last snapshot


def wall(d, vt, dr):
    r, phi = d["r"], d["phi"]
    return crossing(r, phi, 0.5 * vt), (crossing(r, phi, 0.25 * vt) - crossing(r, phi, 0.75 * vt)) / dr


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--run", action="append", required=True, metavar="NAME=DIR", help="a run folder (repeat)")
    ap.add_argument("--out", required=True, help="JSON file to write")
    ap.add_argument("--vt", type=float, default=VT_PRODUCTION, help="broken minimum at T_n (GeV)")
    args = ap.parse_args()

    runs = {}
    for item in args.run:
        name, _, path = item.partition("=")
        if not path:
            raise SystemExit(f"--run expects NAME=DIR, got {item!r}")
        runs[name] = os.path.abspath(path)
    info = {k: json.load(open(os.path.join(d, "run_info.json"), encoding="utf-8")) for k, d in runs.items()}
    first = next(iter(info.values()))["config"]
    dt, dr, Tn, R = float(first["dt"]), float(first["dr"]), float(first["Tn"]), float(first["R"])
    vt = args.vt
    steps = sorted(set.intersection(*(set(snapshot_steps(d)) for d in runs.values())))
    if not steps:
        raise SystemExit("the runs have no snapshot in common")
    pairs = list(itertools.combinations(runs, 2))

    per_run = {k: [] for k in runs}
    nonfinite = {k: 0 for k in runs}
    per_pair = {f"{a}|{b}": [] for a, b in pairs}
    profile = {}
    for s in steps:
        snaps = {k: load(d, s) for k, d in runs.items()}
        walls = {}
        for k, d in snaps.items():
            nonfinite[k] += sum(int((~np.isfinite(d[x])).sum()) for x in d)
            rw, width = wall(d, vt, dr)
            walls[k] = rw
            per_run[k].append({"step": s, "R_w": rw, "width_dr": width, "v_max": float(np.abs(d["v"]).max()),
                               "T_max_over_Tn": float(d["T"].max() / Tn), "T_min_over_Tn": float(d["T"].min() / Tn)})
        for a, b in pairs:
            A, B = snaps[a], snaps[b]
            n = A["r"].size - 1
            last = s == steps[-1]
            if last:
                edges = np.linspace(A["r"][0], A["r"][n], NBINS + 1)
                which = np.clip(np.searchsorted(edges, A["r"][:n], side="right") - 1, 0, NBINS - 1)
                env = np.zeros(NBINS)
            rel, same, total = {}, 0, 0
            for x in KEYS:
                da, db = A[x][:n], B[x][:n]
                scale = float(np.abs(db).max())
                diff = float(np.abs(da - db).max())
                rel[x] = diff / scale if scale > 0 else diff
                same += int(np.count_nonzero(da == db))
                total += n
                if last:
                    np.maximum.at(env, which, np.abs(da - db) / (scale if scale > 0 else 1.0))
            if last:
                profile[f"{a}|{b}"] = {"step": s, "r_edges": edges.tolist(), "max_rel": env.tolist()}
            per_pair[f"{a}|{b}"].append({"step": s, "rel": rel, "max_rel": max(rel.values()),
                                         "bit_identical": same / total, "dR_w": walls[a] - walls[b]})

    out = {"runs": {}, "pairs": {}, "steps": [steps[0], steps[-1]], "snapshots": len(steps),
           "vt": vt, "dt": dt, "dr": dr, "Tn": Tn, "R": R}
    for k, d in runs.items():
        rows = per_run[k]
        t = np.array([x["step"] for x in rows]) * dt
        xi = np.gradient(np.array([x["R_w"] for x in rows]), t)
        for x, a in zip(rows, xi):
            x["xi_w"] = float(a)
            x["gamma_w"] = float(1 / np.sqrt(1 - a * a)) if abs(a) < 1 else float("nan")
        ri = info[k]
        loop = ri.get("time_loop", {})
        out["runs"][k] = {"dir": d, "program": ri.get("program"), "status": ri.get("status"),
                          "nsteps": ri.get("nsteps"), "threads": ri.get("threads"), "gpu": ri.get("gpu"),
                          "time_loop": loop, "elapsed_s": ri.get("elapsed_s"),
                          "timing_blocks": log_timing(d, ri.get("nsteps"), loop.get("seconds")),
                          "nonfinite_values": nonfinite[k], "final": rows[-1], "wall": rows}
    for p, rows in per_pair.items():
        worst = max(rows, key=lambda r: r["max_rel"])
        out["pairs"][p] = {"final": rows[-1], "max_rel_all": worst["max_rel"], "max_rel_step": worst["step"],
                           "max_abs_dR_w": max(abs(r["dR_w"]) for r in rows), "final_profile": profile[p],
                           "rows": rows}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print(f"wrote {args.out}: {len(steps)} shared snapshots, steps {steps[0]}..{steps[-1]}")

    for k, r in out["runs"].items():
        f, tl = r["final"], r["time_loop"]
        print(f"{k:9s} {r['program']}, threads {r['threads']}: {tl.get('seconds', float('nan')):8.1f} s "
              f"({tl.get('ms_per_step', float('nan')):.4f} ms/step); non-finite {r['nonfinite_values']}; "
              f"end: R_w = {f['R_w']:.10f}, xi_w = {f['xi_w']:.8f}, gamma_w = {f['gamma_w']:.4f}, "
              f"width = {f['width_dr']:.3f} dr, |v|max = {f['v_max']:.6e}, T_max/Tn = {f['T_max_over_Tn']:.10f}")
        blocks = r["timing_blocks"]
        if blocks:
            print("          s per block:", " ".join(f"{b['seconds']:.1f}" for b in blocks))
    for p, c in out["pairs"].items():
        f = c["final"]
        print(f"{p:15s} end: max rel {f['max_rel']:.2e} ({max(f['rel'], key=f['rel'].get)}), "
              f"bit-identical {100 * f['bit_identical']:.2f}%, dR_w = {f['dR_w']:.2e} = {f['dR_w'] / dr:.2e} dr; "
              f"largest over the run {c['max_rel_all']:.2e} (step {c['max_rel_step']})")


if __name__ == "__main__":
    main()
