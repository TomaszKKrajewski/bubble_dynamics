"""Collect the FCT test on the conformal benchmark (bench_run.py, bench_metrics.py) into
verification/experiments/fct_results/benchmark_g04_nZp80/:
  summary.csv         one row per run: case, lattice, scheme, the result.json of bench.py and the metrics of
                      bench_metrics.py (final profile; centre over the snapshots from t_end/4)
  histories.csv       every snapshot of every run: R_w, v_w (bench.py's track.json) and the metrics of the profile
  final_profiles.npz  r, v, T/Tn and phi/v_t of the last snapshot (float32, r up to 1.1 times the outermost
                      |v| > 1e-3), keys <case>__<lattice>__<scheme>__<field>, plus t and R_w
  python verification/experiments/fct_port/collect_benchmark.py      (runs in FF_FCT_WORK, as bench_run.py)
"""
import csv
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench_metrics as bm  # noqa: E402

OUT = os.path.join(HERE, "..", "fct_results", "benchmark_g04_nZp80")
CASES = {"eta2000": "eta = 2000 GeV from the critical bubble, R = t_end = 0.15",
         "eta7000": "eta = 7000 GeV from the critical bubble (the slowest hybrid of the scan), R = t_end = 0.15",
         "eta1200to0": "eta = 1200 GeV from the critical bubble, 0 from t = 0.05 (the eta = 0 hybrid), R = t_end = 0.2"}
SCHEMES = {"lo": "low order (centred fluxes)", "fct": "FCT (fct = 1)", "fct2": "redesigned FCT (fct = 1, fct_acoustic = 1, "
           "fct_exp_pre = 0.02)", "fctac": "redesign without the expansion cap (fct = 1, fct_acoustic = 1)"}
DR = {"xe": 8e-5, "xq": 4e-5, "xh": 2e-5, "x1": 1e-5, "x2": 5e-6, "x4": 2.5e-6}
FINAL = ["type", "xi_w", "v_w_end", "drift", "xi_edge", "v_min_behind", "v_min_behind_hist", "rare_extrema", "rare_ring_rms", "rare_ring_max", "v_back",
         "T_back", "cs_back", "v_rms_interior", "v_rms_interior_vol", "centre_max", "centre_median", "ring_rms",
         "ring_max", "shell_extrema", "terrace", "slope_min", "slope_max", "slope_mean", "shock_overshoot", "shock_cells", "T_ahead", "v_ahead",
         "xi_front", "xi_shock", "width_dr", "ms_per_step"]
HIST = ["R_w", "v_absmax_centre", "v_rms_interior", "v_min_behind", "r_edge", "rare_extrema", "ring_max",
        "shell_extrema", "terrace", "r_shock"]


def runs():
    """(case, lattice, scheme, program, run) of every finished run in FF_FCT_WORK/results."""
    out = []
    for p in sorted(glob.glob(os.path.join(bm.RES, "*", "*", "result.json"))):
        lat, name = p.split(os.sep)[-3:-1]
        m = re.fullmatch(r"(cuda_)?(lo|fct|fct2|fctac)_(eta2000|eta7000|eta1200to0)", name)
        if m and lat in DR:
            out.append((m.group(3), lat, m.group(2), "CUDA" if m.group(1) else "C++", f"{lat}/{name}"))
    return out


def fmt(x):
    if isinstance(x, float):
        return f"{x:.7g}"
    return "" if x is None else x


def main():
    os.makedirs(OUT, exist_ok=True)
    rows, hist, prof = [], [], {}
    for case, lat, scheme, prog, run in runs():
        if prog != "CUDA":   # the C++ runs (xh, eta = 2000) were the cross-check; summary.csv lists the GPU runs
            continue
        o, h = bm.run_metrics(run)
        track = json.load(open(os.path.join(bm.RES, run, "track.json"), encoding="utf-8"))["snapshots"]
        vw = {round(s["t"], 9): s.get("v_w") for s in track}
        rows.append(dict(case=case, lattice=lat, dr=DR[lat], scheme=scheme, program=prog,
                         **{k: o.get(k) for k in FINAL}))
        for x in h:
            hist.append(dict(case=case, lattice=lat, scheme=scheme, t=x["t"], v_w=vw.get(round(x["t"], 9)),
                             **{k: x.get(k) for k in HIST}))
        z = np.load(bm.snapshots(run)[-1])
        r, v = z["r"][:-1], z["v"][:-1]
        rf = r[np.nonzero(np.abs(v) > 1e-3)[0][-1]]
        keep = r <= 1.1 * rf
        key = f"{case}__{lat}__{scheme}__"
        prof[key + "r"] = r[keep].astype(np.float32)
        prof[key + "v"] = v[keep].astype(np.float32)
        prof[key + "T"] = (z["T"][:-1][keep] / bm.bench.TN).astype(np.float32)
        prof[key + "phi"] = (z["phi"][:-1][keep] / bm.bench.VT).astype(np.float32)
        prof[key + "t"] = np.array(h[-1]["t"])
        prof[key + "R_w"] = np.array(o["R_w"])
        print(f"{case:10s} {lat} {scheme:4s} xi_w {o['xi_w']:.5f}  centre {o['centre_max']:.1e}  terrace {o.get('terrace', np.nan):.3f}")
    order = {"eta2000": 0, "eta7000": 1, "eta1200to0": 2}
    rows.sort(key=lambda r: (order[r["case"]], -r["dr"], list(SCHEMES).index(r["scheme"])))
    with open(os.path.join(OUT, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: fmt(v) for k, v in r.items()})
    with open(os.path.join(OUT, "histories.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(hist[0]))
        w.writeheader()
        for r in hist:
            w.writerow({k: fmt(v) for k, v in r.items()})
    np.savez_compressed(os.path.join(OUT, "final_profiles.npz"), **prof)
    print("wrote", os.path.abspath(OUT))


if __name__ == "__main__":
    main()
