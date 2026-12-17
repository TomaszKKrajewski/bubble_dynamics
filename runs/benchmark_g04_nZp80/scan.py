"""eta scan of the second benchmark (bench.py): field_fluid_cuda runs, analysis, summary.

  python cuda/runs/benchmark_g04_nZp80/scan.py --tag x1_t015 --etas 10 30 100 --tmax 0.15 --R 0.15 \\
      [--dr 1e-5] [--dt 1e-6] [--work C:/scratch/bench2] [--force] [--scheme fct_redesign|upwind_centred]
Results: <scheme folder>/<tag>/eta_<eta>/ (result.json, track.json, final.npz, profiles.npz, run_info.json,
log.txt) and <tag>/summary.json. The scheme folder is fct_redesign/ for the redesigned flux-corrected
transport (the default) and this folder for the upwind step with centred fluxes of the runs before
12 Dec 2026 (bench.SCHEMES). Snapshots (every 2.5e-3 GeV^-1) go to --work and are deleted after the
analysis. Runs whose result.json exists are skipped unless --force.
"""
import argparse
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402


def name_of(eta):
    return f"eta_{eta:07.0f}" if eta == int(eta) else f"eta_{eta:011.3f}"


def summary(scheme_dir, tag):
    rows = []
    root = os.path.join(scheme_dir, tag)
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "result.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                rows.append(json.load(fh))
    rows.sort(key=lambda r: r["eta"])
    with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--etas", type=float, nargs="+", required=True)
    ap.add_argument("--tmax", type=float, required=True)
    ap.add_argument("--R", type=float, required=True)
    ap.add_argument("--dr", type=float, default=1e-5)
    ap.add_argument("--dt", type=float, default=1e-6)
    ap.add_argument("--work", default=os.path.join(HERE, "_work"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scheme", choices=sorted(bench.SCHEMES), default=bench.DEFAULT_SCHEME,
                    help=f"fluid step (default {bench.DEFAULT_SCHEME})")
    a = ap.parse_args()
    root = bench.results_dir(a.scheme)
    psteps = int(round(2.5e-3 / a.dt))
    over = [f"R={a.R:g}", f"dr={a.dr:g}", f"dt={a.dt:g}", f"t_max={a.tmax:g}", f"psteps={psteps}"]
    for eta in a.etas:
        out = os.path.join(root, a.tag, name_of(eta))
        if os.path.exists(os.path.join(out, "result.json")) and not a.force:
            continue
        work = os.path.join(a.work, a.scheme, a.tag, name_of(eta))
        rc, wall = bench.run(eta, work, os.path.join(out, "run_info.json"), over, a.scheme)
        res = bench.analyse(work, out, eta) or {"eta": eta, "type": "failed (no snapshot)"}
        res["wall_s"] = wall
        res["scheme"] = a.scheme
        with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        print(f"{a.scheme} {a.tag} eta={eta:9g}: {res.get('type', '?'):12s} xi_w={res.get('xi_w', float('nan')):.4f} "
              f"v_w(end)={res.get('v_w_end', float('nan')):.4f} drift={res.get('drift_last20', float('nan')):+.1e} "
              f"T_ahead={res.get('T_ahead') or float('nan'):.3f} [{wall:.0f} s]", flush=True)
    summary(root, a.tag)


if __name__ == "__main__":
    main()
