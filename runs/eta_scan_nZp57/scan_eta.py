"""eta scan of the conformal B-L point M_BL = 10 TeV, g_BL = 0.3, n_Z' = 57 with field_fluid_cuda.

For every friction eta (GeV) the GPU code runs the full time evolution from the critical bubble at
Tn = 1140 GeV (conformal_BL_nZp57.cfg). Snapshots go to a scratch folder; from them this script takes
the wall trajectory R_w(t) (phi = v_t/2), the wall width and the fluid extremes, keeps only the final
snapshot (final.npz) and deletes the rest. The solution type is read off the final fluid profile:
shock ahead of the wall and/or rarefaction behind it, as in verification/analyze.py; a wall whose
Lorentz factor still grows at the end is a runaway.

  python cuda/runs/eta_scan_nZp57/scan_eta.py --eos consistent --etas 100 300 1000 ... [--scheme upwind]
  python cuda/runs/eta_scan_nZp57/scan_eta.py --eos consistent --analyse-only     # summary again

--eos consistent: consistent_eos = 1 (T-derivatives of V_T as written; c_s^2 = 1/3 in the symmetric
                  phase, 0.330 in the broken phase at Tn: eos_reference.py);
--eos asis: Cpotential.pyx's equation of state (e = 52 p, c_s = 0.14). Results go to
<scheme folder>/<eos>/eta_<eta>/ (final.npz, track.json, run_info.json, log.txt) and
<scheme folder>/<eos>/summary.json / summary.csv. Runs whose final.npz exists are skipped.

Fluid step (--scheme, SCHEMES):
  fct_redesign  the default of field_fluid_cuda since 14 Dec 2026 (human_redable/README.md): the
                redesigned flux-corrected transport with the expansion cap and the admissibility limiter
                (since 13 Dec 2026), with the L-stable source step (implicit_source=1 sigma_vacuum=1,
                passed since 15 Dec 2026; the explicit source step before); scheme folder fct_redesign/
  upwind        the upwind step of run.py, with which every run before 12 Dec 2026 was made; scheme
                folder: this folder (consistent/, asis/)
The keys of each are passed explicitly, so a later change of the program's defaults does not change
what a results folder holds.
"""
import argparse
import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXE = os.path.join(PROJECT, "human_redable", "bin", "field_fluid_cuda.exe")
CFG = os.path.join(HERE, "conformal_BL_nZp57.cfg")
TN = 1140.0
DR = 1e-5
DT = 1e-6
CS = 1 / math.sqrt(3)
# fluid steps (docstring): keys of field_fluid_cuda, results folder ("" = this folder), label for figures
FCT_REDESIGN = ["fct=1", "centred_fluxes=1", "fct_acoustic=1", "fct_exp_pre=0.02",
                "fct_admissible=0.5", "implicit_source=1", "sigma_vacuum=1"]   # also used by run_growth.py
SCHEMES = {
    "fct_redesign": {"keys": FCT_REDESIGN, "dir": "fct_redesign", "label": "redesigned flux-corrected transport"},
    "upwind": {"keys": ["fct=0", "centred_fluxes=0"], "dir": "", "label": "upwind step of run.py"},
}
DEFAULT_SCHEME = "fct_redesign"


def results_dir(scheme):
    """Folder of the results of one fluid step: fct_redesign/ or this folder."""
    sub = SCHEMES[scheme]["dir"]
    return os.path.join(HERE, sub) if sub else HERE


def snapshot_files(d):
    files = glob.glob(os.path.join(d, "profiles_step_new*.npz"))
    return sorted(files, key=lambda f: int(re.search(r"new(\d+)\.npz$", f).group(1)))


def step_of(f):
    return int(re.search(r"new(\d+)\.npz$", f).group(1))


def crossing(r, phi, level):
    """Outermost radius where phi falls through level (linear interpolation); nan if it never does."""
    above = phi >= level
    idx = np.where(above[:-1] & ~above[1:])[0]
    if idx.size == 0:
        return float("nan")
    i = idx[-1]
    return float(r[i] + (phi[i] - level) / (phi[i] - phi[i + 1]) * (r[i + 1] - r[i]))


def smooth(v, width=6):
    """Box average over `width` cells: removes grid-scale (odd-even) noise, keeps shells and shocks."""
    kernel = np.ones(width) / width
    return np.convolve(np.pad(v, width, mode="edge"), kernel, mode="same")[width:-width]


def snapshot_metrics(z, vt):
    r, phi, v, T = z["r"], z["phi"], z["v"], z["T"]
    Rw = crossing(r, phi, 0.5 * vt)
    width = (crossing(r, phi, 0.25 * vt) - crossing(r, phi, 0.75 * vt)) / DR
    pert = np.nonzero((np.abs(v) > 1e-5) | (np.abs(T / TN - 1) > 1e-5))[0]
    return {"R_w": Rw, "width_dr": width, "v_max": float(np.max(v)), "v_min": float(np.min(v)),
            "T_min": float(np.min(T) / TN), "T_max": float(np.max(T) / TN),
            "r_front": float(r[pert[-1]]) if pert.size else float("nan"),
            "finite": bool(all(np.isfinite(z[k]).all() for k in ("phi", "v", "T", "tau", "Z")))}


def fit_slope(t, y):
    ok = np.isfinite(y)
    if ok.sum() < 3:
        return float("nan")
    return float(np.polyfit(t[ok], y[ok], 1)[0])


def classify_final(z, vt, R_w, width_dr, t):
    """Shock ahead / rarefaction behind the wall in the final (smoothed) fluid profile."""
    r, v, T = z["r"], smooth(z["v"]), smooth(z["T"])
    if not np.isfinite(R_w):
        return {"type_profile": "no wall"}
    half = max(3.0, width_dr if np.isfinite(width_dr) else 3.0) * DR * 3 + 10 * DR
    win = 0.02 * t
    outer = r > 0.5 * R_w
    vmax = float(np.max(v[outer])) if outer.any() else 0.0
    ahead = (r > R_w + half) & (r < R_w + half + win)
    behind = (r < R_w - half) & (r > R_w - half - win)
    # ahead: peak flow in the window (a hybrid's shock shell can be thinner than the window; in a
    # detonation the fluid ahead is untouched, |v| ~ 1e-9); behind: mean flow (rarefaction tail)
    v_ahead = float(np.max(v[ahead])) if ahead.any() else 0.0
    v_behind = float(np.mean(v[behind])) if behind.any() else 0.0
    T_ahead = float(np.max(T[ahead]) / TN) if ahead.any() else 1.0
    scale = max(vmax, 1e-12)
    shock = v_ahead > 1e-3
    rarefaction = v_behind > max(1e-3, 0.15 * scale)
    kind = {(True, False): "deflagration", (True, True): "hybrid", (False, True): "detonation",
            (False, False): "unclear"}[(shock, rarefaction)]
    # outermost perturbed point of the fluid (shock front for deflagrations and hybrids)
    pert = np.nonzero((np.abs(z["v"]) > 1e-5) | (np.abs(z["T"] / TN - 1) > 1e-5))[0]
    r_front = float(r[pert[-1]]) if pert.size else float("nan")
    return {"type_profile": kind, "v_ahead": v_ahead, "v_behind": v_behind, "v_max_shell": vmax,
            "T_ahead_max": T_ahead, "xi_front": r_front / t, "xi_wall_pos": R_w / t}


def gam(x):
    return 1 / math.sqrt(1 - x * x) if np.isfinite(x) and abs(x) < 1 else float("inf")


def nanmean(x):
    x = np.asarray(x, dtype=float)
    return float(np.mean(x[np.isfinite(x)])) if np.isfinite(x).any() else float("nan")


def log_slope(ya, yb, ta, tb):
    """d ln y / d ln t between two windows; nan if undefined."""
    try:
        return math.log(yb / ya) / math.log(tb / ta)
    except (ValueError, ZeroDivisionError, TypeError):
        return float("nan")


def summarise(rows, final, vt, eta, step_last):
    """Result of one run from the per-snapshot wall track (rows) and the final snapshot."""
    t = np.array([m["t"] for m in rows])
    Rw = np.array([m["R_w"] for m in rows])
    W = np.array([m["width_dr"] for m in rows], dtype=float)
    t_end = t[-1]
    late = t >= 0.7 * t_end
    xi_w = fit_slope(t[late], Rw[late])
    # last 10 % against the 10 % before: is the wall still accelerating?
    a = (t >= 0.8 * t_end) & (t < 0.9 * t_end)
    b = t >= 0.9 * t_end
    xi_a, xi_b = fit_slope(t[a], Rw[a]), fit_slope(t[b], Rw[b])
    g_a, g_b = gam(xi_a), gam(xi_b)
    ta, tb = (np.mean(t[a]) if a.any() else np.nan), (np.mean(t[b]) if b.any() else np.nan)
    # d ln(gamma v)/d ln t (0 for a stationary wall, ~1 for a runaway) and d ln(width)/d ln t
    # (0 stationary, ~-1 for a runaway: Lorentz contraction; works also where the R_w fit gives xi >= 1)
    growth = log_slope(g_a * xi_a, g_b * xi_b, ta, tb) if np.isfinite(g_a * g_b) else float("nan")
    width_growth = log_slope(nanmean(W[a]), nanmean(W[b]), ta, tb) if a.any() and b.any() else float("nan")
    cls = classify_final(final, vt, rows[-1]["R_w"], rows[-1]["width_dr"], t_end)
    edge = final["r"] > final["r"][-1] - 0.002
    boundary_hit = bool(np.max(np.abs(final["v"][edge])) > 1e-6 or np.max(np.abs(final["T"][edge] / TN - 1)) > 1e-6)
    kind = cls["type_profile"]
    runaway = ((np.isfinite(growth) and growth > 0.3) or (np.isfinite(width_growth) and width_growth < -0.3)
               or (np.isfinite(xi_w) and xi_w >= 0.999))
    kind_final = "runaway" if kind in ("detonation", "unclear") and runaway else kind
    return {"eta": eta, "t_end": t_end, "steps": step_last, "xi_w": xi_w, "gamma_w": gam(xi_w),
            "xi_w_last10": xi_b, "gamma_w_last10": g_b, "gamma_growth": growth, "width_growth": width_growth,
            "width_dr_final": rows[-1]["width_dr"], "R_w_final": rows[-1]["R_w"],
            # wall width (phi from 3/4 to 1/4 of v_t) of at least 8 lattice spacings at the end
            "wall_resolved": bool(np.isfinite(rows[-1]["width_dr"]) and rows[-1]["width_dr"] >= 8),
            "v_max": rows[-1]["v_max"], "T_min": rows[-1]["T_min"], "T_max": rows[-1]["T_max"],
            "finite": all(m["finite"] for m in rows), "boundary_hit": boundary_hit,
            "type": kind_final, **cls}


def mark_failed(res, status, error):
    """A run that stopped at a non-finite value has no final profile to classify."""
    res["status"] = status
    if status not in (None, "ok"):
        res["type"] = "failed"
        res["failure"] = error
    return res


def analyse(work_dir, out_dir, eta, vt, keep_final=True):
    files = snapshot_files(work_dir)
    if not files:
        return None
    rows = []
    for f in files:
        with np.load(f) as z:
            m = snapshot_metrics(z, vt)
        m["t"] = step_of(f) * DT
        rows.append(m)
    last = files[-1]
    with np.load(last) as z:
        final = {k: z[k] for k in z.files}
    res = summarise(rows, final, vt, eta, step_of(last))
    os.makedirs(out_dir, exist_ok=True)
    if keep_final:
        np.savez(os.path.join(out_dir, "final.npz"), **final)
    with open(os.path.join(out_dir, "track.json"), "w", encoding="utf-8") as fh:
        json.dump({"eta": eta, "vt": vt, "snapshots": rows}, fh, indent=0)
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    return res


def reanalyse(out_dir, write=True):
    """Recompute result.json of a finished run from its track.json and final.npz (no snapshots needed)."""
    with open(os.path.join(out_dir, "track.json"), encoding="utf-8") as fh:
        track = json.load(fh)
    with open(os.path.join(out_dir, "result.json"), encoding="utf-8") as fh:
        old = json.load(fh)
    with np.load(os.path.join(out_dir, "final.npz")) as z:
        final = {k: z[k] for k in z.files}
    res = summarise(track["snapshots"], final, track["vt"], track["eta"], old.get("steps"))
    for k in ("eos", "exit_code", "wall_s", "vt", "S3_over_T", "status", "ms_per_step"):
        if k in old:
            res[k] = old[k]
    error = None
    info_path = os.path.join(out_dir, "run_info.json")
    if os.path.exists(info_path):
        with open(info_path, encoding="utf-8") as fh:
            error = json.load(fh).get("error")
    mark_failed(res, res.get("status"), error)
    if write:
        with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
    return res


def bounce_vt(out_dir):
    """v_t and S3/Tn of the critical bubble, from the run's run_info.json (initial_state, 17 digits)."""
    with open(os.path.join(out_dir, "run_info.json"), encoding="utf-8") as fh:
        bounce = json.load(fh)["initial_state"]
    return float(bounce["vt"]), float(bounce["S3"]) / TN


def run_one(eta, eos, scheme, work_root, nsteps, psteps):
    name = f"eta_{int(round(eta)):05d}"
    out_dir = os.path.join(results_dir(scheme), eos, name)
    if os.path.exists(os.path.join(out_dir, "final.npz")) and os.path.exists(os.path.join(out_dir, "result.json")):
        with open(os.path.join(out_dir, "result.json"), encoding="utf-8") as fh:
            return json.load(fh), 0.0
    work = os.path.join(work_root, scheme, eos, name)
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    os.makedirs(out_dir, exist_ok=True)
    cmd = [EXE, CFG, f"eta={eta:g}", f"consistent_eos={1 if eos == 'consistent' else 0}", f"nsteps={nsteps}",
           f"psteps={psteps}", f"progress_every={max(1, nsteps // 10)}", f"output_dir={work}",
           f"run_info={os.path.join(out_dir, 'run_info.json')}", *SCHEMES[scheme]["keys"]]
    t0 = time.time()
    with open(os.path.join(out_dir, "log.txt"), "w", encoding="utf-8") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
    wall = time.time() - t0
    vt, s3t = bounce_vt(out_dir)
    res = analyse(work, out_dir, eta, vt)
    if res is None:
        res = {"eta": eta, "type": "failed (no snapshot)"}
    res.update(eos=eos, scheme=scheme, exit_code=proc.returncode, wall_s=wall, vt=vt, S3_over_T=s3t)
    with open(os.path.join(out_dir, "run_info.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    mark_failed(res, info.get("status"), info.get("error"))
    res["ms_per_step"] = info.get("time_loop", {}).get("ms_per_step")
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    shutil.rmtree(work)
    return res, wall


def write_summary(out_root, eos):
    results = []
    if not os.path.isdir(os.path.join(out_root, eos)):  # no run of this scheme and EoS yet
        return results
    for f in sorted(glob.glob(os.path.join(out_root, eos, "eta_*", "result.json"))):
        try:  # another driver may be writing it (parallel scans over disjoint eta lists)
            with open(f, encoding="utf-8") as fh:
                results.append(json.load(fh))
        except (OSError, json.JSONDecodeError):
            continue
    results.sort(key=lambda r: r["eta"])
    with open(os.path.join(out_root, eos, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(results, fh, indent=1)
    keys = ["eta", "type", "type_profile", "xi_w", "gamma_w", "xi_w_last10", "gamma_growth", "width_growth",
            "width_dr_final", "wall_resolved", "failure",
            "xi_wall_pos", "xi_front", "v_ahead", "v_behind", "v_max", "T_min", "T_max", "finite", "boundary_hit",
            "status", "ms_per_step", "wall_s"]
    with open(os.path.join(out_root, eos, "summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        w.writerows(results)
    return results


def fmt(r):
    return (f"eta={r['eta']:8.0f} GeV  {r.get('type', '?'):12s} xi_w={r.get('xi_w', float('nan')):.5f} "
            f"gamma={r.get('gamma_w', float('nan')):7.3f} growth={r.get('gamma_growth', float('nan')):6.3f} "
            f"dlnW/dlnt={r.get('width_growth', float('nan')):6.3f} "
            f"width={r.get('width_dr_final', float('nan')):6.1f}dr v_ahead={r.get('v_ahead', float('nan')):.4f} "
            f"v_behind={r.get('v_behind', float('nan')):.4f} vmax={r.get('v_max', float('nan')):.4f} "
            f"T/Tn=[{r.get('T_min', float('nan')):.3f},{r.get('T_max', float('nan')):.3f}] "
            f"edge={'HIT' if r.get('boundary_hit') else 'ok'} "
            f"{'wall-resolved' if r.get('wall_resolved') else 'wall-UNDERRESOLVED'} {r.get('status')}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--eos", choices=["consistent", "asis"], required=True)
    ap.add_argument("--etas", type=float, nargs="*", default=[])
    ap.add_argument("--nsteps", type=int, default=100000)
    ap.add_argument("--psteps", type=int, default=1000)
    ap.add_argument("--work", default=os.environ.get("ETA_SCAN_WORK", os.path.join(HERE, "_work")))
    ap.add_argument("--analyse-only", action="store_true")
    ap.add_argument("--scheme", choices=sorted(SCHEMES), default=DEFAULT_SCHEME,
                    help=f"fluid step (default {DEFAULT_SCHEME})")
    args = ap.parse_args()
    root = results_dir(args.scheme)
    if not args.analyse_only:
        for eta in args.etas:
            res, wall = run_one(eta, args.eos, args.scheme, args.work, args.nsteps, args.psteps)
            print(fmt(res) + (f"  [{wall:.0f} s]" if wall else "  [done before]"), flush=True)
            write_summary(root, args.eos)
    else:
        for d in sorted(glob.glob(os.path.join(root, args.eos, "eta_*"))):
            if all(os.path.exists(os.path.join(d, f)) for f in ("track.json", "final.npz", "result.json")):
                reanalyse(d)
    for r in write_summary(root, args.eos):
        print(fmt(r))


if __name__ == "__main__":
    sys.exit(main())
