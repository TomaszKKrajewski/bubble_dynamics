"""Second benchmark of the conformal B-L model (M_BL = 10 TeV, g_BL = 0.4, n_Z' = 80, Tn = 2175.667 GeV):
constants, running field_fluid_cuda, and the analysis of one run.

analyse(work, out, eta) reads the snapshots of a run and writes to <out>:
  track.json   per snapshot: t, R_w (phi = v_t/2), wall width, v_w = dR_w/dt (central differences),
               fluid extremes, temperature just ahead of the wall, shock front, boundary check
  final.npz    the last snapshot (r, phi, phidot, psi, v, T, P, tau, Z)
  profiles.npz phi/v_t, v, T/Tn at full resolution every 10th snapshot (float32)
  result.json  summary: xi_w (slope of R_w over the last 30%), v_w at the end and its drift (change of
               dR_w/dt over the last 20% of the run), solution type, T ahead of the wall, front
The solution type comes from the final profile: a shock wave ahead of the wall (plasma moving where the
field is already in the symmetric phase, phi < 0.01 v_t, by more than 1e-3) and a rarefaction behind
it (outflow behind the wall reaching 15% of its maximum within 2% in xi); detonation: rarefaction
only, deflagration: shock only, hybrid: both; runaway: gamma_w still growing at the end.

Fluid step (SCHEMES; scan.py, hysteresis.py and the plot scripts take it as --scheme):
  fct_redesign    the default of field_fluid_cuda since 14 Dec 2026 (human_redable/README.md): the
                  redesigned flux-corrected transport with the expansion cap and the admissibility
                  limiter (since 13 Dec 2026), with the L-stable source step (implicit_source=1
                  sigma_vacuum=1, passed since 15 Dec 2026; the explicit source step before); results
                  in fct_redesign/
  upwind_centred  the upwind step with centred fluxes, with which every run before 12 Dec 2026 was
                  made; results in this folder (x1_t015/, hysteresis/, ...)
The keys of each are passed explicitly, so a later change of the program's defaults does not change
what a results folder holds.
"""
import glob
import json
import os
import re
import shutil
import subprocess
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXE = os.path.join(PROJECT, "human_redable", "bin", "field_fluid_cuda.exe")
CFG = os.path.join(HERE, "conformal_BL_g04_nZp80.cfg")
TN = 2175.6672211380155
VT = 12428.37254            # broken minimum at Tn (C++ bounce)
TC = 3117.2                 # degenerate minima (this code's V_T)
V_EQ = 0.7408               # collaborator's LTE wall speed (hybrid), with their c_b = 0.5808
# from the code's equation of state at Tn (consistent EoS): alpha_theta, c_J (bag; nu model with the
# broken-phase c_s at fixed phi = v_t), sound speeds
ALPHA, CJ_BAG, CJ_NU = 0.4495, 0.8870, 0.8720
CS_SYM = 1 / np.sqrt(3)
CS_BROKEN = {0.8: 0.5586, 1.0: 0.5497, 1.2: 0.5440, 1.44: 0.5379}   # along the broken minimum, T/Tn
# fluid steps (docstring): keys of field_fluid_cuda, results folder ("" = this folder), label for figures
SCHEMES = {
    "fct_redesign": {"keys": ["fct=1", "centred_fluxes=1", "fct_acoustic=1", "fct_exp_pre=0.02", "fct_admissible=0.5",
                              "implicit_source=1", "sigma_vacuum=1"],
                     "dir": "fct_redesign", "label": "redesigned flux-corrected transport"},
    "upwind_centred": {"keys": ["fct=0", "centred_fluxes=1"], "dir": "", "label": "upwind step with centred fluxes"},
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
    above = phi >= level
    idx = np.where(above[:-1] & ~above[1:])[0]
    if idx.size == 0:
        return float("nan")
    i = idx[-1]
    return float(r[i] + (phi[i] - level) / (phi[i] - phi[i + 1]) * (r[i + 1] - r[i]))


def run(eta, work, info_path, overrides, scheme):
    """Run field_fluid_cuda for one friction eta (GeV) with the fluid step scheme (SCHEMES) into the
    scratch folder work."""
    if os.path.isdir(work):
        shutil.rmtree(work)
    os.makedirs(work)
    os.makedirs(os.path.dirname(info_path), exist_ok=True)
    cmd = [EXE, CFG, f"eta={eta:g}", f"output_dir={work}", f"run_info={info_path}", "progress_every=25000",
           *SCHEMES[scheme]["keys"], *overrides]
    t0 = time.time()
    with open(os.path.join(os.path.dirname(info_path), "log.txt"), "w", encoding="utf-8") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    return rc, time.time() - t0


def metrics(z, dr):
    r, phi, v, T = z["r"], z["phi"], z["v"], z["T"]
    Rw = crossing(r, phi, 0.5 * VT)
    width = crossing(r, phi, 0.25 * VT) - crossing(r, phi, 0.75 * VT)
    m = dict(R_w=Rw, width=width, v_max=float(v.max()), v_min=float(v.min()), T_min=float(T.min() / TN),
             T_max=float(T.max() / TN))
    if np.isfinite(Rw):
        ahead = (r > Rw) & (phi < 0.01 * VT)
        moving = ahead & (np.abs(v) > 1e-3)
        m["v_ahead"] = float(v[ahead].max()) if ahead.any() else 0.0
        m["T_ahead"] = float(T[ahead].max() / TN) if ahead.any() else 1.0
        m["r_front"] = float(r[moving][-1]) if moving.any() else float("nan")
    edge = slice(-20, None)
    m["boundary"] = bool(np.max(np.abs(v[edge])) > 1e-6 or np.max(np.abs(T[edge] / TN - 1)) > 1e-6)
    return m


def wall_speed(t, R):
    v = np.full_like(R, np.nan)
    ok = np.isfinite(R)
    if ok.sum() > 2:
        v[ok] = np.gradient(R[ok], t[ok])
    return v


def classify(z, Rw, width):
    """Shock ahead (moving plasma in the symmetric phase) and rarefaction behind the wall."""
    r, phi, v = z["r"], z["phi"], z["v"]
    ahead = (r > Rw) & (phi < 0.01 * VT)
    shock = bool(ahead.any() and v[ahead].max() > 1e-3)
    inside = r < Rw - 3 * max(width, 0)
    vmax = float(v[inside].max()) if inside.any() else 0.0
    t_like = Rw
    behind = inside & (r > Rw - 0.02 * t_like)        # 2% of R_w (in xi: 2% of xi_w) behind the wall
    rarefaction = bool(behind.any() and vmax > 1e-3 and v[behind].mean() > 0.15 * vmax)
    return {(True, False): "deflagration", (True, True): "hybrid", (False, True): "detonation"}.get(
        (shock, rarefaction), "unclear")


def analyse(work, out, eta, keep_snapshots=False):
    files = snapshot_files(work)
    if not files:
        return None
    with open(os.path.join(out, "run_info.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    cfg = info["config"]
    dr, dt = float(cfg.get("dr", 1e-5)), float(cfg.get("dt", 1e-6))
    rows, prof = [], {"t": [], "phi": [], "v": [], "T": []}
    for k, f in enumerate(files):
        with np.load(f) as z:
            d = {key: z[key] for key in ("r", "phi", "phidot", "psi", "v", "T", "P", "tau", "Z")}
        m = metrics(d, dr)
        m["t"] = step_of(f) * dt
        rows.append(m)
        if k % 10 == 9 or k == len(files) - 1:
            prof["t"].append(m["t"])
            prof["phi"].append(np.float32(d["phi"] / VT))
            prof["v"].append(np.float32(d["v"]))
            prof["T"].append(np.float32(d["T"] / TN))
        last = d
    t = np.array([m["t"] for m in rows])
    R = np.array([m["R_w"] for m in rows])
    vw = wall_speed(t, R)
    for m, x in zip(rows, vw):
        m["v_w"] = float(x)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "final.npz"), t=t[-1], **last)
    np.savez_compressed(os.path.join(out, "profiles.npz"), r=last["r"], t=np.array(prof["t"]),
                        **{k: np.array(prof[k]) for k in ("phi", "v", "T")}, vt=VT, Tn=TN)
    with open(os.path.join(out, "track.json"), "w", encoding="utf-8") as fh:
        json.dump({"eta": eta, "dr": dr, "dt": dt, "snapshots": rows}, fh, indent=0)
    ok = np.isfinite(R)
    res = {"eta": eta, "status": info.get("status"), "error": info.get("error"), "t_end": float(t[-1]),
           "ms_per_step": info.get("time_loop", {}).get("ms_per_step")}
    if ok.sum() >= 5:
        n = ok.sum()
        tw, Rw_ = t[ok], R[ok]
        last30 = tw >= tw[-1] - 0.3 * (tw[-1] - tw[0])
        res["xi_w"] = float(np.polyfit(tw[last30], Rw_[last30], 1)[0])
        vv = vw[ok]
        res["v_w_end"] = float(np.nanmean(vv[-3:]))
        j80 = np.searchsorted(tw, tw[-1] - 0.2 * tw[-1])
        res["drift_last20"] = float(np.nanmean(vv[-3:]) - np.nanmean(vv[max(j80 - 1, 0):j80 + 2]))
        res["R_w_end"] = float(Rw_[-1])
        res["width_end_dr"] = float(rows[-1]["width"] / dr)
        res["type"] = classify(last, R[-1], rows[-1]["width"])
        g = 1 / np.sqrt(np.clip(1 - vv**2, 1e-12, None))
        if np.nanmean(vv[-3:]) > 0.995 and g[-1] > 1.1 * g[max(len(g) - 6, 0)]:
            res["type"] = "runaway"
        res["T_ahead"] = rows[-1].get("T_ahead")
        res["v_ahead"] = rows[-1].get("v_ahead")
        res["xi_front"] = rows[-1]["r_front"] / t[-1] if np.isfinite(rows[-1].get("r_front", np.nan)) else None
        res["boundary_hit"] = bool(rows[-1]["boundary"])
    else:
        res["type"] = "no wall"
    if info.get("status") != "ok":
        res["type"] = "failed"
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    if not keep_snapshots:
        shutil.rmtree(work)
    return res
