"""Metrics of the FCT test runs on the conformal benchmark (bench_run.py): wall speed, rarefaction, noise,
oscillations and terracing.

  python verification/experiments/fct_port/bench_metrics.py RUN [RUN ...]       RUN = <lattice>/<name>, e.g. x1/cuda_fct2_eta2000
  python verification/experiments/fct_port/bench_metrics.py --ref x2/cuda_lo_eta2000 RUN ...   (L1 differences against that run)
Prints a table and writes <work>/results/RUN/metrics.json (final profile and every snapshot); <work> as in
bench_run.py. Lengths that are not lattice units are physical (GeV^-1), so they cover the same part of the profile
on every lattice: W = 1.2e-4 (12 cells of x1) for running means, R_CENTRE = 2e-3 for the bubble centre.

Final profile (t = t_end):
  v_min_behind      smallest v at 2..10 wall widths behind R_w (phi = v_t/2), positive with the rarefaction
  r_edge, xi_edge   inner edge of the rarefaction: innermost point from which v > 1e-3 up to the back of the wall
                    (phi >= 0.99 phi_b); xi_edge is the slope of r_edge(t) over t >= t_end/2
  rare_extrema      local extrema of v between the inner edge and the back of the wall (0: monotone)
  rare_ring_rms/max v - (running mean of v over W) there, 3 W away from either end (grid-scale noise)
  v_rms_interior    rms of v inside 0.8 r_edge (plasma at rest); _vol: weighted with r^2
  centre_max/median largest/median over the snapshots from t_end/4 of the largest |v| at r < R_CENTRE
  ring_rms, ring_max  v - (running mean of v over W) in the shell, from the front of the wall (phi < 0.01 phi_b)
                    + W to 3 W before the shock; shell_extrema: local extrema of v there
  terrace           rms of (slope - running mean of the slope over W) / |mean slope| in the shell (0 for a
                    smooth profile; the extrema count misses a staircase whose slope alternates but keeps its sign)
  slope_min/max     extreme cell slopes dv/dr in the shell (GeV); slope_max > 0: v not monotone there
  xi_shock          where v falls through half the shell maximum, over t (xi_front of bench.py: |v| > 1e-3)
  shock_overshoot   largest v within 3 W before the shock less the shell level (mean v over the W before that)
  shock_cells       cells over which v falls from 90% to 10% of that level
  L1_v, L1_T        mean |v - v_ref|, |T - T_ref|/Tn over 0.5 R_w < r < 1.05 r_front(ref) at the same t (with
                    --ref); dominated by the offsets of wall and shock, so not a measure of the noise
"""
import glob
import json
import os
import re
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(PROJECT, "cuda", "runs", "benchmark_g04_nZp80"))
import bench  # noqa: E402

WORK = os.environ.get("FF_FCT_WORK", os.path.join(tempfile.gettempdir(), "ff_fct_bench"))
RUNS = os.path.join(WORK, "runs")
RES = os.path.join(WORK, "results")
W = 1.2e-4           # GeV^-1, running-mean width (12 cells of x1, 6 of xh, 3 of xq)
R_CENTRE = 2e-3      # GeV^-1, centre region
V_EDGE = 1e-3        # inner edge of the rarefaction: v > V_EDGE continuously from there to the wall
CS_T = sorted(bench.CS_BROKEN.items())


def cs_broken(t_over_tn):
    x, y = zip(*CS_T)
    return float(np.interp(t_over_tn, x, y))


def snapshots(run):
    fs = glob.glob(os.path.join(RUNS, run, "profiles_step_new*.npz"))
    return sorted(fs, key=lambda f: int(re.search(r"new(\d+)\.npz$", f).group(1)))


def running_mean(a, k):
    k = max(1, int(k)) | 1
    return np.convolve(a, np.ones(k) / k, "same"), k


def wall_points(r, phi):
    pb = np.max(phi)
    Rw = bench.crossing(r, phi, 0.5 * bench.VT)
    width = bench.crossing(r, phi, 0.25 * bench.VT) - bench.crossing(r, phi, 0.75 * bench.VT)
    # back of the wall: outermost point behind R_w with phi >= 0.99 phi_b; front: first point beyond R_w with phi < 0.01 phi_b
    i_back = np.nonzero((phi >= 0.99 * pb) & (r < Rw))[0][-1]
    i_front = np.nonzero((phi < 0.01 * pb) & (r > Rw))[0][0]
    return Rw, width, i_back, i_front


def inner_edge(r, v, i_back):
    """Innermost point from which v > V_EDGE continuously up to the back of the wall (nan if v <= V_EDGE there)."""
    below = np.nonzero(v[:i_back + 1] <= V_EDGE)[0]
    if below.size == 0:
        return r[0]
    j = below[-1] + 1
    return r[j] if j <= i_back else np.nan


def profile_metrics(z, t):
    r, phi, v, T = z["r"][:-1], z["phi"][:-1], z["v"][:-1], z["T"][:-1]
    dr = r[1] - r[0]
    Rw, width, ib, jf = wall_points(r, phi)
    m = dict(t=t, R_w=Rw, width_dr=width / dr)
    # behind the wall: 2..10 widths behind R_w (where mu rises to the back value), v must stay positive
    beh = (r > Rw - 10 * width) & (r < Rw - 2 * width)
    m["v_min_behind"] = float(v[beh].min())
    m["v_back"] = float(v[ib])
    m["vbar_back"] = None
    redge = inner_edge(r, v, ib)
    m["r_edge"] = float(redge)
    # monotonicity of the rarefaction: local extrema of v between the inner edge and the back of the wall
    if np.isfinite(redge):
        seg = v[(r >= redge) & (r <= r[ib])]
        d = np.diff(seg)
        m["rare_extrema"] = int(np.sum(d[1:] * d[:-1] < 0))
        # grid-scale noise there: v - (running mean over W), 3 W away from either end
        vr, _ = running_mean(v, int(round(W / dr)))
        sel = (r >= redge + 3 * W) & (r <= r[ib] - 3 * W)
        if sel.sum() > 10:
            hp = (v - vr)[sel]
            m["rare_ring_rms"] = float(np.sqrt(np.mean(hp ** 2)))
            m["rare_ring_max"] = float(np.abs(hp).max())
    else:
        m["rare_extrema"] = -1
    # interior (inside the inner edge, plasma at rest): rms and max |v|
    lim = (redge if np.isfinite(redge) else 0.5 * Rw) * 0.8
    inn = r < lim
    m["v_rms_interior"] = float(np.sqrt(np.mean(v[inn] ** 2))) if inn.any() else np.nan
    # volume-weighted (r^2) rms: the share of the interior that moves
    m["v_rms_interior_vol"] = float(np.sqrt(np.sum(r[inn] ** 2 * v[inn] ** 2) / np.sum(r[inn] ** 2))) if inn.any() else np.nan
    m["v_absmax_interior"] = float(np.abs(v[inn]).max()) if inn.any() else np.nan
    m["v_absmax_centre"] = float(np.abs(v[r < R_CENTRE]).max())
    # shell: from the front of the wall to 3 W before the shock (last point with v above half the shell maximum)
    k = int(round(W / dr))
    vs, kk = running_mean(v, k)
    vmax_shell = vs[jf:].max()
    i_sh = np.nonzero(v > 0.5 * vmax_shell)[0][-1]
    # shock position: where v falls through half the shell maximum (linear interpolation)
    lev = 0.5 * vmax_shell
    m["r_shock"] = float(r[i_sh] + (v[i_sh] - lev) / (v[i_sh] - v[i_sh + 1]) * dr)
    sel = np.arange(v.size)
    sh = (sel >= jf + kk) & (r <= r[i_sh] - 3 * W)
    m["shell_cells"] = int(sh.sum())
    if sh.sum() > 3 * kk:
        hp = (v - vs)[sh]
        m["ring_rms"] = float(np.sqrt(np.mean(hp ** 2)))
        m["ring_max"] = float(np.abs(hp).max())
        d = np.diff(v[sh])
        m["shell_extrema"] = int(np.sum(d[1:] * d[:-1] < 0))
        s = np.diff(v) / dr                 # slope between cells i and i+1
        ss, _ = running_mean(s, k)
        shs = sh[:-1] & sh[1:]
        m["slope_mean"] = float(np.mean(s[shs]))
        m["terrace"] = float(np.sqrt(np.mean((s - ss)[shs] ** 2)) / max(abs(np.mean(s[shs])), 1e-300))
        m["slope_min"], m["slope_max"] = float(s[shs].min()), float(s[shs].max())
        # shock: v above the shell level (mean of v over the W before the last 3 W) within 3 W of the
        # shock (overshoot), and the cells over which v falls from 90% to 10% of that level
        level = float(np.mean(v[(r > r[i_sh] - 4 * W) & (r <= r[i_sh] - 3 * W)]))
        near = (r > r[i_sh] - 3 * W) & (r <= r[i_sh])
        m["shock_overshoot"] = float(v[near].max() - level)
        i90 = np.nonzero(v[:i_sh + 1] >= 0.9 * level)[0][-1]
        i10 = i_sh + np.nonzero(v[i_sh:] <= 0.1 * level)[0][0]
        m["shock_cells"] = int(i10 - i90)
    # temperature extremes ahead of the wall
    m["T_ahead"] = float(T[jf:].max() / bench.TN)
    T_back = float(T[ib] / bench.TN)
    m["T_back"] = T_back
    m["cs_back"] = cs_broken(T_back)
    return m


def run_metrics(run, ref=None):
    res = json.load(open(os.path.join(RES, run, "result.json"), encoding="utf-8"))
    files = snapshots(run)
    dt = 1e-6 * {"xe": 8, "xq": 4, "xh": 2, "x1": 1, "x2": 0.5, "x4": 0.25}[run.split("/")[0]]
    t_end = int(re.search(r"new(\d+)\.npz$", files[-1]).group(1)) * dt
    hist = []
    for f in files:
        t = int(re.search(r"new(\d+)\.npz$", f).group(1)) * dt
        with np.load(f) as z:
            try:
                hist.append(profile_metrics(z, t))
            except (IndexError, ValueError):
                hist.append(dict(t=t))
    fin = hist[-1]
    out = dict(run=run, type=res.get("type"), xi_w=res.get("xi_w"), v_w_end=res.get("v_w_end"),
               drift=res.get("drift_last20"), v_ahead=res.get("v_ahead"), xi_front=res.get("xi_front"),
               ms_per_step=res.get("ms_per_step"), **{k: v for k, v in fin.items() if k != "t"})
    out["vbar_back"] = (out["xi_w"] - fin["v_back"]) / (1 - out["xi_w"] * fin["v_back"])
    out["xi_shock"] = fin["r_shock"] / t_end if "r_shock" in fin else np.nan
    # inner edge speed: fit over t >= t_end / 2
    th = np.array([h["t"] for h in hist if "r_edge" in h])
    re_ = np.array([h["r_edge"] for h in hist if "r_edge" in h])
    ok = (th >= 0.5 * t_end - 1e-12) & np.isfinite(re_)
    out["xi_edge"] = float(np.polyfit(th[ok], re_[ok], 1)[0]) if ok.sum() >= 3 else np.nan
    # centre history from t_end / 4
    c = [h["v_absmax_centre"] for h in hist if "v_absmax_centre" in h and h["t"] >= 0.25 * t_end - 1e-12]
    out["centre_max"], out["centre_median"] = (float(np.max(c)), float(np.median(c))) if c else (np.nan, np.nan)
    vmb = [h["v_min_behind"] for h in hist if "v_min_behind" in h and h["t"] >= 0.25 * t_end - 1e-12]
    out["v_min_behind_hist"] = float(np.min(vmb)) if vmb else np.nan
    if ref is not None:
        out.update(l1_against(run, ref))
    return out, hist


def l1_against(run, ref):
    """Mean |v - v_ref| and |T - T_ref|/Tn over r in [0.5 R_w, 1.05 r_front] at the last common time (same t)."""
    a, b = np.load(snapshots(run)[-1]), np.load(snapshots(ref)[-1])
    r, v, T, phi = a["r"][:-1], a["v"][:-1], a["T"][:-1], a["phi"][:-1]
    rb, vb, Tb = b["r"][:-1], b["v"][:-1], b["T"][:-1]
    Rw = bench.crossing(r, phi, 0.5 * bench.VT)
    moving = np.nonzero(np.abs(vb) > 1e-3)[0]
    rf = rb[moving[-1]]
    m = (r > 0.5 * Rw) & (r < 1.05 * rf)
    vi, Ti = np.interp(r[m], rb, vb), np.interp(r[m], rb, Tb)
    return dict(L1_v=float(np.mean(np.abs(v[m] - vi))), L1_T=float(np.mean(np.abs(T[m] - Ti)) / bench.TN))


def main():
    args = sys.argv[1:]
    ref = None
    if args and args[0] == "--ref":
        ref, args = args[1], args[2:]
    rows = []
    for run in args:
        o, hist = run_metrics(run, ref)
        rows.append(o)
        with open(os.path.join(RES, run, "metrics.json"), "w", encoding="utf-8") as fh:
            json.dump({"final": o, "history": hist}, fh, indent=0)
    keys = ["type", "xi_w", "v_w_end", "drift", "xi_edge", "v_min_behind", "v_min_behind_hist", "rare_extrema", "rare_ring_rms", "rare_ring_max",
            "v_back", "vbar_back", "cs_back", "v_rms_interior", "v_rms_interior_vol", "centre_max", "centre_median", "ring_rms", "ring_max",
            "shell_extrema", "terrace", "slope_min", "slope_max", "slope_mean", "shock_overshoot", "shock_cells", "T_ahead", "v_ahead", "xi_front", "xi_shock",
            "width_dr", "L1_v", "L1_T", "ms_per_step"]
    w = max(len(r["run"]) for r in rows)
    for k in keys:
        vals = []
        for r in rows:
            x = r.get(k)
            if isinstance(x, str) or x is None:
                vals.append(f"{str(x):>12s}")
            elif isinstance(x, int):
                vals.append(f"{x:>12d}")
            elif k in ("xi_w", "v_w_end", "xi_edge", "xi_front", "xi_shock"):
                vals.append(f"{x:>12.5f}")
            else:
                vals.append(f"{x:>12.3g}")
        print(f"{k:18s}" + "".join(vals))
    print(f"{'':18s}" + "".join(f"{r['run'].split('/')[-1][:11]:>12s}" for r in rows))


if __name__ == "__main__":
    main()
