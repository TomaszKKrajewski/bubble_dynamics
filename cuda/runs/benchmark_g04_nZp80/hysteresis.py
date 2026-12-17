"""Hysteresis test of the second benchmark (bench.py): the friction eta is changed during the run
(field_fluid_cuda key eta_schedule), so that a wall that is already a detonation (or a hybrid) meets a
new eta.

  jump: eta0 from the critical bubble, eta1 from t_switch on
    python cuda/runs/benchmark_g04_nZp80/hysteresis.py jump --eta0 1000 --eta1 1100 1200 [--ts 0.05]
  ramp: eta0 until t0, then eta in equal stairs every --every up (or down) to eta1 at t1, eta1 after
    python cuda/runs/benchmark_g04_nZp80/hysteresis.py ramp --eta0 1000 --eta1 2000 [--t0 0.05] [--t1 0.25]
  refresh: recompute the derived fields of result.json from track.json for all runs (no GPU)
    python cuda/runs/benchmark_g04_nZp80/hysteresis.py refresh

Lattice: dr = 1e-5, dt = 1e-6, R = t_max = 0.25 GeV^-1 (the box holds a detonation front up to the end).
Fluid step: --scheme fct_redesign (the default: redesigned flux-corrected transport, results in
fct_redesign/hysteresis/) or upwind_centred (the runs before 12 Dec 2026, in hysteresis/ of this
folder); bench.SCHEMES. refresh takes --scheme too.
Results: <scheme folder>/hysteresis/<name>/ with the files of scan.py; result.json also has eta0, eta1,
the switch times, the speed after the last switch and the first change of branch after the first switch
(a shock ahead of the wall appears or disappears: eta, t and v_w just before), and every row of
track.json has the eta of the step that ended at that snapshot. Snapshots (every 2.5e-3 GeV^-1) go to --work and are deleted
after the analysis. Runs whose result.json exists are skipped unless --force.
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bench  # noqa: E402

TAG = "hysteresis"
DT = 1e-6


def schedule_jump(eta1, ts):
    return [(ts, eta1)]


def schedule_ramp(eta0, eta1, t0, t1, every):
    n = int(round((t1 - t0) / every))
    return [(t0 + i * every, eta0 + (eta1 - eta0) * (i + 1) / n) for i in range(n)]


def eta_of_step(sched, eta0, k):
    """eta used in step k (0-based; the snapshot at step k ends with step k - 1)."""
    eta = eta0
    for t, e in sched:
        if int(round(t / DT)) <= k:
            eta = e
    return eta


def post_switch(track, t_from):
    """Speed and its drift after the (last) switch: v_w at the end (mean of the last 3 snapshots), its
    change over the last 20% of the window after t_from, the extremes of v_w after t_from."""
    rows = [m for m in track if m["t"] > t_from + 1e-12 and np.isfinite(m.get("v_w", np.nan))]
    if len(rows) < 6:
        return {}
    t = np.array([m["t"] for m in rows])
    v = np.array([m["v_w"] for m in rows])
    j = np.searchsorted(t, t[-1] - 0.2 * (t[-1] - t_from))
    return {"v_w_end": float(v[-3:].mean()), "drift_post_last20": float(v[-3:].mean() - v[max(j - 1, 0):j + 2].mean()),
            "v_w_min_post": float(v.min()), "v_w_max_post": float(v.max()),
            "t_window": [float(t_from), float(t[-1])]}


def transition(track, t_from):
    """First snapshot after t_from at which a shock ahead of the wall (max T ahead > 1.01 Tn) appears or
    disappears, with eta, v_w and t of the snapshot before it (the last one of the old branch)."""
    rows = [m for m in track if m["t"] >= t_from - 1e-12]
    if len(rows) < 2:
        return {}
    shock = [m.get("T_ahead", 1.0) > 1.01 for m in rows]
    for i in range(1, len(rows)):
        if shock[i] != shock[0]:
            b = rows[i - 1]
            return {"transition": "detonation -> shock ahead" if shock[i] else "shock ahead -> gone",
                    "t_transition": rows[i]["t"], "eta_transition": rows[i].get("eta"),
                    "t_before": b["t"], "eta_before": b.get("eta"), "v_w_before": b.get("v_w")}
    return {"transition": None}


def extras(tr, sched):
    """Fields of result.json computed from track.json: speed after the last switch, branch change."""
    out = post_switch(tr["snapshots"], sched[-1][0])
    out.update(transition(tr["snapshots"], sched[0][0]))
    return out


def run_one(name, eta0, sched, a, kind):
    out = os.path.join(bench.results_dir(a.scheme), TAG, name)
    if os.path.exists(os.path.join(out, "result.json")) and not a.force:
        return None
    work = os.path.join(a.work, a.scheme, TAG, name)
    psteps = int(round(2.5e-3 / DT))
    text = ",".join(f"{t:.7g}:{e:.10g}" for t, e in sched)
    over = [f"R={a.R:g}", "dr=1e-5", f"dt={DT:g}", f"t_max={a.tmax:g}", f"psteps={psteps}", f"eta_schedule={text}"]
    rc, wall = bench.run(eta0, work, os.path.join(out, "run_info.json"), over, a.scheme)
    eta1 = sched[-1][1]
    res = bench.analyse(work, out, eta1) or {"eta": eta1, "type": "failed (no snapshot)"}
    tpath = os.path.join(out, "track.json")
    if os.path.exists(tpath):
        with open(tpath, encoding="utf-8") as fh:
            tr = json.load(fh)
        for m in tr["snapshots"]:
            m["eta"] = eta_of_step(sched, eta0, int(round(m["t"] / DT)) - 1)
        tr.update({"eta0": eta0, "eta1": eta1, "kind": kind, "schedule": sched})
        with open(tpath, "w", encoding="utf-8") as fh:
            json.dump(tr, fh, indent=0)
        res.update(extras(tr, sched))
    res.update({"kind": kind, "eta0": eta0, "eta1": eta1, "t_switch": sched[0][0], "t_last_switch": sched[-1][0],
                "n_switches": len(sched), "wall_s": wall, "scheme": a.scheme})
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    report(name, res)
    return res


def report(name, res):
    tr = ""
    if res.get("transition"):
        tr = (f" {res['transition']} at t={res['t_transition']:.4f} (eta={res['eta_transition']:g}; before: "
              f"v_w={res['v_w_before']:.4f}, eta={res['eta_before']:g})")
    print(f"{name}: {res.get('type', '?'):12s} v_w(end)={res.get('v_w_end', float('nan')):.4f} "
          f"drift={res.get('drift_post_last20', float('nan')):+.1e} min after switch={res.get('v_w_min_post', float('nan')):.4f} "
          f"T_ahead={res.get('T_ahead') or float('nan'):.3f} [{res.get('wall_s', 0):.0f} s]{tr}", flush=True)


def refresh(root):
    """Recompute the fields of extras() for every finished run in root (no GPU), e.g. after a change here."""
    if not os.path.isdir(root):
        print(f"no runs in {root}")
        return
    for d in sorted(os.listdir(root)):
        rp, tp = os.path.join(root, d, "result.json"), os.path.join(root, d, "track.json")
        if not (os.path.exists(rp) and os.path.exists(tp)):
            continue
        with open(rp, encoding="utf-8") as fh:
            res = json.load(fh)
        with open(tp, encoding="utf-8") as fh:
            tr = json.load(fh)
        for k in ("transition", "t_transition", "eta_transition", "t_before", "eta_before", "v_w_before",
                  "drift_post_last20", "v_w_min_post", "v_w_max_post", "t_window"):
            res.pop(k, None)
        res.update(extras(tr, [tuple(x) for x in tr["schedule"]]))
        with open(rp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=1)
        report(d, res)
    summary(root)


def summary(root):
    rows = []
    for d in sorted(os.listdir(root)):
        p = os.path.join(root, d, "result.json")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as fh:
                r = json.load(fh)
            r["name"] = d
            rows.append(r)
    with open(os.path.join(root, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["jump", "ramp", "refresh"])
    ap.add_argument("--eta0", type=float)
    ap.add_argument("--eta1", type=float, nargs="+")
    ap.add_argument("--ts", type=float, default=0.05, help="jump: time of the switch")
    ap.add_argument("--t0", type=float, default=0.05, help="ramp: first stair")
    ap.add_argument("--t1", type=float, default=0.25, help="ramp: eta1 reached at t1 - every")
    ap.add_argument("--every", type=float, default=1e-3, help="ramp: time between stairs")
    ap.add_argument("--tmax", type=float, default=0.25)
    ap.add_argument("--R", type=float, default=0.25)
    ap.add_argument("--work", default=os.path.join(HERE, "_work"))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--scheme", choices=sorted(bench.SCHEMES), default=bench.DEFAULT_SCHEME,
                    help=f"fluid step (default {bench.DEFAULT_SCHEME})")
    a = ap.parse_args()
    root = os.path.join(bench.results_dir(a.scheme), TAG)
    if a.kind == "refresh":
        refresh(root)
        return
    if a.eta0 is None or not a.eta1:
        ap.error("jump and ramp need --eta0 and --eta1")
    for eta1 in a.eta1:
        if a.kind == "jump":
            name = f"{'up' if eta1 > a.eta0 else 'down'}_{a.eta0:05.0f}_to_{eta1:05.0f}"
            if abs(a.ts - 0.05) > 1e-12:
                name += f"_ts{a.ts:g}"
            run_one(name, a.eta0, schedule_jump(eta1, a.ts), a, "jump")
        else:
            name = f"ramp_{a.eta0:05.0f}_to_{eta1:05.0f}"
            run_one(name, a.eta0, schedule_ramp(a.eta0, eta1, a.t0, a.t1, a.every), a, "ramp")
    summary(root)


if __name__ == "__main__":
    main()
