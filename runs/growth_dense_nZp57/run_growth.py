"""Early growth of the bubbles at the conformal B-L point M_BL = 10 TeV, g_BL = 0.3, n_Z' = 57.

For each friction eta (GeV) field_fluid_cuda evolves the critical bubble at Tn = 1140 GeV, at rest,
to t = 0.05 GeV^-1 in a box R = 0.06 GeV^-1 with the equation of state consistent with V_T
(conformal_BL_nZp57_dense.cfg). Lattices (dt/dr = 0.1 as in production; snapshots every 2.5e-4 GeV^-1):
  x1  dr = 1e-5,    dt = 1e-6    GeV^-1 (production, cpp/configs/conformal_BL.cfg), N = 6 000
  x2  dr = 5e-6,    dt = 5e-7    GeV^-1, N = 12 000
  x8  dr = 1.25e-6, dt = 1.25e-7 GeV^-1, N = 48 000
Fluid step (--scheme; the keys of each are passed explicitly):
  fct_redesign  the default: that of field_fluid_cuda since 14 Dec 2026 (human_redable/README.md), the
                redesigned flux-corrected transport with the expansion cap and the admissibility limiter
                (since 13 Dec 2026), with the L-stable source step (implicit_source=1 sigma_vacuum=1,
                passed since 15 Dec 2026; the explicit source step before; scan_eta.FCT_REDESIGN);
                results in fct_redesign/<lattice>/
  centred       the upwind step with centred_fluxes = 1: the low-order fluxes are averaged over t and
                t + dt as well (Heun step); results in centred_fluxes/<lattice>/
  original      the upwind step of run.py; results in original_scheme/<lattice>/. A grid-scale
                instability grows in the fluid ahead of the bubble from t ~ 0.003 GeV^-1 on x8 (README.md)
The runs before 12 Dec 2026 are those of centred and original.
Snapshots go to a scratch folder (--work). From them this script writes <scheme dir>/<lattice>/eta_<eta>/:
  track.json     per snapshot: wall radius R_w (phi = v_t/2), wall speed v_w = -phidot/psi at R_w
                 (the speed of the phi = v_t/2 level set; psi = dphi/dr), wall width (phi from 3/4
                 to 1/4 of v_t), phi(0), fluid extremes, outermost perturbed radius, and osc_ahead /
                 osc_all: amplitude of a sustained grid-scale oscillation of v (period 2 or 4 cells,
                 over at least 16 cells) ahead of the wall / anywhere
  spacetime.npz  phi/v_t, v and T/Tn averaged over 2000 radial bins, at t = 0 and every snapshot
  profiles.npz   phi/v_t, v and T/Tn at full resolution, at t = 0 and every 2.5e-3 GeV^-1
  result.json    summary as in the eta scan (xi_w over the last 30 %, type of the final profile)
  run_info.json, log.txt
Snapshots are deleted afterwards unless --keep-snapshots is given. Runs whose result.json exists are
skipped (--analyse-only redoes the analysis from kept snapshots).

  python cuda/runs/growth_dense_nZp57/run_growth.py --lattice x1 x2 x8 --etas 0 2000 4000 --work C:/scratch/growth
      [--scheme fct_redesign|centred|original]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(HERE, "..", "eta_scan_nZp57"))
import scan_eta as se  # noqa: E402  (wall crossing, snapshot metrics, solution type)

EXE = os.path.join(PROJECT, "human_redable", "bin", "field_fluid_cuda.exe")
CFG = os.path.join(HERE, "conformal_BL_nZp57_dense.cfg")
TN = 1140.0
T_SNAP = 2.5e-4          # GeV^-1 between snapshots
T_PROFILE = 2.5e-3       # GeV^-1 between full-resolution profiles
NBINS = 2000             # radial bins of spacetime.npz
LATTICES = {lat: {"dr": dr, "dt": dt, "overrides": [f"dr={dr:g}", f"dt={dt:g}"]}
            for lat, dr, dt in (("x1", 1e-5, 1e-6), ("x2", 5e-6, 5e-7), ("x8", 1.25e-6, 1.25e-7))}
# fluid step (docstring): results folder and the keys of field_fluid_cuda
SCHEMES = {"fct_redesign": {"dir": "fct_redesign", "overrides": se.FCT_REDESIGN},
           "centred": {"dir": "centred_fluxes", "overrides": ["fct=0", "centred_fluxes=1"]},
           "original": {"dir": "original_scheme", "overrides": ["fct=0", "centred_fluxes=0"]}}
DEFAULT_SCHEME = "fct_redesign"


def grid_oscillation(v, window=16):
    """Amplitude of a sustained grid-scale oscillation (period 2 or 4 cells) in v, per window of cells.

    Per cell: the larger of |second difference| over 1 and over 2 cells (/4), which is the full
    amplitude for a period-2 or period-4 pattern and ~dr^2 v'' for a smooth profile; then the minimum
    over `window` consecutive cells, so that an isolated shock (a few cells) does not count."""
    f = np.zeros_like(v)
    f[1:-1] = np.abs(v[:-2] - 2 * v[1:-1] + v[2:]) / 4
    f[2:-2] = np.maximum(f[2:-2], np.abs(v[:-4] - 2 * v[2:-2] + v[4:]) / 4)
    return np.lib.stride_tricks.sliding_window_view(f, window).min(axis=1)


def crossing_speed(r, phi, phidot, psi, level):
    """Speed of the outermost phi = level crossing, -phidot/psi there (linear interpolation)."""
    above = phi >= level
    idx = np.where(above[:-1] & ~above[1:])[0]
    if idx.size == 0:
        return float("nan")
    i = idx[-1]
    w = (phi[i] - level) / (phi[i] - phi[i + 1])
    pd = phidot[i] + w * (phidot[i + 1] - phidot[i])
    ps = psi[i] + w * (psi[i + 1] - psi[i])
    return float(-pd / ps) if ps != 0 else float("nan")


def binned(a, nbin):
    n = (a.size - 1) // nbin * nbin
    return a[:n].reshape(-1, (a.size - 1) // nbin).mean(axis=1) if n else a


def metrics(z, vt, dr):
    se.DR = dr  # scan_eta measures the wall width in units of its module-level lattice spacing
    m = se.snapshot_metrics(z, vt)
    r, phi, v = z["r"], z["phi"], z["v"]
    m["v_w"] = crossing_speed(r, phi, z["phidot"], z["psi"], 0.5 * vt)
    m["width"] = m["width_dr"] * dr
    m["phi0"] = float(phi[0] / vt)
    moving = np.nonzero(np.abs(v) > 1e-2)[0]
    m["r_v01"] = float(r[moving[-1]]) if moving.size else float("nan")   # outermost |v| > 0.01
    osc = grid_oscillation(v)
    start = r[:osc.size] > (m["R_w"] if np.isfinite(m["R_w"]) else 0.0) + 5e-4
    m["osc_ahead"] = float(np.max(osc[start])) if start.any() else 0.0   # ahead of the wall
    m["osc_all"] = float(np.max(osc))                                      # anywhere
    return m


def initial_state(work):
    """t = 0: the critical bubble on the lattice, plasma at rest at Tn."""
    with np.load(os.path.join(work, "critical_bubble.npz")) as z:
        r, phi = z["r"], z["phi"]
    return {"r": r, "phi": phi, "v": np.zeros_like(r), "T": np.full_like(r, TN)}


def analyse(work, out_dir, eta, lattice, scheme):
    dr, dt = LATTICES[lattice]["dr"], LATTICES[lattice]["dt"]
    vt, s3t = se.bounce_vt(out_dir)
    files = se.snapshot_files(work)
    if not files:
        return None
    every_profile = int(round(T_PROFILE / dt))
    z0 = initial_state(work)
    r = z0["r"]
    nb = NBINS
    times, rows, st_phi, st_v, st_T = [0.0], [], [], [], []
    prof_t, prof_phi, prof_v, prof_T = [0.0], [z0["phi"] / vt], [z0["v"]], [z0["T"] / TN]
    st_phi.append(binned(z0["phi"] / vt, nb))
    st_v.append(binned(z0["v"], nb))
    st_T.append(binned(z0["T"] / TN, nb))
    final = None
    for f in files:
        step = se.step_of(f)
        with np.load(f) as z:
            zz = {k: z[k] for k in ("r", "phi", "phidot", "psi", "v", "T", "tau", "Z")}
        m = metrics(zz, vt, dr)
        m["t"] = step * dt
        rows.append(m)
        times.append(m["t"])
        st_phi.append(binned(zz["phi"] / vt, nb))
        st_v.append(binned(zz["v"], nb))
        st_T.append(binned(zz["T"] / TN, nb))
        if step % every_profile == 0:
            prof_t.append(m["t"])
            prof_phi.append(zz["phi"] / vt)
            prof_v.append(zz["v"])
            prof_T.append(zz["T"] / TN)
        final = zz
    os.makedirs(out_dir, exist_ok=True)
    f32 = lambda x: np.asarray(x, dtype=np.float32)  # noqa: E731
    np.savez_compressed(os.path.join(out_dir, "spacetime.npz"), t=np.array(times), r=binned(r, nb),
                        phi=f32(st_phi), v=f32(st_v), T=f32(st_T), vt=vt, Tn=TN, dr=dr, dt=dt, eta=eta)
    np.savez_compressed(os.path.join(out_dir, "profiles.npz"), t=np.array(prof_t), r=r, phi=f32(prof_phi),
                        v=f32(prof_v), T=f32(prof_T), vt=vt, Tn=TN, dr=dr, dt=dt, eta=eta)
    with open(os.path.join(out_dir, "track.json"), "w", encoding="utf-8") as fh:
        json.dump({"eta": eta, "vt": vt, "lattice": lattice, "scheme": scheme, "dr": dr, "dt": dt,
                   "snapshots": rows}, fh, indent=0)
    se.DR = dr
    res = se.summarise(rows, final, vt, eta, se.step_of(files[-1]))
    res.update(lattice=lattice, scheme=scheme, dr=dr, dt=dt, vt=vt, S3_over_T=s3t)
    return res


def run_one(eta, lattice, scheme, work_root, keep, analyse_only):
    name = f"eta_{int(round(eta)):05d}"
    out_dir = os.path.join(HERE, SCHEMES[scheme]["dir"], lattice, name)
    work = os.path.join(work_root, scheme, lattice, name)
    if not analyse_only:
        if os.path.exists(os.path.join(out_dir, "result.json")):
            with open(os.path.join(out_dir, "result.json"), encoding="utf-8") as fh:
                return json.load(fh), 0.0
        if os.path.isdir(work):
            shutil.rmtree(work)
        os.makedirs(work)
        os.makedirs(out_dir, exist_ok=True)
        lat = LATTICES[lattice]
        cmd = [EXE, CFG, f"eta={eta:g}", *lat["overrides"], *SCHEMES[scheme]["overrides"],
               f"psteps={int(round(T_SNAP / lat['dt']))}",
               f"progress_every={int(round(0.005 / lat['dt']))}", f"output_dir={work}",
               f"run_info={os.path.join(out_dir, 'run_info.json')}"]
        t0 = time.time()
        with open(os.path.join(out_dir, "log.txt"), "w", encoding="utf-8") as log:
            log.write(" ".join(cmd) + "\n\n")
            log.flush()
            proc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
        wall = time.time() - t0
    else:
        proc, wall = None, 0.0
        old_path = os.path.join(out_dir, "result.json")
        old = json.load(open(old_path, encoding="utf-8")) if os.path.exists(old_path) else {}
    res = analyse(work, out_dir, eta, lattice, scheme) or {"eta": eta, "type": "failed (no snapshot)"}
    if proc is None:
        res.update({k: old[k] for k in ("exit_code", "wall_s") if k in old})
    with open(os.path.join(out_dir, "run_info.json"), encoding="utf-8") as fh:
        info = json.load(fh)
    se.mark_failed(res, info.get("status"), info.get("error"))
    res["ms_per_step"] = info.get("time_loop", {}).get("ms_per_step")
    if proc is not None:
        res.update(exit_code=proc.returncode, wall_s=wall)
    with open(os.path.join(out_dir, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    if not keep:
        shutil.rmtree(work)
    return res, wall


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--etas", type=float, nargs="+", default=[0, 2000, 4000])
    ap.add_argument("--lattice", nargs="+", choices=sorted(LATTICES), default=["x1", "x2", "x8"])
    ap.add_argument("--scheme", choices=sorted(SCHEMES), default=DEFAULT_SCHEME,
                    help=f"fluid step (default {DEFAULT_SCHEME})")
    ap.add_argument("--work", default=os.environ.get("GROWTH_WORK", os.path.join(HERE, "_work")))
    ap.add_argument("--keep-snapshots", action="store_true")
    ap.add_argument("--analyse-only", action="store_true", help="redo the analysis from kept snapshots")
    args = ap.parse_args()
    for lattice in args.lattice:
        for eta in args.etas:
            res, wall = run_one(eta, lattice, args.scheme, args.work, args.keep_snapshots or args.analyse_only,
                                args.analyse_only)
            print(f"{args.scheme:8s} {lattice:3s} eta={eta:6.0f} GeV  {res.get('type', '?'):10s} "
                  f"xi_w={res.get('xi_w', float('nan')):.4f} "
                  f"width={res.get('width_dr_final', float('nan')):.1f} dr  status={res.get('status')}  "
                  f"ms/step={res.get('ms_per_step')}" + (f"  [{wall:.0f} s]" if wall else ""), flush=True)


if __name__ == "__main__":
    sys.exit(main())
