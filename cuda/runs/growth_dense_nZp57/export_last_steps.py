"""Export the last three time steps of the eta = 0, 2000, 4000 GeV growth runs (x8 lattice, centred
fluxes) to one HDF5 file, last_steps_x8.h5.

The runs are those of centred_fluxes/x8 (same settings), repeated with psteps = 400000 and
last_snapshots = 3 so that field_fluid_cuda writes the full state after steps 399998, 399999 and
400000 (t = 0.05 GeV^-1):
  human_redable\\bin\\field_fluid_cuda.exe cuda\\runs\\growth_dense_nZp57\\conformal_BL_nZp57_dense.cfg eta=<eta>
      dr=1.25e-6 dt=1.25e-7 centred_fluxes=1 psteps=400000 last_snapshots=3 output_dir=<work>\\eta_<eta>
(add fct=0 since 12 Dec 2026, when field_fluid_cuda changed its default fluid step to flux-corrected transport)

Layout of the file:
  /                         attributes: model, lattice, scheme, units, column descriptions
  /eta_00000/step_399998/   one table: equal-length datasets r, phi, phidot, psi, v, T, P, tau, Z, e, w,
                            gamma over the nodes r_j = j dr (attribute "columns" gives the order);
                            attributes step, t, R_w, wall_width
  ...
Checks printed: Z against (tau + P) v, and the last step against profiles.npz of centred_fluxes/x8
(which stores phi/v_t, v, T/Tn in float32): bit-identical after rounding to float32.

  python cuda/runs/growth_dense_nZp57/export_last_steps.py --work <work folder>
"""
import argparse
import datetime
import json
import os

import h5py
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "last_steps_x8.h5")
ETAS = [0, 2000, 4000]
STEPS = [399998, 399999, 400000]
TN = 1140.0

COLUMNS = [  # name, units, description
    ("r", "GeV^-1", "radius of the node, r_j = j dr"),
    ("phi", "GeV", "scalar field phi"),
    ("phidot", "GeV^2", "d phi/dt at the time of the step"),
    ("psi", "GeV^2", "d phi/dr, finite-element derivative of phi at t - dt/2 (the code's psi)"),
    ("v", "1", "fluid velocity (radial, in units of c)"),
    ("T", "GeV", "plasma temperature"),
    ("P", "GeV^4", "pressure p = -V_T(phi, T)"),
    ("tau", "GeV^4", "energy variable tau = w gamma^2 - p (evolved)"),
    ("Z", "GeV^4", "momentum density Z = w gamma^2 v (evolved)"),
    ("e", "GeV^4", "energy density in the fluid frame, e = w - p (derived)"),
    ("w", "GeV^4", "enthalpy density w = (tau + p) / gamma^2 (derived)"),
    ("gamma", "1", "Lorentz factor 1/sqrt(1 - v^2) (derived)"),
]


def crossing(r, phi, level):
    """Outermost radius where phi falls through level (linear interpolation)."""
    above = np.nonzero(phi >= level)[0]
    if above.size == 0 or above[-1] + 1 >= r.size:
        return float("nan")
    j = above[-1]
    return float(r[j] + (phi[j] - level) / (phi[j] - phi[j + 1]) * (r[j + 1] - r[j]))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", required=True, help="folder with eta_<eta>/profiles_step_new<k>.npz")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--etas", type=int, nargs="+", default=ETAS)
    ap.add_argument("--steps", type=int, nargs=3, default=STEPS, help="the three steps (default: the last three)")
    args = ap.parse_args()
    run(args.work, args.out, args.etas, args.steps)


def run(work, out, etas, steps):
    args = argparse.Namespace(work=work, out=out)
    ETAS, STEPS = list(etas), list(steps)  # noqa: N806  (the names of the module defaults)

    infos = {eta: json.load(open(os.path.join(args.work, f"eta_{eta:05d}", "run_info.json"), encoding="utf-8"))
             for eta in ETAS}
    cfg = infos[ETAS[0]]["config"]
    dr, dt, R = float(cfg["dr"]), float(cfg["dt"]), float(cfg["R"])
    vt = float(infos[ETAS[0]]["initial_state"]["vt"])
    with h5py.File(args.out, "w") as f:
        f.attrs["title"] = "Last three time steps of the bubble-growth runs, eta = 0, 2000, 4000 GeV"
        f.attrs["model"] = ("conformal B-L: M_BL = 10 TeV, g_BL = 0.3, n_Z' = 57 (num_boson_dof = 28 + 57, "
                            "num_fermion_dof = 90), Tn = 1140 GeV; equation of state consistent with V_T "
                            "(consistent_eos = 1)")
        f.attrs["start"] = ("critical bubble at rest (S3/T = 130.1) in plasma at rest at Tn; no perturbation, "
                            "growth starts from the lattice discretisation")
        f.attrs["lattice"] = (f"R = {R:g} GeV^-1, dr = {dr:g} GeV^-1, nodes r_j = j dr for j = 0..N, "
                              f"N = {infos[ETAS[0]]['N']}; dt = {dt:g} GeV^-1")
        f.attrs["scheme"] = ("field_fluid_cuda (GPU) with the fluid step with centred fluxes "
                             "(centred_fluxes = 1); see cpp/README.md")
        f.attrs["time"] = ("t = step * dt is the time of the state after that step; step 400000 is "
                           "t = 0.05 GeV^-1. The three steps are consecutive (dt apart).")
        f.attrs["node_N"] = "node N (r = R) is never evolved by the code"
        f.attrs["columns"] = [c[0] for c in COLUMNS]
        f.attrs["column_units"] = [c[1] for c in COLUMNS]
        f.attrs["column_descriptions"] = [c[2] for c in COLUMNS]
        f.attrs["Tn_GeV"] = TN
        f.attrs["vt_GeV"] = vt
        f.attrs["dr_per_GeV"] = dr
        f.attrs["dt_per_GeV"] = dt
        f.attrs["created"] = datetime.date.today().isoformat()
        f.attrs["created_by"] = "cuda/runs/growth_dense_nZp57/export_last_steps.py"
        for eta in ETAS:
            g = f.create_group(f"eta_{eta:05d}")
            g.attrs["eta_GeV"] = float(eta)
            g.attrs["S3_over_T"] = float(infos[eta]["initial_state"]["S3_over_T"])
            walls = []
            for step in STEPS:
                path = os.path.join(args.work, f"eta_{eta:05d}", f"profiles_step_new{step}.npz")
                with np.load(path) as z:
                    d = {k: np.array(z[k], dtype=float) for k in ("r", "phi", "phidot", "psi", "v", "T", "P", "tau", "Z")}
                gamma = 1.0 / np.sqrt(1.0 - d["v"] ** 2)
                d["w"] = (d["tau"] + d["P"]) / gamma**2
                d["e"] = d["w"] - d["P"]
                d["gamma"] = gamma
                s = g.create_group(f"step_{step}")
                s.attrs["step"] = step
                s.attrs["t_per_GeV"] = step * dt
                Rw = crossing(d["r"], d["phi"], 0.5 * vt)
                width = crossing(d["r"], d["phi"], 0.25 * vt) - crossing(d["r"], d["phi"], 0.75 * vt)
                s.attrs["R_w_per_GeV"] = Rw
                s.attrs["wall_width_per_GeV"] = width
                s.attrs["columns"] = [c[0] for c in COLUMNS]
                for name, units, desc in COLUMNS:
                    ds = s.create_dataset(name, data=d[name], compression="gzip", compression_opts=6, shuffle=True)
                    ds.attrs["units"] = units
                    ds.attrs["description"] = desc
                walls.append(Rw)
                n = d["r"].size - 1
                dz = np.max(np.abs((d["tau"][:n] + d["P"][:n]) * d["v"][:n] - d["Z"][:n])) / np.max(np.abs(d["Z"][:n]))
                print(f"eta = {eta:5d} step {step}: t = {step * dt:.9f}, R_w = {Rw:.9f}, width = {width:.3e}, "
                      f"max|v| = {np.max(np.abs(d['v'])):.4f}, T/Tn {d['T'].min() / TN:.4f}..{d['T'].max() / TN:.4f}, "
                      f"|(tau+P)v - Z| / max|Z| = {dz:.1e}")
            # diagnostic only, not stored: over 0.1 dr per step the linear interpolation of R_w is not
            # accurate enough for a speed (eta = 0: 1.005); track.json has dR_w/dt over 2.5e-4 GeV^-1
            print(f"   wall speed from the three steps (central difference of R_w): {(walls[2] - walls[0]) / (2 * dt):.5f}")
            # the last step against the stored profiles of the earlier run (float32)
            ref = os.path.join(HERE, "centred_fluxes", "x8", f"eta_{eta:05d}", "profiles.npz")
            if os.path.exists(ref):
                with np.load(ref) as p:
                    k = int(np.argmin(np.abs(p["t"] - STEPS[-1] * dt)))
                    last = g[f"step_{STEPS[-1]}"]
                    same = (np.array_equal(np.float32(last["phi"][:] / p["vt"]), p["phi"][k])
                            and np.array_equal(np.float32(last["v"][:]), p["v"][k])
                            and np.array_equal(np.float32(last["T"][:] / p["Tn"]), p["T"][k]))
                    print(f"   step {STEPS[-1]} against centred_fluxes/x8 profiles.npz (t = {p['t'][k]:.6f}, float32): "
                          f"{'identical' if same else 'DIFFERENT'}")
    print(f"wrote {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
