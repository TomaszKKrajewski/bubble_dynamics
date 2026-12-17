"""Sound speeds, transition strength and Jouguet velocity of the conformal B-L point (M = 10 TeV,
g_BL = 0.3, n_Z' = 57, Tn = 1140 GeV), from the code's own equation of state: field_fluid
--dump-functions with conformal_BL_nZp57.cfg, for the consistent EoS (consistent_eos = 1) or the
original one of Cpotential.pyx ("asis", consistent_eos = 0).

The code's equation of state is p = -V_T and w = e + p = -T D, with D its function dVTdT (the true
T derivative of V_T for the consistent EoS, 2 pi^2 too large in the light species' radiation term
for "asis"). The sound speed c_s^2 = dp/de at fixed phi = (dp/dT)/(de/dT), with dp/dT = -dV_T/dT
(true derivative: D of the consistent EoS) and de/dT = -D - T dD/dT + dV_T/dT; for the consistent
EoS this is D / (T dD/dT). It depends on the model, the phase and T; it is evaluated in the
symmetric phase (phi = 0) and in the broken phase (phi = v_t at Tn) on a grid of temperatures. At Tn:
  bag:      theta = (e - 3p)/4, alpha_theta = (theta_s - theta_b)/(3 w_s/4),
            c_J = (1 + sqrt(3 alpha^2 + 2 alpha)) / (sqrt(3) (1 + alpha))   (assumes c_s^2 = 1/3)
  nu model (Giese, Konstandin, van de Vis 2020): c_b = c_s of the broken phase at Tn,
            pseudotrace thetabar = (e - p/c_b^2)/4, alpha_thetabar = (thetabar_s - thetabar_b)/(3 w_s/4),
            c_J = (1 + sqrt(3 a (1 - c_b^2 + 3 c_b^2 a))) / (1/c_b + 3 c_b a)
Writes eos_reference_<eos>.json next to this file; load(eos) returns it (computing it if missing).

  python cuda/runs/eta_scan_nZp57/eos_reference.py [--eos consistent asis]
"""
import argparse
import json
import math
import os
import subprocess
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
EXE = os.path.join(PROJECT, "cpp", "bin", "field_fluid.exe")
CFG = os.path.join(HERE, "conformal_BL_nZp57.cfg")
TN = 1140.0
VT = 16666.147314998176          # broken minimum at Tn (C++ bounce; the same for both EoS)
EOS_FLAG = {"consistent": "consistent_eos=1", "asis": "consistent_eos=0"}


def path_of(eos):
    return os.path.join(HERE, f"eos_reference_{eos}.json")


def dump(flag):
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "dump.npz")
        subprocess.run([EXE, "--dump-functions", CFG, path, flag, f"dump_phi_max={2 * VT!r}",
                        "dump_n_phi=3", f"dump_T_min={0.01 * TN}", f"dump_T_max={3 * TN}", "dump_n_T=600"],
                       check=True, stdout=subprocess.DEVNULL)
        with np.load(path) as z:
            return {k: z[k] for k in ("phi", "T", "VT", "dVTdT", "d2VTdT2")}


def compute(eos="consistent"):
    d = dump(EOS_FLAG[eos])
    true = dump(EOS_FLAG["consistent"])      # true dV_T/dT (V_T is the same for both)
    out = {"eos": eos, "Tn": TN, "phi_broken": VT, "source": f"field_fluid --dump-functions, {EOS_FLAG[eos]}"}
    phases = {}
    for name, phi0 in (("symmetric", 0.0), ("broken", VT)):
        m = np.abs(d["phi"] - phi0) <= 1e-9 * max(1.0, phi0)   # the dump adds small phi values too
        o = np.argsort(d["T"][m])
        T, V, D, D2 = (d[k][m][o] for k in ("T", "VT", "dVTdT", "d2VTdT2"))
        V1 = true["dVTdT"][m][o]
        cs2 = -V1 / (-D - T * D2 + V1)          # (dp/dT) / (de/dT), e = -T D + V
        phases[name] = {"T": T, "p": -V, "w": -T * D, "e": -T * D + V, "cs2": cs2}
    out["T_over_Tn"] = (phases["symmetric"]["T"] / TN).tolist()
    for name, ph in phases.items():
        out[f"cs2_{name}"] = ph["cs2"].tolist()

    def at_tn(name, key):
        ph = phases[name]
        return float(np.interp(TN, ph["T"], ph[key]))

    s = {k: at_tn("symmetric", k) for k in ("p", "w", "e", "cs2")}
    b = {k: at_tn("broken", k) for k in ("p", "w", "e", "cs2")}
    theta_s, theta_b = (s["e"] - 3 * s["p"]) / 4, (b["e"] - 3 * b["p"]) / 4
    alpha = (theta_s - theta_b) / (0.75 * s["w"])
    cj_bag = (1 + math.sqrt(3 * alpha**2 + 2 * alpha)) / (math.sqrt(3) * (1 + alpha))
    cb2 = b["cs2"]
    cb = math.sqrt(cb2)
    tb_s, tb_b = (s["e"] - s["p"] / cb2) / 4, (b["e"] - b["p"] / cb2) / 4
    abar = (tb_s - tb_b) / (0.75 * s["w"])
    cj_nu = (1 + math.sqrt(3 * abar * (1 - cb2 + 3 * cb2 * abar))) / (1 / cb + 3 * cb * abar)
    out.update(cs2_symmetric_Tn=s["cs2"], cs2_broken_Tn=b["cs2"], alpha_theta=alpha, cJ_bag=cj_bag,
               alpha_thetabar=abar, cJ_nu=cj_nu)
    with open(path_of(eos), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    return out


def load(eos="consistent"):
    if not os.path.exists(path_of(eos)):
        return compute(eos)
    with open(path_of(eos), encoding="utf-8") as fh:
        return json.load(fh)


def cs(ref, phase, t_over_tn):
    """Sound speed of the symmetric (phi = 0) or broken (phi = v_t at Tn) phase at T = t_over_tn * Tn."""
    return math.sqrt(float(np.interp(t_over_tn, ref["T_over_Tn"], ref[f"cs2_{phase}"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--eos", nargs="*", default=["consistent", "asis"], choices=sorted(EOS_FLAG))
    for eos in ap.parse_args().eos:
        r = compute(eos)
        print(f"{eos}: at Tn c_s^2 symmetric {r['cs2_symmetric_Tn']:.5f}, broken {r['cs2_broken_Tn']:.5f} "
              f"(c_s {math.sqrt(r['cs2_symmetric_Tn']):.4f} / {math.sqrt(r['cs2_broken_Tn']):.4f}); "
              f"alpha_theta {r['alpha_theta']:.4f}, c_J bag {r['cJ_bag']:.5f}; alpha_thetabar "
              f"{r['alpha_thetabar']:.4f}, c_J nu model {r['cJ_nu']:.5f}")
        for x in (0.02, 0.5, 0.8, 1.0, 1.5, 2.3):
            print(f"   T = {x:4.2f} Tn: c_s symmetric {cs(r, 'symmetric', x):.4f}, broken {cs(r, 'broken', x):.4f}")


if __name__ == "__main__":
    main()
