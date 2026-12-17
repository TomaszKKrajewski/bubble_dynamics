"""Where the C++ results first differ from run.py's (diagnostic for docs/cpp_comparison.tex).

1. Finite-element matrices. A small driver built against cpp/src/lattice.cpp (needs g++, the
   compiler of the production build) writes the C++ matrices; they are compared bit by bit with
   those of matrices_high_order.py and matrices_field.py, for the verification lattice (R = 23,
   dr = 0.02) and the production lattice (R = 0.1, dr = 1e-5). Also checks that NumPy's scalar power
   (used by those files) gives the same r**n as the C runtime's pow of the Python build.
2. First time steps. run.py (verification set-up, M2 by default) runs for --steps steps and its
   state is recorded after every step; field_fluid runs from the same initial field with a snapshot
   after every step. Reports per step which fields differ, at how many nodes and by how much.

Results: <runs-dir>/first_differences.json (default runs-dir: runs/compare).
Usage: python first_differences.py [--model M2] [--eta-over-Tc 0.4] [--steps 20] [--cxx g++]
"""
import argparse
import json
import os
import runpy
import shutil
import subprocess
import sys
import tempfile
import types

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CPP, PROJECT, VERIF, config_args, run_exe  # noqa: E402

FIELDS = ["phi", "phidot", "psi", "v", "T", "P", "tau", "Z"]
LATTICES = {"verification": (23.0, 0.02), "production": (0.1, 1e-5)}

DRIVER = r"""
#include <cstdlib>
#include <string>
#include "lattice.hpp"
#include "npy.hpp"
int main(int argc, char** argv) {
    ff::Lattice L(std::atof(argv[2]), std::atof(argv[3]), 1e-3);
    ff::NpzWriter w(argv[1]);
    w.add("mass", L.mass); w.add("kinetic", L.kinetic);
    w.add("deriv_plus", L.deriv_plus); w.add("deriv_minus", L.deriv_minus);
    const char* names[3] = {"diag", "up", "down"};
    for (int c = 0; c < 3; ++c) {
        ff::Vec a(L.adv.size()), l(L.lap.size());
        for (std::size_t j = 0; j < a.size(); ++j) { a[j] = L.adv[j][c]; l[j] = L.lap[j][c]; }
        w.add(std::string("adv_") + names[c], a); w.add(std::string("lap_") + names[c], l);
    }
    w.close();
}
"""


def bits_differ(a, b):
    a, b = np.ascontiguousarray(a, dtype=float), np.ascontiguousarray(b, dtype=float)
    nd = int(np.count_nonzero(a.view(np.int64) != b.view(np.int64)))
    rel = float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300))) if a.size else 0.0
    return nd, a.size, rel


# ---------------------------------------------------------------- internal modes (own process)

def internal_matrices(which, cpp_npz, out_json, work):
    """Python matrices of `which` lattice against the C++ ones in cpp_npz."""
    os.chdir(work)
    if which == "verification":
        with open("case.json", "w", encoding="utf-8") as fh:
            json.dump(dict(model="M2", eta_over_Tc=0.0, dr=0.02, dt=0.002, R=23.0, t_max=1.0), fh)
        os.environ["VERIF_CASE"] = os.path.abspath("case.json")
        sys.path[:0] = [VERIF, PROJECT]
    else:
        sys.path[:0] = [PROJECT]
    import matrices_field as mf  # noqa: E402
    import matrices_high_order as mh  # noqa: E402
    from lattice import N, r  # noqa: E402
    c = np.load(cpp_npz)
    rows = {}
    # only the entries the time step uses (rows 0..N-1; no lower entry in row 0, no upper in row N-1)
    for name, py, cp, rng in (
            ("mass M_j", mh.mass_matrix, c["mass"], slice(0, N)),
            ("advection, diagonal", mh.advection_matrix[:, 0], c["adv_diag"], slice(0, N)),
            ("advection, off-diagonal", np.r_[mh.advection_matrix[:N, 1], mh.advection_matrix[1:N, -1]],
             np.r_[c["adv_up"][:N], c["adv_down"][1:N]], slice(None)),
            ("Laplacian", np.r_[mf.laplacian_matrix[:N - 1, 1], mf.laplacian_matrix[1:N, -1]],
             np.r_[c["lap_up"][:N - 1], c["lap_down"][1:N]], slice(None)),
            ("kinetic", mf.kinetic_matrix, c["kinetic"], slice(0, N)),
            ("derivative", np.r_[mf.derivative_matrix_plus[1:N], mf.derivative_matrix_minus[1:N]],
             np.r_[c["deriv_plus"][1:N], c["deriv_minus"][1:N]], slice(None))):
        nd, n, rel = bits_differ(np.asarray(cp)[rng], np.asarray(py)[rng])
        rows[name] = dict(differ=nd, entries=n, max_rel=rel)
    pow_same = {str(p): bool(all(r[j] ** p == float(r[j]) ** p for j in range(N + 1))) for p in (2, 3, 4)}
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(dict(N=int(N), matrices=rows, numpy_scalar_pow_equals_crt_pow=pow_same), fh, indent=1)


def internal_states(model, eta, steps, work):
    """run.py for `steps` steps with the state recorded after every step (read from run.py's
    globals when its loop asks for the next step)."""
    os.makedirs(os.path.join(work, "benchmarks_data", "point_0"), exist_ok=True)
    with open(os.path.join(work, "case.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(model=model, eta_over_Tc=eta, dr=0.02, dt=0.002, R=23.0, t_max=steps * 0.002), fh)
    os.environ["VERIF_CASE"] = os.path.join(work, "case.json")
    sys.path[:0] = [VERIF, PROJECT]
    os.chdir(work)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *a, **k: None
    states = {}

    def tqdm(iterable, *args, **kwargs):
        for k, item in enumerate(iterable):
            if k:
                g = sys._getframe(1).f_globals
                states[k] = {f: np.array(g[f + "_H"], dtype=float, copy=True) for f in FIELDS}
            if k >= steps:
                break
            yield item

    module = types.ModuleType("tqdm")
    module.tqdm = tqdm
    sys.modules["tqdm"] = module
    import initialization  # noqa: E402  (verification/initialization.py: CosmoTransitions bubble)
    np.save(os.path.join(work, "phi_initial.npy"), np.asarray(initialization.phi, dtype=float))
    runpy.run_path(os.path.join(PROJECT, "run.py"), run_name="__main__")
    np.savez(os.path.join(work, "py_states.npz"), **{f"{f}_{k}": v for k, d in states.items() for f, v in d.items()})


# ---------------------------------------------------------------- driver

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="M2", choices=["M1", "M2"])
    ap.add_argument("--eta-over-Tc", type=float, default=0.4)
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--cxx", default="g++", help="C++ compiler for the lattice driver (that of the production build)")
    ap.add_argument("--runs-dir", default=os.path.join(HERE, "runs", "compare"))
    ap.add_argument("--internal", nargs="+", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.internal:
        if args.internal[0] == "matrices":
            return internal_matrices(*args.internal[1:])
        return internal_states(args.internal[1], float(args.internal[2]), int(args.internal[3]), args.internal[4])

    work = tempfile.mkdtemp(prefix="ff_firstdiff_")
    result = {"model": args.model, "eta_over_Tc": args.eta_over_Tc, "lattices": {}, "steps": []}
    try:
        # 1. matrices
        cxx = shutil.which(args.cxx)
        if cxx:
            src = os.path.join(CPP, "src")
            driver = os.path.join(work, "dump_lattice.cpp")
            with open(driver, "w", encoding="utf-8") as fh:
                fh.write(DRIVER)
            exe = os.path.join(work, "dump_lattice.exe")
            env = dict(os.environ, PATH=os.path.dirname(cxx) + os.pathsep + os.environ.get("PATH", ""))
            subprocess.run([cxx, "-std=c++17", "-O3", "-ffp-contract=off", "-static", "-I" + src, driver,
                            os.path.join(src, "lattice.cpp"), os.path.join(src, "npy.cpp"), "-o", exe],
                           check=True, env=env)
            for which, (R, dr) in LATTICES.items():
                npz, js = os.path.join(work, f"lattice_{which}.npz"), os.path.join(work, f"lattice_{which}.json")
                subprocess.run([exe, npz, repr(R), repr(dr)], check=True)
                subprocess.run([sys.executable, os.path.abspath(__file__), "--internal", "matrices", which, npz, js,
                                work], check=True, stdout=subprocess.DEVNULL)
                with open(js, encoding="utf-8") as fh:
                    result["lattices"][which] = json.load(fh)
                print(f"\n{which} lattice (N = {result['lattices'][which]['N']}): C++ against Python matrices")
                for name, m in result["lattices"][which]["matrices"].items():
                    print(f"  {name:24s} {m['differ']:6d} of {m['entries']:6d} entries differ, max rel {m['max_rel']:.1e}")
        else:
            print(f"{args.cxx} not found: matrix comparison skipped")

        # 2. first steps
        py_work = os.path.join(work, "py")
        subprocess.run([sys.executable, os.path.abspath(__file__), "--internal", "states", args.model,
                        str(args.eta_over_Tc), str(args.steps), py_work], check=True, stdout=subprocess.DEVNULL)
        cpp_out = os.path.join(work, "cpp")
        run_exe(config_args(args.model) + [f"eta_over_Tc={args.eta_over_Tc}", "dr=0.02", "dt=0.002", "R=23.0",
                                           "t_max=", f"nsteps={args.steps}", "psteps=1", f"output_dir={cpp_out}",
                                           f"initial_profile={os.path.join(py_work, 'phi_initial.npy')}"], quiet=True)
        py = np.load(os.path.join(py_work, "py_states.npz"))
        print(f"\n{args.model}, eta/Tc = {args.eta_over_Tc}: C++ against run.py after each step (nodes 0..N-1)")
        for k in range(1, args.steps + 1):
            c = np.load(os.path.join(cpp_out, f"profiles_step_new{k}.npz"))
            row = {"step": k}
            for f in FIELDS:
                a, b = c[f][:-1], py[f"{f}_{k}"][:-1]
                nd, n, _ = bits_differ(a, b)
                scale = float(np.max(np.abs(b)))
                row[f] = dict(differ=nd, max_rel=float(np.max(np.abs(a - b)) / scale) if scale > 0 else 0.0)
            result["steps"].append(row)
            diffs = [f"{f}: {row[f]['differ']} nodes ({row[f]['max_rel']:.1e})" for f in FIELDS if row[f]["differ"]]
            print(f"  step {k:3d}: " + (", ".join(diffs) if diffs else "bit-identical"))
        result["N"] = int(py[f"phi_1"].size - 1)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    os.makedirs(args.runs_dir, exist_ok=True)
    out = os.path.join(args.runs_dir, "first_differences.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(f"\nwritten {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
