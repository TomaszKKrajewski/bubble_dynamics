"""Run one verification case with the project's run.py, unchanged.

A case directory holds case.json, for example
    {"model": "M2", "eta_over_Tc": 0.5, "dr": 0.02, "dt": 0.002, "R": 45.0, "t_max": 40.0}
model: M1 or M2 of arXiv:2303.18216 (Table I); eta in units of Tc; dr, dt, R, t_max in GeV^-1.
Optional "driver": another time-loop script in the project folder (default "run.py"),
e.g. "run_implicit.py".

What this launcher adds around run.py:
  * verification/ goes first on sys.path, so its parameters.py, lattice.py, Cpotential (polynomial
    potential, same C interface), potential.py, bubble.py and initialization.py stand in for the
    project's model-specific modules. run.py itself and every solver module (Cevolution_functions,
    Cflux_corrected_transport, Cthermo, Csolver, Cscaled, matrices_*) are the project's own.
  * run.py hard-codes nsteps = 100000; a stand-in for tqdm ends its time loop after t_max/dt steps
    and prints progress lines instead of a progress bar.
  * headless: Agg backend and a no-op plt.show() (run.py turns warnings into errors and on Windows
    show() with Agg warns); benchmarks_data/point_0/ is created because run.py writes there.
  * afterwards only the last plots_new<k>.pdf is kept (each one redraws all earlier curves).

Outputs in the case directory: run.py's benchmarks_data/point_0/profiles_step_new<k>.npz every
500 steps, the last plots_new<k>.pdf, and run_info.json (status, timing).
Usage: python run_case.py <case_dir>
"""
import glob
import json
import os
import re
import runpy
import sys
import time
import traceback
import types

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.dirname(HERE)
LOOP_STATS = {}


def step_of(path):
    return int(re.search(r"new(\d+)\.(?:pdf|npz)$", path).group(1))


def tqdm_standin(nsteps):
    """Replacement for tqdm.tqdm: yields the first nsteps items and reports progress."""
    def tqdm(iterable, *args, **kwargs):
        t0 = time.time()
        report = max(1, nsteps // 10)
        done = 0
        try:
            for k, item in enumerate(iterable):
                if k >= nsteps:
                    break
                if k and k % report == 0:
                    el = time.time() - t0
                    print(f"[run_case] step {k}/{nsteps}  {el:.0f} s elapsed, ~{el / k * (nsteps - k):.0f} s left",
                          flush=True)
                yield item
                done = k + 1
        finally:
            el = time.time() - t0
            LOOP_STATS.update(steps=done, seconds=round(el, 2), ms_per_step=round(1e3 * el / max(done, 1), 3))
            print(f"[run_case] time loop: {done} steps in {el:.1f} s ({1e3 * el / max(done, 1):.2f} ms/step)",
                  flush=True)
    module = types.ModuleType("tqdm")
    module.tqdm = tqdm
    return module


def main(case_dir):
    case_dir = os.path.abspath(case_dir)
    case_json = os.path.join(case_dir, "case.json")
    os.environ["VERIF_CASE"] = case_json
    os.chdir(case_dir)
    sys.path[:0] = [HERE, PROJECT]

    import _build_env
    _build_env.configure_compiler()

    from models import load_case
    case = load_case(case_json)
    nsteps = int(round(case["t_max"] / case["dt"]))

    # The project's compiled Cpotential (conformal model) must not be picked up by mistake.
    import Cpotential
    if os.path.dirname(os.path.abspath(Cpotential.__file__)) != HERE:
        raise SystemExit(f"Cpotential was loaded from {Cpotential.__file__}, not from verification/. "
                         "Run build_extensions.py first.")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.show = lambda *args, **kwargs: None

    out = os.path.join(case_dir, "benchmarks_data", "point_0")
    os.makedirs(out, exist_ok=True)
    sys.modules["tqdm"] = tqdm_standin(nsteps)

    driver = case.get("driver", "run.py")          # e.g. "run_implicit.py"; must live in the project folder
    info = {"case": case, "driver": driver, "nsteps": nsteps, "status": "running"}
    t0 = time.time()
    try:
        runpy.run_path(os.path.join(PROJECT, driver), run_name="__main__")
        info["status"] = "ok"
    except BaseException as exc:          # record any failure (incl. warnings raised as errors)
        info["status"] = "failed"
        info["error"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        traceback.print_exc()
    info["elapsed_s"] = round(time.time() - t0, 2)
    info["time_loop"] = dict(LOOP_STATS)

    pdfs = sorted(glob.glob(os.path.join(out, "plots_new*.pdf")), key=step_of)
    for path in pdfs[:-1]:
        os.remove(path)
    with open(os.path.join(case_dir, "run_info.json"), "w", encoding="utf-8") as fh:
        json.dump(info, fh, indent=1)
    print(f"[run_case] {info['status']} after {info['elapsed_s']:.0f} s", flush=True)
    return 0 if info["status"] == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
