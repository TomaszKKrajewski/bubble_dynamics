"""One run of the FCT test on the conformal benchmark (cuda/runs/benchmark_g04_nZp80: M_BL = 10 TeV, g_BL = 0.4,
n_Z' = 80, consistent EoS, centred fluxes) with the experimental executables of build_fct.ps1.

  python verification/experiments/fct_port/bench_run.py LATTICE CONFIG ETA [--name NAME] [--R 0.15] [--tmax 0.15]
         [--threads 6] [key=value ...]
LATTICE  xe (dr 8e-5, dt 8e-6), xq (4e-5, 4e-6), xh (2e-5, 2e-6), x1 (1e-5, 1e-6: the scan lattice), x2 (5e-6, 5e-7), x4 (2.5e-6, 2.5e-7)
CONFIG   cuda_lo, cuda_fct, cuda_fct2, cuda_fctac (GPU build), lo, fct, fct2, fctac (C++ build):
         lo = low order (with the fct keys off the builds are cpp/bin and cuda/bin bit for bit),
         fct = fct=1 (Zalesak's limiter on the centred step, as run_fct.py),
         fct2 = fct=1 fct_acoustic=1 fct_exp_pre=0.02 (the redesign, as run_fct2.py),
         fctac = fct=1 fct_acoustic=1 (the redesign without the expansion cap)
key=value further settings, e.g. eta_schedule=0.05:0 (the eta = 0 hybrid of the benchmark's hysteresis runs:
         ETA = 1200 with --R 0.2 --tmax 0.2)
Snapshots every 2.5e-3 GeV^-1 go to <work>/runs/<LATTICE>/<NAME> and are kept (bench_metrics.py reads them);
the analysis of cuda/runs/benchmark_g04_nZp80/bench.py writes result.json, track.json, final.npz and
profiles.npz to <work>/results/<LATTICE>/<NAME>. <work> is FF_FCT_WORK (default %TEMP%/ff_fct_bench), the
executables are in FF_FCT_BUILD (default %TEMP%/ff_fct_build).
"""
import argparse
import json
import os
import subprocess
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
sys.path.insert(0, os.path.join(PROJECT, "cuda", "runs", "benchmark_g04_nZp80"))
import bench  # noqa: E402

BUILD = os.environ.get("FF_FCT_BUILD", os.path.join(tempfile.gettempdir(), "ff_fct_build"))
WORK = os.environ.get("FF_FCT_WORK", os.path.join(tempfile.gettempdir(), "ff_fct_bench"))
CPP = os.path.join(BUILD, "cpp", "bin", "field_fluid.exe")
CUDA = os.path.join(BUILD, "cuda", "bin", "field_fluid_cuda.exe")
LAT = {"xe": (8e-5, 8e-6), "xq": (4e-5, 4e-6), "xh": (2e-5, 2e-6), "x1": (1e-5, 1e-6), "x2": (5e-6, 5e-7), "x4": (2.5e-6, 2.5e-7)}
RED = {"fct": 1, "fct_acoustic": 1, "fct_exp_pre": 0.02}
AC = {"fct": 1, "fct_acoustic": 1}   # the redesign without the expansion cap
CONF = {"lo": {}, "fct": {"fct": 1}, "fct2": RED, "fctac": AC,
        "cuda_lo": {}, "cuda_fct": {"fct": 1}, "cuda_fct2": RED, "cuda_fctac": AC}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("lattice", choices=sorted(LAT))
    ap.add_argument("config", choices=sorted(CONF))
    ap.add_argument("eta", type=float, help="friction (GeV) from the start")
    ap.add_argument("--threads", type=int, default=6, help="OpenMP threads of the C++ build")
    ap.add_argument("--name", help="run name (default <config>_eta<eta>)")
    ap.add_argument("--R", type=float, default=0.15)
    ap.add_argument("--tmax", type=float, default=0.15)
    ap.add_argument("extra", nargs="*", help="further key=value settings")
    a = ap.parse_args()
    dr, dt = LAT[a.lattice]
    psteps = int(round(2.5e-3 / dt))
    name = a.name or f"{a.config}_eta{a.eta:g}"
    work = os.path.join(WORK, "runs", a.lattice, name)
    out = os.path.join(WORK, "results", a.lattice, name)
    os.makedirs(work, exist_ok=True)
    os.makedirs(out, exist_ok=True)
    exe = CUDA if a.config.startswith("cuda") else CPP
    cmd = [exe, bench.CFG, f"eta={a.eta:g}", f"output_dir={work}", f"run_info={os.path.join(out, 'run_info.json')}",
           "progress_every=10000", f"R={a.R:g}", f"dr={dr:g}", f"dt={dt:g}", f"t_max={a.tmax:g}", f"psteps={psteps}"]
    if exe == CPP:
        cmd.append(f"threads={a.threads}")
    cmd += [f"{k}={v}" for k, v in CONF[a.config].items()] + list(a.extra)
    t0 = time.time()
    with open(os.path.join(out, "log.txt"), "w", encoding="utf-8") as log:
        log.write(" ".join(cmd) + "\n\n")
        log.flush()
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT).returncode
    wall = time.time() - t0
    res = bench.analyse(work, out, a.eta, keep_snapshots=True) or {"eta": a.eta, "type": "failed (no snapshot)"}
    res.update(wall_s=wall, rc=rc, config=a.config, lattice=a.lattice, extra=list(a.extra))
    with open(os.path.join(out, "result.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(f"{a.lattice} {name:24s}: rc {rc}, {res.get('type', '?')}, xi_w={res.get('xi_w', float('nan')):.5f} "
          f"v_w(end)={res.get('v_w_end', float('nan')):.5f} drift={res.get('drift_last20', float('nan')):+.1e} "
          f"[{wall:.0f} s, {res.get('ms_per_step') or float('nan'):.2f} ms/step]", flush=True)


if __name__ == "__main__":
    main()
