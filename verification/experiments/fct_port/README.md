# FCT in the C++ and CUDA codes: experimental port (11 December 2026)

**Since 12 December 2026 this flux-corrected transport is part of the current programs in
`human_redable/`, and the redesign (`fct = 1`, `fct_acoustic = 1`, `fct_exp_pre = 0.02`) is their
default fluid step** (`human_redable/README.md`, section Fluid step). There the keys have new
defaults; here they are as below. This folder stays as the record of the test, and its build is the
reference that `human_redable/validate.py` compares the FCT path of the current programs with.

The flux-corrected transport step of `../run_fct.py` and its redesign in `../run_fct2.py`, ported to
`field_fluid` (C++) and `field_fluid_cuda` (CUDA) as opt-in keys, to test the redesign on the
conformal benchmark (`cuda/runs/benchmark_g04_nZp80`). **Not part of the production codes:**
`cpp/src`, `cpp/bin`, `cuda/src` and `cuda/bin` are unchanged. The modified sources live here, and
`build_fct.ps1` builds them outside the project folder.

Results: `../fct_results/benchmark_g04_nZp80/` and docs/code_summary.pdf, Sec. "The redesign on the
conformal benchmark".

## Keys

| key | values | meaning |
|---|---|---|
| `fct` | 0 (default), 1 | Zalesak's limiter on the centred low-order step, as `run_fct.py` (needs `centred_fluxes = 1`) |
| `fct_acoustic` | 0 (default), c > 0 | acoustic (Rusanov) dissipation in the low-order step for the signal speed (\|v\| + c)/(1 + \|v\| c), given back with the antidiffusive flux; `run_fct2.py` uses c = 1 (needs `fct = 1`) |
| `fct_exp_pre` | 0 (default, off), δ > 0 | expansion cap: before the limiter, the advective part of the antidiffusive flux is multiplied by max(0, 1 − Δv/δ) on edges where the time-averaged v rises by Δv > 0; `run_fct2.py` uses δ = 0.02 (needs `fct = 1`) |

* plain FCT: `fct = 1`;
* the redesign of `run_fct2.py`: `fct = 1`, `fct_acoustic = 1`, `fct_exp_pre = 0.02`;
* the redesign without the cap: `fct = 1`, `fct_acoustic = 1`.

With `fct = 1` the programs print a line `EXPERIMENTAL flux-corrected transport: acoustic c = …,
expansion cap …`, and `run_info.json` records the three keys under `time_loop`.

## Files

| file | content |
|---|---|
| `cpp/simulation.hpp`, `cpp/simulation.cpp`, `cpp/main.cpp` | the C++ files changed for the test (full copies); the rest of `cpp/src` is used as it is |
| `cuda/gpu_simulation.cu`, `cuda/main.cpp` | the same for the CUDA code: three kernels after the step's third part (edge fluxes with cap, acoustic term and prelimiting; Zalesak ratios; update) |
| `cpp_fct.diff`, `cuda_fct.diff` | the changes against `cpp/src` and `cuda/src` of 11 December 2026 |
| `build_fct.ps1` | copies `cpp\src`, `cuda\src` and their build scripts to `-Out` (default `%TEMP%\ff_fct_build`), puts the files above in place and runs the projects' own build scripts there |
| `validate_m2.py` | check on the M2 hybrid of the verification set (below) |
| `bench_run.py` | one run on the conformal benchmark: lattice, scheme, η, extra keys (e.g. `eta_schedule=0.05:0`) |
| `bench_metrics.py` | the measures of a run (wall speed, rarefaction, shock, shell, bubble centre); its docstring defines them |
| `collect_benchmark.py` | writes `../fct_results/benchmark_g04_nZp80/{summary.csv, histories.csv, final_profiles.npz}` |

## Checks

* **Keys off:** both builds reproduce `cpp/bin/field_fluid.exe` and `cuda/bin/field_fluid_cuda.exe`
  bit for bit (M2 hybrid from the Python bubble, t = 20, every field of all 20 snapshots).
* **Against the Python drivers** (`validate_m2.py`, M2 hybrid, same bubble; largest relative
  difference of any field over the snapshots at t = 1, 5, 10, 20):

  | run | C++ | CUDA |
  |---|---|---|
  | low order (`run.py`, centred fluxes) | 9.3·10⁻¹³ | 8.3·10⁻¹² |
  | FCT (`run_fct.py`), δr = 0.02 | 5.0·10⁻¹³ | 4.2·10⁻¹¹ |
  | redesign (`run_fct2.py`), δr = 0.02 | 1.3·10⁻¹³ | 3.4·10⁻¹² |
  | FCT, δr = 0.01 | 2.0·10⁻¹² | 1.1·10⁻¹⁰ |
  | redesign, δr = 0.01 | 6.1·10⁻¹³ | 7.0·10⁻¹¹ |

  With every field this close, the Python runs' wall speeds and rarefaction indicators are
  reproduced: FCT loses the rarefaction at δr = 0.02, the redesign keeps it.
* **C++ against CUDA on the benchmark** (lattice xh, η = 2000 GeV, 60 snapshots): largest relative
  difference 3.6·10⁻⁹ (low order, redesign) and 3.7·10⁻⁷ (FCT); ξ_w equal to five digits.
* **Package build:** executables built afresh by `build_fct.ps1` reproduce a run of the test
  (`bench_run.py xq cuda_fct2 2000`, ξ_w = 0.70842) bit for bit, every field of its 60 snapshots.

## Reproducing

From the project root (PowerShell; Python with numpy, scipy, matplotlib):

```
powershell -ExecutionPolicy Bypass -File verification\experiments\fct_port\build_fct.ps1
python verification\experiments\fct_port\validate_m2.py --fct DIR --fct2 DIR --fct-dr2 DIR --fct2-dr2 DIR
python verification\experiments\fct_port\bench_run.py x1 cuda_fct2 2000
python verification\experiments\fct_port\bench_metrics.py x1/cuda_fct2_eta2000
python verification\experiments\fct_port\collect_benchmark.py
python docs\make_fct_figure.py --only benchmark
```

* `validate_m2.py` needs the Python runs of the M2 hybrid as `verification/verify.py` runs folders
  (its docstring gives the keys). The low order defaults to `verification/runs/verify_centred_fluxes`.
* `bench_run.py`: lattices `xe`, `xq`, `xh`, `x1`, `x2`, `x4` (dr = 8, 4, 2, 1, 0.5, 0.25 ·10⁻⁵ GeV⁻¹,
  dt = dr/10); schemes `cuda_lo`, `cuda_fct`, `cuda_fct2`, `cuda_fctac` (GPU) and `lo`, `fct`, `fct2`,
  `fctac` (C++, `--threads`). The default box is R = t_end = 0.15 GeV⁻¹. Run names are
  `<scheme>_eta<η>`, or `--name`. The η = 0 hybrid is run as
  `bench_run.py x1 cuda_fct2 1200 --name cuda_fct2_eta1200to0 --R 0.2 --tmax 0.2 eta_schedule=0.05:0`.
* Runs and snapshots go to `FF_FCT_WORK` (default `%TEMP%\ff_fct_bench`). Keep them out of the Google
  Drive folder: an x2 run writes 0.2–0.4 GB of snapshots, the whole test about 5.5 GB.
* Executables are taken from `FF_FCT_BUILD` (default `%TEMP%\ff_fct_build`, the default of
  `build_fct.ps1`).
* One GPU run uses the whole GPU: run them one after another.
