# field_fluid_cuda — the field–fluid time loop on an NVIDIA GPU

> **Retired on 12 Dec 2026.** The current CUDA program is `human_redable/bin/field_fluid_cuda.exe`, built by
> `human_redable/build_cuda.ps1` from `human_redable/cuda` and the lean C++ code in `human_redable/src`
> (`human_redable/README.md`). It runs the same kernels and gives bit-identical results, without
> `--bounce-only`, `--dump-functions(-host)`, `bounce_profile.npz` and `model_preset`. The code in this
> folder and `cuda/bin/field_fluid_cuda.exe` are kept unchanged as the reference:
> `human_redable/validate.py` compares against that executable, and the scripts in `validation/` still
> call it. The scan scripts in `runs/` call the new program since 12 Dec 2026, except
> `eta_scan_nZp57/eos_reference.py`, which needs `--dump-functions` of `cpp/`. The sections How it works
> and Floating point below also describe the new program's kernels.

A CUDA version of the C++ port in `cpp/`. Everything except the time loop is the C++ port's own
code (`cpp/src`, compiled into the same executable by the host compiler): configuration, lattice and
finite-element matrices, critical bubble, initial state, output. The time loop of `run.py` (high- and
low-order fluid step, field update, end-of-step source correction "fix B", optionally centred
fluxes) runs on the GPU, with one
thread per lattice node and three kernels per time step. Configuration files, command line,
snapshots (`profiles_step_new<k>.npz`) and `run_info.json` are those of `field_fluid`.

Results (details in `docs/cpp_comparison.pdf`, Secs. 4 and 6):

* **Same arithmetic as the C++ port.** On the five verification benchmarks the GPU run is
  bit-for-bit identical (all arrays, all snapshots, 10 000 steps) to the MSVC build of `cpp/` with
  the factor `pow(1 + dt eta gamma/2, -1)` written as `1 / (...)`. That is the only difference: the
  GPU evaluates integer powers correctly rounded, the host C library's `pow(x, -1)` is off by one ulp
  for ~0.05% of its arguments.
* **Agreement with `run.py` and the C++ port** at the reproducibility floor, as close as the MSVC
  build of the C++ code: largest relative differences 1e-10 – 3e-9 on the verification cases and
  1e-7 on the production model after 10 000 steps; wall velocities to 3e-16, same solution types.
* **Independent of the launch configuration**: 32–256 threads per block, with or without CUDA
  graphs, give bit-identical results (no reductions; one thread writes one node).

Time per step over the 10 000 steps of the benchmark runs, on an NVIDIA GeForce RTX 3080 Ti Laptop
GPU (double precision at 1/64 of the single-precision rate), from the same initial field:

| benchmark | `run.py` | C++ (g++) | C++ fastest CPU run | CUDA |
|---|---|---|---|---|
| production, N = 10 000 | 367 ms | 25.7 ms (1 thread) | 4.6 ms (MSVC, 20 threads) | **0.36 ms** |
| verification, N = 1150 | 15 ms | 0.35 ms (serial) | — | **0.049 ms** |

The work per step grows as the bubble expands, on the GPU and the CPU alike (for the C++ builds a
node inside the bubble costs about 2.5 times as much as one outside). The full production run of
100 000 steps took 63 s on this GPU (3.5 s for the first 10 000 steps, 8.1 s for the last),
16.6 min with the g++ build of `cpp/` on 8 threads and 13.2 min with the MSVC build on 20 threads
(16 and 13 times longer); `run.py` would need 10–17 h.

## Full production run

`runs/production_100k/` holds the full production run: `conformal_BL.cfg`, 100 000 steps, from the
initial field of `run.py` (`phi_initial.npy`, as in the benchmark runs). It contains 200 snapshots
(246 MB), `run_info.json`, `log.txt`, and `analysis.json` and `production_100k.png`/`.pdf` from
`validation/analyze_production.py`.

* All values are finite. The first 10 000 steps are bit-identical to the 10 000-step benchmark run,
  and a repeat run ends in the bit-identical state.
* The wall runs away (no friction, η = 0). At t = 0.1 GeV⁻¹ it is at r = 0.085 GeV⁻¹ (85% of the
  lattice) with ξ_w = 0.999 and γ_w = 23. Its width shrinks as 1/γ_w, to 20 grid points.
* The plasma hardly moves: |v| ≤ 4.2·10⁻⁵ and T/T_n − 1 ≤ 3.7·10⁻⁴.

**Cross-check with the C++ code** (`runs/production_100k_crosscheck/`, report Sec. 6.7). The same
run was made with the g++ build of `cpp/` on 8 threads, the MSVC build on 20 threads, and on the GPU
from φ₀ moved up by one ulp at every node (the reproducibility floor), and compared snapshot by
snapshot with `validation/compare_production_runs.py`:

* All runs are finite; the first 10 000 steps of both C++ runs are bit-identical to their
  10 000-step benchmark runs.
* At the end the wall position, ξ_w = 0.99903774, γ_w = 22.8005 and T_max agree between all four
  runs to 2·10⁻¹⁵, 3·10⁻¹⁴, 1.4·10⁻¹¹ and 3.5·10⁻¹², the wall width exactly.
* Pointwise the runs agree as in the benchmark runs (≤ 9·10⁻⁸) until step 45 500. Then grid-scale
  noise at the centre of the bubble (r < 0.005 GeV⁻¹) amplifies rounding differences in v and Z to
  1.2·10⁻⁵ of max|v| at the end; the two C++ builds, and two GPU runs one ulp apart, differ there by
  as much. Outside the centre CUDA agrees with the MSVC build to 1.1·10⁻⁹ (as closely as the two GPU
  runs, 1.4·10⁻⁹; both executables set the run up with the same MSVC-compiled host code), and the
  g++ build differs from both by up to 1.7·10⁻⁷, just behind the wall.
* Times: GPU 63 s; g++, 8 threads: 16.6 min; MSVC, 20 threads: 13.2 min (Intel i7-12700H).
  Started by a background process while the machine was not in use, the g++ build was throttled by
  Windows to 30 instead of 6 ms per step; the two C++ runs were made with power throttling switched
  off for their process. Both programs now switch it off themselves (`cpp/README.md`, Performance).

The folder keeps, for each of the three runs (`cpp_gxx/`, `cpp_msvc/`, `cuda_ulp/`), `log.txt`,
`run_info.json`, `analysis.json` and every 20th snapshot (every 10 000 steps); `cross_check.json`,
the comparison, was made from all 200 snapshots of each run (the kept ones reproduce it at their
steps); `cpu_clock.csv` has the CPU clock every 10 s during the C++ runs.

From the project folder (paths on the command line are relative to the working folder, paths in a
configuration file to that file's folder):

```powershell
cuda\bin\field_fluid_cuda.exe cpp\configs\conformal_BL.cfg output_dir=cuda\runs\production_100k run_info=cuda\runs\production_100k\run_info.json initial_profile=cuda\runs\production_100k\phi_initial.npy
```

```powershell
python cuda\validation\analyze_production.py cuda\runs\production_100k --reference cpp\validation\runs\compare\production\cuda\benchmarks_data\point_1
```

The cross-check (each C++ run takes 13–17 min; the commands of `docs/cpp_comparison.pdf`, App. A,
also write each program's output to `log.txt`, from which the time per 10 000 steps is read):

```powershell
python cuda\validation\compare_production_runs.py --out cuda\runs\production_100k_crosscheck\cross_check.json --run cuda=cuda\runs\production_100k --run gxx=DIR_GXX --run msvc=DIR_MSVC --run cuda_ulp=DIR_ULP
```

## Requirements

* An NVIDIA GPU with double precision and a driver that supports the toolkit (tested: GeForce
  RTX 3080 Ti Laptop GPU, compute capability 8.6, driver 610.62).
* The CUDA toolkit with `nvcc` (tested: 13.5).
* A host C++17 compiler that `nvcc` supports: MSVC 2022 on Windows (tested: 19.44, Build Tools
  17.14), g++ on Linux.

## Build

Windows (finds `nvcc` via `PATH`/`CUDA_PATH` and MSVC via `vswhere`):

```powershell
powershell -ExecutionPolicy Bypass -File cuda\build.ps1
```

Options: `-Arch sm_86` (or `all-major`; default `native`, the GPU(s) of the build machine),
`-NoOpenMP` (OpenMP is only used by `backend=cpu`), `-VcVars <path to vcvars64.bat>`.
Linux: `cuda/build.sh` (`ARCH=sm_80 OPENMP= ./build.sh`) or CMake
(`cmake -S cuda -B cuda/build && cmake --build cuda/build`); neither was tested (the development
machine runs Windows and has no CMake). The binary is `cuda/bin/field_fluid_cuda(.exe)`.

Flags: `--fmad=false` (no fused multiply–adds on the GPU) and `/fp:precise` or
`-ffp-contract=off` on the host, as for the C++ port, so that the operations follow the Python/Cython
order.

## Run

```text
field_fluid_cuda CONFIG [key=value ...]                         critical bubble + time evolution
field_fluid_cuda --bounce-only CONFIG [key=value ...]           critical bubble and initial state only
field_fluid_cuda --dump-functions CONFIG OUT.npz [key=value ...]       function tables, on the GPU
field_fluid_cuda --dump-functions-host CONFIG OUT.npz [key=value ...]  the same, C++ code on the CPU
field_fluid_cuda --device-info [device=K]
```

All keys of `field_fluid` (see `cpp/README.md`) work, with the same configuration files, including
`consistent_eos` (equation of state of the conformal model; see *Equation of state of the conformal
model* in `cpp/README.md`), `centred_fluxes` (Heun fluid step, which removes a sound-wave
instability; see *Sound-wave instability of the fluid step* there) and `eta_schedule` (η changed
during the run; the CUDA graph is captured again after each change, see *Friction changed during
the run* there), e.g. (from the project folder):

```powershell
cuda\bin\field_fluid_cuda.exe cpp\configs\conformal_BL.cfg                    # production model
cuda\bin\field_fluid_cuda.exe cpp\configs\polynomial_M2.cfg eta_over_Tc=0.18  # M2 hybrid, ~0.6 s
```

Additional keys:

| key | default | meaning |
|---|---|---|
| `backend` | `gpu` | `cpu`: run the C++ time loop of `cpp/src` instead (`threads` = OpenMP threads) |
| `device` | 0 | CUDA device index |
| `block_size` | 32 | threads per block (multiple of 32); small blocks spread the FP64 work over all multiprocessors |
| `graph_steps` | 250 | time steps recorded per CUDA graph (0: launch every kernel separately) |

`run_info.json` has an extra object `gpu` (device name, compute capability, block size, and
`kernel_ms_per_step`, the GPU time of the kernels alone).

## How it works

`src/gpu_simulation.cu`. A kernel boundary is needed only where a node needs a value that a
neighbouring node gets from the expensive T, p, v solver, so the C++ step is regrouped into three
kernels:

| kernel | threads | per node | solver calls |
|---|---|---|---|
| 1 | 2(N+1) | low-order T, p, v at t; high-order ψ, q, fluxes, τ̇, Ż, half step, T, p, v at t+dt/2, new φ̇, ψ at t+dt/2, φ at t+dt | 1 + 1 |
| 2 | N+1 | low-order q, fluxes, up-winded advection row, sources, τ̇, Ż, τ and Z at t+dt; T, p, v there and their averages (fix B); with `centred_fluxes` also the advection row times the fluxes and the fluxes averaged over the step | 1 |
| 3 | N+1 | q of the averaged pressure, corrected sources (with `centred_fluxes` also corrected fluxes: advection row of the averaged v times the averaged fluxes), τ and Z, T, p, v at t+dt; new state; non-finite check | 1 |

Values a node needs from its neighbours besides these (fluxes, half-step field, matrix rows) are
recomputed by its thread with the same expressions, which reproduces the C++ arrays exactly.
Quantities the C++ loop computes but never uses (second high-order τ̇, Ż; low-order φ, φ̇ updates
that are overwritten; ∂ᵣp of the final pressure) are skipped. Node N is never evolved, as in the
C++ code.

* Every 500 steps (`psteps`) the state is copied to page-locked memory and the CPU writes the
  snapshot while the GPU computes the next segment.
* 250 steps (750 kernels) are recorded once as a CUDA graph and replayed (14% faster on the small
  verification lattice, 2% on the production lattice).
* Kernel 3 records the first non-finite τ, Z, φ, φ̇, T or v (step, field, node) with an atomic
  minimum; the run stops with the C++ code's message and writes no snapshot past the failing step.

## Floating point

`src/device_physics.cuh` holds the potential (polynomial and conformal B−L), the thermal functions
J_b0..J_b3, the friction sources and the primitive-variable solver, written as in `cpp/src` with the
same operation order. Constants that the C++ code computes with the host's math library (π², π⁴,
powers of g_BL, the renormalisation-scale logarithm, the high-temperature expansion constants)
are computed on the host by the same expressions (`src/gpu_model.cpp`) and passed in.

* +, −, ×, / and √ are correctly rounded on both sides.
* `pow` with an integer exponent (`pow(x, -1)` in the φ̇ update, x⁰…x⁸ in the J_b tables,
  squares and cubes in V_T) is evaluated **correctly rounded** (`ipow`: x² and 1/x with one
  rounding, higher powers as exact double-double products). CUDA's `pow` is accurate to 2 ulp and
  returns a different value than MSVC's for 11–25% of the arguments; `ipow` agrees with MSVC's `pow`
  for 99.96%.
* `log`, `exp`, `asinh` and fractional powers come from the CUDA math library (a few ulp). Only the
  conformal model uses them in the time step; there the GPU values of J_b and ∂_φV_T differ from the
  host's in the last bits, and the runs agree with the CPU builds at the rounding floor.

## Validation

| script | what it does |
|---|---|
| `cpp/validation/compare_benchmarks.py` | phases `cuda` (CUDA and the MSVC build with `1/x` on the benchmark set) and `gpu` (block sizes 32–256, with and without graphs; bit-identity) in addition to the C++ phases; writes `runs/compare/summary.json` |
| `cuda/validation/build_msvc_reference.py` | builds `msvc_build/field_fluid_msvc.exe` (cpp/src as is) and `field_fluid_msvc_recip.exe` (`pow(x, -1)` → `1/x`) with MSVC |
| `cuda/validation/compare_device_functions.py` | V_T and its derivatives, J_b, the T, p, v solver: GPU vs host (MSVC) vs g++ build vs Cython; writes `runs/compare/device_functions.json` |
| `cpp/validation/compare_functions.py --exe cuda/bin/field_fluid_cuda.exe` | the GPU's function tables against the Cython code |
| `cuda/validation/analyze_production.py` | a production run: finiteness, bit-identity with a shorter run (`--reference`), wall position, velocity, Lorentz factor and width, fluid extremes, time per 10 000 steps; writes `analysis.json` and a figure into the run folder |
| `cuda/validation/compare_production_runs.py` | several runs of the same case (e.g. CUDA and the C++ builds), snapshot by snapshot: largest relative difference of every field, bit-identical fraction, wall positions, where the differences are at the end, time per 10 000 steps; writes one JSON file |

`docs/make_cpp_comparison.py` turns the results into the tables and figures of
`docs/cpp_comparison.tex`.

`centred_fluxes` (29 November 2026; conformal bubble, η = 2000 GeV, δr = 10⁻⁵ GeV⁻¹, 4000 steps):
with the switch off, the GPU build is bit-identical to the build before the switch existed; with it
on, GPU and C++ runs differ by at most 2·10⁻¹¹ (relative, in v), no more than with it off
(8·10⁻¹¹). The kernels take 1–2% longer with it on.

## Files

| file | contents |
|---|---|
| `src/gpu_simulation.cu`, `.hpp` | kernels, time loop, snapshot output, device function tables |
| `src/device_physics.cuh` | device potential, thermal functions, sources, T, p, v solver, `ipow` |
| `src/gpu_model.cpp`, `.hpp` | model constants for the GPU, computed on the host as in `cpp/src` |
| `src/main.cpp` | command line (as `cpp/src/main.cpp`, plus the GPU options and modes) |
| `build.ps1`, `build.sh`, `CMakeLists.txt` | builds (`build.ps1` tested; the others not) |
| `validation/` | the validation and analysis scripts above; `msvc_build/` holds the MSVC reference builds |
| `runs/production_100k/` | the full production run (see above) |
| `runs/production_100k_crosscheck/` | the same run with both C++ builds and from φ₀ + 1 ulp, and the comparison (see above) |
