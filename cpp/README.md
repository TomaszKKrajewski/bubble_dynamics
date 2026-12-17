# field_fluid — C++ port of the field–fluid bubble simulation

> **Retired on 12 Dec 2026.** The current C++ program is `human_redable/bin/field_fluid.exe`, built from
> `human_redable/src` (`human_redable/README.md`). It does the same computation, gives bit-identical
> results and is about 30 % faster; the CUDA program now builds on it too. This folder is kept unchanged as
> the reference: `human_redable/validate.py` compares against `cpp/bin/field_fluid.exe`, and
> `--dump-functions` (used by `benchmark/potential_table.py` and `cuda/runs/eta_scan_nZp57/eos_reference.py`),
> `verification/experiments/fct_port` and the reports in `docs/` build on this code.

A C++17 rewrite of everything `run.py` executes: the scalar field coupled to a perfect fluid in
spherical symmetry (finite elements, high-order/low-order fluid schemes, end-of-step source
correction "fix B"; optionally the same correction for the fluxes, `centred_fluxes`), the conformal B−L potential with its tabulated thermal functions, the
polynomial benchmark potential of the verification suite, the primitive-variable solver, the
critical bubble (replacing CosmoTransitions) and the initial state. Model and lattice settings come
from a config file instead of `parameters.py` / `lattice.py`; snapshots are `.npz` files with the
same keys as `run.py` writes, so the Python analysis (`verification/analyze.py`) reads them
unchanged.

With the same initial field the C++ evolution reproduces `run.py` to rounding level, and it is 13×
(1 thread) to 60× (8 threads) faster on the production model; see *Validation* and *Performance*
below. A CUDA version that runs this code's time loop on an NVIDIA GPU (about 1000× faster than
`run.py` on the production model) is in `cuda/`; see `cuda/README.md`.

## Build

Windows (MSYS2 MinGW-w64 g++, statically linked, no DLLs needed):

```powershell
powershell -ExecutionPolicy Bypass -File cpp\build.ps1
```

Linux / macOS / MSYS2 shell: `cpp/build.sh`, `make -C cpp`, or CMake
(`cmake -S cpp -B cpp/build && cmake --build cpp/build`). Any C++17 compiler works; OpenMP is
optional (`OPENMP= ./build.sh`, `make OPENMP=`). The binary is `cpp/bin/field_fluid(.exe)`.
The code also builds with MSVC 2022 (`cl /std:c++17 /O2 /EHsc /openmp src\*.cpp`); g++ and MSVC
builds agree to ~1e-13. (`build.ps1`, `build.sh` and the MSVC command were tested; the Makefile and
CMakeLists.txt were not, as the development machine has neither make nor CMake.)

All builds use `-ffp-contract=off` (no fused multiply–adds) so that the floating-point operations
follow the Python/Cython order.

## Run

```text
field_fluid CONFIG [key=value ...]                        critical bubble + time evolution
field_fluid --bounce-only CONFIG [key=value ...]          critical bubble and initial state only
field_fluid --dump-functions CONFIG OUT.npz [key=value ...]   function tables (validation)
```

`key=value` arguments override the config file. Examples (from `cpp/`):

```powershell
bin\field_fluid.exe configs\conformal_BL.cfg                       # production model of run.py
bin\field_fluid.exe configs\polynomial_M2.cfg eta_over_Tc=0.18     # M2 hybrid, ~4 s
bin\field_fluid.exe configs\polynomial_M2.cfg model_preset=M1 eta_over_Tc=0.05 output_dir=output/M1_det
```

### Config keys

| key | default | meaning |
|---|---|---|
| `model` | — | `conformal_BL` (Cpotential.pyx) or `polynomial` (verification/Cpotential.pyx) |
| `gBL`, `nZp`, `MBL`, `numBosonDof`, `numFermionDof` | — | conformal model, as in `parameters.py` (`num_boson_dof = numBosonDof + nZp`) |
| `consistent_eos` | 0 | conformal model: 1 uses the true T derivatives of V_T (see below); 0 keeps those of `Cpotential.pyx` |
| `bosonic_table` | — | `thermal_functions/bosonic_interpolation_coefficients.npy` |
| `model_preset` | — | `M1` or `M2` of arXiv:2303.18216 (fills the next row and `Tc`, `Tn`) |
| `gamma`, `T0`, `delta`, `lambda`, `gstar` | preset | polynomial coefficients |
| `Tn` | — | nucleation temperature (GeV): bounce and initial T |
| `eta` or `eta_over_Tc` (+ `Tc`) | 0 | friction in GeV, or in units of `Tc` (`parameters.py`: `eta = 0.0 * Tc`) |
| `eta_schedule` | — | friction changed during the run: `t1:eta1, t2:eta2, ...` (GeV⁻¹ : GeV, separated by commas or blanks). η is the `eta` above until t1 and eta_i from step llround(t_i/dt) on; times must not decrease and must be ≤ t_max. A ramp is a staircase of many entries. Also in `field_fluid_cuda` (GPU and CPU backend); without the key the results do not change (see below) |
| `R`, `dr`, `dt` | — | lattice in GeV⁻¹; N = floor(R/dr + 1e-9) (as `verification/lattice.py`), r_j = j dr |
| `nsteps` / `t_max` | 100000 / — | number of steps, or the final time (`t_max` wins; `t_max=` unsets it) |
| `psteps` | 500 | snapshot interval |
| `last_snapshots` | 0 | also write a snapshot after each of the last K steps (e.g. 3: steps nsteps − 2, nsteps − 1, nsteps), for time derivatives or restarts; the results do not change |
| `centred_fluxes` | 0 | 1: average the low-order fluxes over the step as well (Heun fluid step), which removes a sound-wave instability (see below); 0 keeps the step of `run.py` |
| `output_dir` | `output` | folder for all output files |
| `run_info` | `<output_dir>/run_info.json` | run summary (status, timing, settings) |
| `initial_profile` | — | φ(r) from a `.npy` (one value per node, or (r, φ) rows) or a text file (1 or 2 columns) instead of the bounce |
| `threads` | all cores | OpenMP threads |
| `progress_every` | nsteps/10 | steps between progress lines |
| `vt_scan_max`, `vt_scan_points` | 20000, 10⁶ | scan for the broken minimum (as `bubble.py`; polynomial: exact) |
| `bounce_rtol`, `bounce_xtol`, `bounce_match_tol`, `bounce_tail` | 1e-10, 1e-14, 1e-6, `exponential` | bounce solver (see below) |
| `dump_phi_max`, `dump_n_phi`, `dump_T_min`, `dump_T_max`, `dump_n_T` | 2v_t or 20000, 41, Tn/2, 3Tn/2, 11 | grid of `--dump-functions` |

Relative input paths (`bosonic_table`, `initial_profile`) in a config file are relative to that
file; `output_dir` and command-line paths are relative to the working directory.

### Output (in `output_dir`)

* `profiles_step_new<k>.npz` every `psteps` steps, keys as in `run.py`: `r`, `xi`, `phi`,
  `phidot`, `psi`, `v`, `T`, `P`, `tau`, `Z`, `limiter1_m/0/p`, `limiter2_m/0/p` (all ones, since
  `run.py`'s limiter loop is disabled). As in `run.py`, `xi = r/((k-1) dt)` (time at the start of the
  last step) and `psi` is the field gradient at the half step. Uncompressed `.npz`
  (`numpy.load` reads it).
* `critical_bubble.npz` (`r`, `phi`) and `critical_plasma.npz` (`r`, `P`, `tau`, `Z`), as written by
  `bubble.py` and `initialization.py`.
* `bounce_profile.npz`: the bounce on the integrator's points (`R`, `Phi`, `dPhi`) and `vt`,
  `phi0`, `S3`, `rscale`, ... (when the bounce is computed).
* `run_info.json`: status (`ok`/`failed` and the error), steps, wall time, ms per step, all settings
  given, the fluid step (`time_loop.centred_fluxes`); on Windows also `power_throttling` (`off`, see
  Performance).

A run stops with status `failed` at the first non-finite value (`run.py` stops at the first
floating-point warning).

## Code map

| C++ | replaces |
|---|---|
| `src/config.*` | `parameters.py`, `lattice.py` (settings) |
| `src/lattice.*` | `lattice.py`, `matrices_field.py`, `matrices_high_order.py` |
| `src/thermal_functions.*` | `thermal_functions/Cbosonic_thermal_functions.pyx`, `bosonic_thermal_functions.py`, `bosonic_thermal_functions_jacobian.c` |
| `src/potential.*` | `Cpotential.pyx` (conformal B−L), `verification/Cpotential.pyx` (polynomial), `Cscaled.pyx` (GeV = 1) |
| `src/thermo.*` | `Cthermo.pyx` (equation of state, friction sources), `Csolver.pyx` (T, p, v from τ, Z, φ) |
| `src/evolution.*` | `Cevolution_functions.pyx`, `matrices_low_order_dynamically.py`, `Cflux_corrected_transport.pyx` (antidiffusive fluxes) |
| `src/bounce.*` | `bubble.py` with CosmoTransitions' `SingleFieldInstanton` |
| `src/simulation.*` | `initialization.py` and the time loop of `run.py` (with fix B and the optional centred fluxes) |
| `src/npy.*`, `src/io.*` | NumPy file input/output, JSON summaries |
| `src/diagnostics.*`, `src/main.cpp` | command line, function tables for validation |
| `src/power_throttling.*` | nothing; on Windows it asks to run at full speed when started in the background (see Performance) |

Each kernel follows its Cython original line by line: same loop ranges, boundary rows and
operation order, including quirks such as `phidot = 0` at node N−1 in the sources, `psi = 0` in the
low-order τ source at r = 0, and the Newton–Halley solver's stopping rules.

## Deliberate differences from the Python code

1. **Critical bubble.** Own shooting solver (Dormand–Prince 5(4), over/undershoot bisection in
   x = −log(1 − φ(0)/v_t) as in CosmoTransitions). It converges to ~1e-11: with tightened
   tolerances CosmoTransitions gives the same φ(0) and S3 to 10 digits, whereas its default
   tolerances (used by `bubble.py`) leave φ(0) off by ~5e-4 (M2: 197.293 vs 197.397; conformal:
   8403.03 vs 8403.82). Beyond the radius where the two bracketing shots separate (relative
   difference `bounce_match_tol`) the profile continues as the linearised tail φ ∝ e^{−m r}/r with
   m² = V''(0) (`bubble.py`: a tanh fit; `verification/bubble.py`: 0; `bounce_tail = zero` gives 0).
   To start from exactly the Python profile, save it to `.npy` and pass `initial_profile`.
2. **Unused computations are skipped.** `run.py` computes and prelimits antidiffusive fluxes and
   updates `tau`, `Z` in its "EXPERIMENTAL" block, but with the limiter loop disabled
   (`range(0)`) none of this enters the solution. The kernels are ported (`evolution.cpp`) but not
   called. A working flux correction was tested in Python on 11 Dec 2026 and not adopted
   (`../verification/README.md`, "Flux-corrected transport"). On the verification lattice it turns
   the M2 hybrid into a strong deflagration. At δr/2 (to t = 40) and δr/4 it keeps the hybrid and is
   more accurate in ξ_w and v_max than the low-order step on the same lattice. But it leaves a disturbance at the
   bubble centre (|v| up to 0.05) and oscillations in the shell that refinement does not remove. A
   redesigned step (`../verification/experiments/run_fct2.py`: acoustic dissipation in the low-order
   step and a cap on the correction where the flow expands steeply) keeps the hybrid on the
   verification lattice and reduces both by one to two orders of magnitude (small centre pulses and
   a terraced shell profile remain), keeping part of FCT's accuracy gain on the finer lattices.
   Neither is in `src/` or `bin/`. For a test on the conformal benchmark both were ported to this code
   and the CUDA code as opt-in keys (`fct`, `fct_acoustic`, `fct_exp_pre`) of an experimental build,
   `../verification/experiments/fct_port` (11 Dec 2026). With the keys off it reproduces `bin/` bit
   for bit.
3. **Outer node.** Node N is never evolved. In `run.py`, τ and Z there pick up uninitialised memory
   (`taudot_L[N]` is `np.ndarray` garbage); the C++ code keeps their initial values. No other value
   depends on them.
4. **No plots**; snapshots only (plot them with the Python tools).

## Equation of state of the conformal model (`consistent_eos`)

`Cpotential.pyx` writes the radiation term of the light species in `Vtherm` as
`-(nb π⁴/45 + nf 7π⁴/360) T⁴/(2π²)` (= −π²/90 g T⁴), but `dVTdT`, `d2VTdT2` and `d3VTdT3` take its
T derivatives without the factor 1/(2π²). Since p = −V_T and e = V_T − T ∂_T V_T, the enthalpy
of the light species is 2π² ≈ 19.7 times too large: in the symmetric phase e = 51.9 p instead of 3p,
and the plasma's sound speed dp/de is c_s = 0.139 (broken phase 0.113) instead of 1/√3. The same
functions also have Z′ terms that are not the T derivatives of V_T: the J_b2 coefficient of
`d2VTdT2` is 1/2 instead of 2 (and `d3VTdT3` is the derivative of that expression), and the J_b2 term
of `d2VTdphidT` lacks the factor dM²_Z′/dφ (that function also adds the φ-independent radiation
term). These enter only the Newton–Halley step of the T, p, v solver, not its root.

The ports reproduce `Cpotential.pyx` by default (`consistent_eos = 0`, bit-identical to before the
key existed). `consistent_eos = 1` uses the T derivatives of V_T as written: e = 3p and
c_s² = 1/3 for massless species, and the numerical T derivatives of the tables written by
`--dump-functions` agree with the formulas (relative to their largest value: 4·10⁻⁷ for ∂_T V_T,
1·10⁻⁶ for ∂²_T V_T). V_T and ∂_φ V_T, and with them the critical bubble, do not change.
The Python code has the same switch: `consistent_eos = True` in `parameters.py` (default `False`,
read by `Cpotential.pyx` when it is imported). `validation/compare_functions.py --consistent-eos`
and `compare_runs.py --consistent-eos` compare the two codes with it on. Write-up:
`docs/eos_consistency.pdf`.

## T derivatives at tiny φ

For φ > 0 the T derivatives of V_T multiply powers of M²_Z′ by the high-temperature expansions of
J_b2 and J_b3, which diverge as z = M²_Z′/T² → 0. Once M²_Z′ or z underflows this gives 0·∞ = NaN:

* at T = 2.2 TeV and g_BL = 0.4, ∂³_T V_T is NaN for φ ≲ 3·10⁻¹⁰⁰ GeV;
* ∂²_T V_T and ∂_φ∂_T V_T are NaN for φ ≲ 4·10⁻¹⁵⁹ GeV.

The plasma solver then returns T = NaN as soon as such a node leaves equilibrium. This stopped
slow-wall runs when their sound front reached the far tail of the initial bubble
(`cuda/runs/benchmark_g04_nZp80/README.md`).

Since 5 December 2026 the C++, CUDA and Cython potentials take the φ = 0 expressions for
z ≤ 10⁻¹⁰⁰ (`kZTiny`, `z_tiny`). The dropped terms are smaller than the result by z^{1/2} or less,
and every value that was finite before is bit-identical.

## Friction changed during the run (`eta_schedule`)

`eta_schedule = t1:eta1, t2:eta2, ...` (added 5 December 2026) makes η piecewise constant in time,
e.g. for a hysteresis test that starts from a detonation and raises η
(`cuda/runs/benchmark_g04_nZp80/hysteresis.py`).

* **When a switch takes effect.** Switch i acts from the step with index llround(t_i/dt), the step
  that starts at that time. The snapshot written at that step number still has the old η.
* **C++ loop.** It keeps one `Thermo` per switch.
* **GPU.** η is a kernel argument that the CUDA graph stores. So the GPU loop ends a segment at each
  switch and captures the graph again. The kernels are unchanged.

Checks (field_fluid_cuda; second benchmark, dr = 10⁻⁵, dt = 10⁻⁶):

| check | result |
|---|---|
| no key: η = 1000 GeV, 150 000 steps, against the stored run made before the option existed | bit-identical |
| `eta=0 eta_schedule=0:1100` against `eta=1100` (10 000 steps) | bit-identical |
| a switch to the same η at step 3123 (outside the 250-step graph grid) | bit-identical to no switch |
| 1000 → 1500 GeV at step 3123: CUDA graphs against `graph_steps=0` | bit-identical |
| a switch at step 5000: snapshots up to step 5000 against the run without it | bit-identical (later ones differ) |
| switches at steps 3123 and 4500: GPU against the CPU backend (N = 2000, 6000 steps) | ≤ 3·10⁻¹¹ relative, as without switches (≤ 1.3·10⁻¹⁰); one step later gives 2–4·10⁻⁴ |

## Sound-wave instability of the fluid step (`centred_fluxes`)

The fluid solution of `run.py` is the low-order (upwind) update of its FCT scheme, since the
antidiffusive part is switched off. It advances τ and Z with forward Euler, and its upwind diffusion
is proportional to |v|, so there is none in plasma at rest. Fix B evaluates the sources, ∂ᵣp
included, at the middle of the step, but the fluxes (τ + p)v and Zv stay at its start. For a sound
wave in plasma at rest this pairs a forward-Euler update of τ with a trapezoidal update of Z, which
amplifies the wave: |λ|² = 1 + (c_s δt κ)²/2 per step, with κ = sin(k δr)/δr. The fastest mode is
4 cells long and grows at

    σ = c_s² δt / (4 δr²) = c_s² (δt/δr) / (4 δr),

so at fixed δt/δr the rate rises as 1/δr. The growth stops when the flow it drives produces enough
upwind diffusion, at |v| ~ c_s² (δt/δr)/4. It shows up as:

* the grid-scale noise inside the bubble that starts at r = 0 (`docs/code_summary.pdf`, Findings):
  on the verification lattice (δr = 0.02, δt = 0.002) σ ≈ 0.42, eight e-foldings in a run to t = 20;
* noise ahead of the wall on fine lattices of the conformal model: σ ≈ 830 GeV on the production
  lattice (δr = 10⁻⁵ GeV⁻¹) and 6700 GeV at δr = 1.25·10⁻⁶ GeV⁻¹, where it reaches |v| ≈ 0.03 by
  t ≈ 0.003 GeV⁻¹ (`cuda/runs/growth_dense_nZp57/README.md`). On the production lattice the wall
  sweeps up the resting plasma ahead of it before the noise grows;
* cooling and inflow at the centre of a runaway (η = 0) bubble late in a run, on every lattice
  (T down to 0.96 Tₙ on the production lattice by t = 0.05 GeV⁻¹).

`centred_fluxes = 1` applies the end-of-step correction to the fluxes as well: the low-order fluxes
at t are replaced by fluxes with τ + p, Z and the advection matrix (velocity and upwind diffusion)
averaged over t and t + δt, the end values taken from the low-order solution at t + δt (the state
fix B uses). The fluid update becomes a Heun (second-order Runge–Kutta) step; the remaining growth,
c_s⁴ δt³/(8 δr⁴), has an e-folding time of 0.7 GeV⁻¹ on the production lattice. It costs one more
advection matrix per step: no measurable CPU time, 1–2% on the GPU. The default, `centred_fluxes = 0`,
is the original step, bit-identical to builds from before the key existed. The Python code has the
same switch: `centred_fluxes = True` in `parameters.py` (default `False`, read by `run.py`; for the
verification cases the case key `centred_fluxes`, e.g. `verification/verify.py --set
centred_fluxes=true`). `compare_runs.py --centred-fluxes` compares the two codes with it on.

Tests (29 November 2026):

| test | original step | `centred_fluxes = 1` |
|---|---|---|
| verification set (`verify_cpp.py --set centred_fluxes=1`, `noise_centred_fluxes.py`; results in `validation/runs/verify_centred_fluxes/`) | interior noise at t = 20 (rms of v − 6-cell mean in r < R_w/2): 9·10⁻⁴ to 1.3·10⁻², growing | 1.2·10⁻⁶ to 7·10⁻⁴ (20–700× lower), not growing; 5/5 pass, ξ_w within 2·10⁻⁴ of `expected.json` |
| plasma at rest at Tₙ with a small field bump (conformal, η = 0, GPU; δr = 10⁻⁵ to 1.25·10⁻⁶ GeV⁻¹) | grid-scale amplitude grows from 10⁻⁹–10⁻⁸ to 10⁻², at close to σ above | decays 16–43× during the test |
| GPU against the C++ code (4000 steps, conformal bubble, δr = 10⁻⁵ GeV⁻¹) | ≤ 8·10⁻¹¹ in v | ≤ 2·10⁻¹¹ in v |
| `run.py` against the C++ code (`compare_runs.py`, M2 hybrid, 3000 steps) | ≤ 5·10⁻¹³ | ≤ 2.3·10⁻¹³ |
| `run.py` with the switch off against `run.py` before the switch existed (M2 hybrid, 1000 steps) | bit-identical | — |

The conformal bubble runs with and without the switch are compared in
`cuda/runs/growth_dense_nZp57/README.md`.

## Validation

Scripts in `cpp/validation/` (Python with the project's Cython modules built):

| script | what it checks | result |
|---|---|---|
| `compare_functions.py` | V_T and 5 derivatives (495 points), J_b0..J_b3 (1205 points), T,p,v solver (1980 states, \|v\| ≤ 0.95) against the Cython modules (`--exe` checks another executable, e.g. the CUDA build) | M1, M2: bit-identical; conformal: ≤ 1.8e-15 (V_T and derivatives), ≤ 1.1e-13 (J_b), solver identical |
| `compare_runs.py` | full time evolution against `run.py` from the same initial φ, every 500 steps | M2: ≤ 8e-14 after 1000 steps (η = 0.4 T_c), ≤ 7e-12 after a full 10000-step run (hybrid, η = 0.18 T_c); conformal: see below |
| `verify_cpp.py` | verification set (`verification/expected.json`) with the full C++ pipeline, bounce included | 5/5 pass, ξ_w within 1e-4 of the Python values |
| `compare_benchmarks.py` | whole benchmark set (5 verification cases and the production model, 10000 steps each) against `run.py`: same initial field, rounding floor (φ₀ + 1 ulp, MSVC build), build without OpenMP, 1–20 threads, own bounce; with the CUDA build (`cuda/`) also the GPU runs, an MSVC build with `pow(x, -1)` → `1/x`, and GPU block sizes; results in `runs/compare/summary.json` | identical to rounding (≤ 6e-10; production 1.2e-7 in v, Z, φ̇), no larger than the rounding floor; threads bit-identical; CUDA: see `cuda/README.md`; report: `docs/cpp_comparison.pdf` |
| `first_differences.py` | finite-element matrices and the first 20 steps, bit by bit | first differences: last bit of r^n (MinGW vs MSVC-runtime `pow`) in the matrices |

The bounce was checked against CosmoTransitions run with tight tolerances (`xtol = phitol = 1e-11`):
φ(0) and S3 agree to ~1e-11 (M2: φ(0) = 197.397346311, S3/T = 142.18300; M1: 156.305651232,
142.42730). The virial ratio ∫r²ΔV / ∫r²φ'²/2 comes out as −1/3 to 8 digits.

**Production model** (conformal B−L, N = 10000, η = 0; `compare_runs.py --model conformal
--steps 1000`, run in a scratch folder with the project's own `run.py`): after 1000 steps φ, T, p
and τ agree to ≤ 9e-14. The fluid velocity and momentum (the plasma barely moves: |v| ≤ 2e-8) and
φ̇ (zero at the start, since the critical bubble starts at rest) differ by up to 2.5e-8 relative to
their maxima. This is the rounding floor of this setup, not a porting error: two builds of the C++
code that differ only in their math library (g++/MinGW vs MSVC) differ by the same 2.5e-8 in v, Z
and φ̇. So does a C++ run whose initial φ is changed by one part in 1e15. One-ulp differences
in `pow`, `log`, `asinh` are amplified by cancellations, e.g. in the Z source the pressure
gradient nearly cancels the field force.

## Performance

Time per step on an Intel i7-12700H (6 performance + 8 efficiency cores, 20 threads), g++ 15.2:

| case | Python `run.py` | C++ 1 thread | C++ 8 threads | C++ 20 threads |
|---|---|---|---|---|
| production (conformal B−L, N = 10000) | 370 ms | 28 ms (13×) | 6.1 ms (61×) | 6.9 ms (54×) |
| verification M2 (N = 1150) | 10–11 ms | 0.35 ms (30×) | 0.35 ms | 0.35 ms |

These rates are for the first 10 000 steps. The work per step grows as the bubble expands (a node
inside the bubble costs about 2.5 times as much as one outside): a full production run (100 000
steps) took 16.6 min on 8 threads, 6.0 ms per step over the first 10 000 steps and 14.6 ms over the
last (13.2 min with an MSVC build on 20 threads), against an estimated 10–17 h for `run.py`. It
agrees with the CUDA version (`cuda/`, 63 s on a laptop GPU) to the reproducibility floor; see
`cuda/README.md` and `docs/cpp_comparison.pdf`, Sec. 6.7. The verification set
takes ~7 s (5 cases side by side) instead of ~5 minutes per case. The bounce takes 0.04 s
(polynomial) to 0.25 s (conformal, including the 10⁶-point scan for v_t). Most of the time goes
into the T, p, v solver (four calls per step), which OpenMP spreads over the nodes; lattices with
N ≤ 2048 run serially, since threads do not pay off there. Results are bit-identical for any
number of threads.

**Windows power throttling.** Windows 11 slows down programs that it rates as background work
(efficiency cores, low clock). It rates a program by the window it belongs to: full speed while
that window is in focus, background once it is minimized or covered. A production run started by
a background process while the machine was not in use took 30 instead of 6 ms per step on 8
threads (its 8 threads used 2.7 cores). `field_fluid` therefore asks Windows at startup to run it
at full speed wherever it was started from (`src/power_throttling.cpp`); the log then shows
`Windows power throttling: off`, and `run_info.json` has `"power_throttling": "off"`. The full-run
times above were measured with throttling switched off in the same way, by the script that started
the runs.
