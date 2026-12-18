# field_fluid and field_fluid_cuda, lean version

The scalar field and the plasma of `run.py` in spherical symmetry: the critical bubble at Tn, in plasma
at rest, grows into an expanding wall with its shock and rarefaction waves. This folder holds the two
programs that run it, rewritten to be read:

- `field_fluid` (`src/`), which replaces the C++ port in `cpp/`;
- `field_fluid_cuda` (`cuda/` together with `src/`), which replaces the CUDA program in `cuda/` and runs
  the time loop on an NVIDIA GPU.

`cpp/` and `cuda/` are retired. They are kept unchanged, as the reference.

|                   | `cpp/src` | `src` | `cuda/src` | `cuda` |
|-------------------|----------:|------:|-----------:|-------:|
| files             |        25 |    21 |          6 |      6 |
| lines             |      2731 |  2226 |       1782 |   1491 |
| lines of code (no blank or comment lines) | 2241 | 1709 | 1498 | 1191 |

`cpp/src` and `cuda/src` are the retired code; `src` and `cuda` are the folders here. Each CUDA program is
built from its two folders, without the CPU program's `main.cpp`. `src` and `cuda` include the
flux-corrected transport and the L-stable source step, which the retired code does not have. Since the
code review of 15 Dec 2026 (`verification/experiments/code_review`) the formulas of a node that both
programs use are written once, in `src/step_formulas.hpp`, which g++, MSVC and nvcc all compile;
`field_fluid_cuda` takes the model's constants from the potential of `src` (`Potential::constants`), and
the steps of `main()` that both programs take are written once (`Run` in `src/run.hpp`).

**Fluid step.** Since 12 Dec 2026 both programs default to flux-corrected transport with the redesign
of `verification/experiments/run_fct2.py`, which `cpp/` and `cuda/` do not have (`fct = 1`; section
Fluid step below). Since 13 Dec 2026 it includes an admissibility limiter (`fct_admissible = 0.5`),
and since 14 Dec 2026 an L-stable step for the field's source (`implicit_source = 1`). With `fct = 0`
they run the upwind step and the source step of `run.py`, as before.

With `fct = 0` each program does the same floating-point operations in the same order as the one it
replaces. Built with the same compilers and flags, the two give **bit-identical** results (`validate.py`
checks this on nine cases). With `fct = 1`, `fct_admissible = 0` and `implicit_source = 0` the results
are bit-identical to those of the experimental port in `verification/experiments/fct_port`, on which the
redesign was tested; with the limiter on (and `implicit_source = 0`), to those of its prototype in
`verification/experiments/fct_admissible`. `field_fluid` also takes about 30 % less time per step than
`cpp/`: it leaves out the work whose results `cpp/` (like `run.py`) computes and never uses. The GPU
kernels are those of `cuda/`, plus the four of the flux-corrected transport: three from the port and
one for the admissibility limiter.

## Build

    powershell -ExecutionPolicy Bypass -File human_redable\build.ps1

builds `human_redable\bin\field_fluid.exe` with MSYS2's MinGW-w64 g++ and the flags of `cpp\build.ps1`:
`-std=c++17 -O3 -ffp-contract=off -fopenmp -static`. `-Compiler <path to g++.exe>` picks another g++.
Elsewhere: `g++ -std=c++17 -O3 -ffp-contract=off -fopenmp src/*.cpp -o field_fluid`.

    powershell -ExecutionPolicy Bypass -File human_redable\build_cuda.ps1

builds `human_redable\bin\field_fluid_cuda.exe` with nvcc and the MSVC host compiler, which it finds with
`vswhere`. It uses the flags of `cuda\build.ps1`: `-std=c++17 -O3 --fmad=false -arch=native`, and for the
host code `/O2 /fp:precise /EHsc /W3 /openmp`. Options:

- `-Arch sm_86` (or `all-major`) builds for other GPUs;
- `-VcVars <path to vcvars64.bat>` names the MSVC installation.

nvcc's intermediate files go to the system's temporary folder. Requirements:

- an NVIDIA GPU with double precision;
- the CUDA toolkit (tested: 13.5);
- Visual Studio 2022 or its Build Tools with the C++ workload.

On Linux (not tested), with g++ as the host compiler:
`nvcc -std=c++17 -O3 --fmad=false -arch=native -Xcompiler -fopenmp,-ffp-contract=off -Isrc cuda/*.cu cuda/*.cpp $(ls src/*.cpp | grep -v main.cpp) -o field_fluid_cuda`.

Keep `-ffp-contract=off`, `/fp:precise` and `--fmad=false`: fused multiply-adds change the last bits of
every result.

The code keeps `std::pow(x, 2)` and `std::pow(x, -1)` wherever `cpp/` has them, rather than `x * x` and
`1 / x`. g++ compiles them into the product and the division anyway. MSVC instead calls its library's
`pow`, which differs from them in the last bit for about 0.04 % of arguments (about 80 of the first
200 000 lattice radii). Written as products, the code would give results different from `cpp/` and
`cuda/` when built with MSVC, as the host part of `field_fluid_cuda` is.

## Run

    human_redable\bin\field_fluid.exe human_redable\configs\conformal_BL.cfg nsteps=20000 output_dir=D:\runs\test

`configs/` has the production model (`conformal_BL.cfg`) and the polynomial benchmarks M1 and M2 of
arXiv:2303.18216 (`polynomial_M1.cfg`, `polynomial_M2.cfg`). A config file has `key = value` lines (`#`
starts a comment); `key=value` arguments override it and `key=` unsets a key. Input files named in the
file are relative to its folder, those on the command line to the working directory. A key nothing
reads (misspelt, or not used by the model) is reported on stderr.

| key | meaning | default |
|-----|---------|---------|
| `model` | `conformal_BL` (Cpotential.pyx) or `polynomial` (verification/Cpotential.pyx) | |
| `gBL`, `nZp`, `MBL`, `numBosonDof`, `numFermionDof` | conformal B-L model: coupling, Z' degrees of freedom (an integer), M_BL (GeV), the other light bosons and fermions | |
| `thermal_tables` | folder of the J_b table `bosonic_thermal_functions_12_8.h5` (external/thermal_functions) | the tables the build generates |
| `consistent_eos` | only 1 is accepted, from older configurations: the T derivatives are always those of V_T (0, those of Cpotential.pyx, is gone) | 1 |
| `gamma`, `T0`, `delta`, `lambda`, `gstar` | polynomial model | |
| `Tn` | nucleation temperature (GeV): the bubble and the plasma start at Tn | |
| `eta` or `eta_over_Tc` (with `Tc`) | friction (GeV) | 0 |
| `eta_schedule` | `t:eta, t:eta, ...`: the friction from time t on | |
| `R`, `dr`, `dt` | lattice (GeV^-1): nodes r = j dr, j = 0..N, N = R/dr | |
| `nsteps` or `t_max` | number of steps, or the end time (wins) | 100000 |
| `psteps` | a snapshot every `psteps` steps | 500 |
| `last_snapshots` | also a snapshot after each of the last n steps | 0 |
| `progress_every` | steps between progress lines | nsteps/10 |
| `fct` | 1: flux-corrected transport on the centred step (needs `centred_fluxes = 1`); 0: the upwind step of `run.py` | 1 |
| `fct_acoustic` | c of the acoustic (Rusanov) dissipation, signal speed (\|v\| + c)/(1 + \|v\| c); 0: off (needs `fct = 1`) | 1 with `fct = 1` |
| `fct_exp_pre` | δ of the expansion cap: antidiffusive fluxes times max(0, 1 − Δv/δ) where the averaged v rises by Δv; 0: off (needs `fct = 1`) | 0.02 with `fct = 1` |
| `fct_admissible` | κ of the admissibility limiter: the antidiffusive fluxes leave each node at least κ times its q = τ − V_T(φ, 0) − \|Z\| before them; 0 ≤ κ < 1, 0: off (needs `fct = 1`) | 0.5 with `fct = 1` |
| `centred_fluxes` | 1: Heun fluid step, which removes the sound-wave instability of fine lattices | 1 with `fct = 1`, 0 with `fct = 0` |
| `implicit_source` | 1: the field's source in the low-order step and fix B stepped L-stably (Fluid step, below), so that its friction part is linearly stable however large η dt; the predictor stays explicit; 0: the explicit step of `run.py`, the default before 14 Dec 2026 | 1 with `fct = 1`, 0 with `fct = 0` |
| `sigma_vacuum` | 1 (needs `implicit_source = 1`): the rate on which the low-order step's damping stops the stiff mode includes the change of the vacuum energy V₀(φ) = V_T(φ, 0) in τ as the field moves (Fluid step, below); 0: without it, as before 14 Dec 2026, when it became the default with `implicit_source = 1` | 1 with `implicit_source = 1`, 0 with `implicit_source = 0` |
| `initial_profile` | `.npy` file with phi at each node, instead of the critical bubble | |
| `vt_scan_max`, `vt_scan_points` | grid for the broken minimum (as bubble.py), conformal model | 20000, 10^6 |
| `output_dir` | folder for the outputs | `output` |
| `run_info` | run summary | `output_dir/run_info.json` |
| `threads` | OpenMP threads | all cores |

Outputs, in `output_dir`:

- `critical_bubble.npz` (r, phi) and `critical_plasma.npz` (r, P, tau, Z): the initial state, as
  bubble.py and initialization.py save it;
- `profiles_step_new<k>.npz` after step k: r, xi = r/t, phi, phidot, psi = d_r phi, v, T, P, tau, Z, as
  run.py saves them;
- `run_info.json`: status (and the error of a failed run), the config file and its keys as given, the
  bounce (vt, phi0, S3, S3/T, virial, ...), the fluid step's keys, steps and timing, and
  `fct_admissible_cuts`: the edge-steps whose fluxes the admissibility limiter cut (each edge once
  per step it cuts; up to the step that failed, in a failed run).

The exit code is 0 for a run that finished, 1 for one stopped at a non-finite value (run.py stops at
the first floating-point warning), 2 for an error in the input.

### Fluid step

| scheme | keys |
|--------|------|
| flux-corrected transport, redesign (`run_fct2.py`) with the admissibility limiter and the L-stable source step: the default since 14 Dec 2026 | none, i.e. `fct=1 centred_fluxes=1 fct_acoustic=1 fct_exp_pre=0.02 fct_admissible=0.5 implicit_source=1 sigma_vacuum=1` |
| the same with the explicit source step of `run.py` (the default of 13 Dec 2026) | `implicit_source=0` |
| the redesign alone (the default of 12 Dec 2026) | `fct_admissible=0 implicit_source=0` |
| the redesign without the expansion cap | `fct_exp_pre=0 fct_admissible=0 implicit_source=0` |
| plain flux-corrected transport (`run_fct.py`) | `fct_acoustic=0 fct_exp_pre=0 fct_admissible=0 implicit_source=0` |
| upwind step with centred fluxes (the benchmark scans made before 12 Dec 2026 in `cuda/runs/benchmark_g04_nZp80`) | `fct=0 centred_fluxes=1` |
| upwind step with the L-stable source step | `fct=0 implicit_source=1` |
| upwind step of `run.py`, `cpp/` and `cuda/` (the default until 12 Dec 2026) | `fct=0` |

The flux-corrected variants are listed as they were tested, without the limiter and with the explicit
source step; without `fct_admissible=0` each of them gets the limiter, and without `implicit_source=0`
the L-stable source step.

With `fct = 1`, after the centred low-order step, the antidiffusive fluxes go through Zalesak's limiter
into tau and Z. These are the high-order fluxes (tau + P) v and Z v less the low-order ones, averaged
over the step, and the limiter keeps each node within the range of its neighbourhood. The redesign adds
two things:

- an acoustic (Rusanov) dissipation for the signal speed (|v| + c)/(1 + |v| c), c = 1, in the low-order
  step, given back with the antidiffusive fluxes;
- a cap that scales the antidiffusive fluxes down where the flow expands (δ = 0.02).

The admissibility limiter (13 Dec 2026) then cuts the limited fluxes where they would leave a node
without a plasma state. A state with T > 0 and |v| < 1 exists only while q = τ − V_T(φ, 0) − |Z| > 0,
and Zalesak's limiter, which bounds τ and Z separately, cannot keep q positive (the g_BL = 0.3 point,
below). Both fluxes of an edge are multiplied by one factor, the largest that leaves each of the edge's
two nodes at least κ = 0.5 of its q before the fluxes. Since q is concave in (τ, Z), it is enough that
each edge alone, with its fluxes taken twice (once at the ends of the lattice), would do so
(`admissible_factor` in `step_formulas.hpp`, which both programs use).

`docs/code_summary.pdf` (sections on the redesign) has the tests. On the conformal benchmark (g_BL = 0.4,
n_Z' = 80, η = 2000 and 7000 GeV) the redesign brings the wall speed on the scan lattice (dr = 1e-5
GeV^-1) to within 8·10⁻⁴ of the converged value, against 3·10⁻³ for the upwind step, for 3–10 % more
time per GPU step on the conformal lattices (On the GPU, below). At η = 2000 GeV there, the one case
rerun, the L-stable source step changes ξ_w by 8·10⁻¹⁰ (15 Dec 2026;
`verification/experiments/implicit_source/README.md`, The scan scripts). These tests, and every
result here, in `verification/` and in `cuda/runs` called the default scheme's without naming
`implicit_source`, were made with the explicit source step (now `implicit_source = 0`). Its limits:

- **on the g_BL = 0.3, n_Z' = 57 point with `consistent_eos = 1`, with the explicit source step, it
  stops at every η tried from 1.5·10⁴ GeV up**: at 1.5·10⁴–3·10⁴ at t ≈ 0.011, at that step's
  stability limit, and at 100 050 at t ≈ 0.022 near the centre, not traced
  (`verification/experiments/implicit_source/README.md`, The default). Without the admissibility
  limiter it stops from η = 2000 GeV up (see below). With the L-stable source step, the default since
  14 Dec 2026 (`implicit_source = 1`, which brings `sigma_vacuum = 1`), all 20 runs at η = 1.5·10⁴,
  2·10⁴, 3·10⁴, 5·10⁴, 7·10⁴ and 10⁵ (each also at η ± 0.1 %) and at 10³ and 10⁴ reached t = 0.1, and
  13 more at 10⁵ (8 with dt, 5 with dt/2). With `sigma_vacuum = 0` (`implicit_source` as on 13 Dec
  2026) it runs 3·10⁴, 7·10⁴ and 10⁵, but at 1.5·10⁴, 2·10⁴ and 5·10⁴ it still stops in 5 of 9 runs,
  later. At 10⁵ ξ_w is 0.0011–0.0017 higher with `sigma_vacuum = 1` than without (median and mean of
  8 runs each, p = 0.02), and closer to that of runs with dt/2, where the two agree (The L-stable
  source step, below);
- it leaves a velocity disturbance at the bubble centre: the largest |v| at r < 2·10⁻³ GeV^-1 is up to
  0.036, against 10⁻⁴ for the upwind step, and at η = 2000 GeV refinement does not reduce it (measured
  with the explicit source step);
- it terraces the velocity profile of the shell;
- apart from the benchmark's hybrids above and the runs below, it has had only short test runs on the
  conformal model.

**The stop on the g_BL = 0.3 point** (Tₙ = 1140 GeV, consistent EoS, dr = 1e-5 GeV^-1, dt = dr/10;
GPU runs of 12–13 Dec 2026). This is the redesign without the admissibility limiter
(`fct_admissible=0`), the default of 12 Dec 2026. The limiter, the last item below, was added to cure
it:

- **What happens:** τ becomes non-finite at r ≈ 0.4–1.5·10⁻³ GeV^-1 at t ≈ 0.006–0.011 GeV^-1, as
  the wall starts to move, where the plasma has cooled to 0.1–0.4 Tₙ. The steps before the stop run
  at the normal speed.
- **Why a failed GPU run takes long:** after the stop the GPU computes on to the end of the next
  snapshot segment, with non-finite values, at about 60 ms a step. The stop at step 6078 (η = 3000)
  took 17 s with `psteps = 100`, 2 minutes with 1000 and 5 minutes with 2000.
- **Where:** it stops for every η tried from 2000 GeV up: 2000, 3000, 7000, 10⁴ and 3·10⁴ GeV.
  - η = 100, 500, 1000 and 1500 GeV ran to t = 0.015, and η = 1500 also to the end (t = 0.1).
  - The shipped `configs/conformal_BL.cfg` (η = 0, old EoS) runs to the end.
- **At η = 2000 GeV:**
  - plain FCT and the redesign without the cap stop too, a little later;
  - the CPU loop (`backend=cpu`) stops at the same step;
  - both upwind steps run, as does the redesign with the old EoS (8000 steps);
  - on dr = 5e-6 it runs to t = 0.015, the time tried. Growth starts about 0.0006 GeV^-1 later there.
- **Cause at η = 2000 GeV** (13 Dec 2026, from a scratch build that records every stage of the step):
  - It stops at r = 1.46·10⁻³ GeV^-1, in the inner foot of the wall (φ ≈ 0.98 v_φ), where the plasma
    is at 0.2–0.4 Tₙ.
  - A plasma state (T > 0, |v| < 1) exists only while q = τ − V₀(φ) − |Z| > 0. τ contains the vacuum
    energy V₀(φ), which there changes from node to node by as much as q itself.
  - Zalesak's limiter bounds τ and Z separately. The wide range of τ lets the antidiffusive τ flux of
    one edge pass in full while the Z flux of the same edge is cut to zero.
  - Each step this flux takes more out of q of one node than the rest of the step gives back (up to
    0.035 wγ² a step). Over about 100 steps v rises from 0.68 to 0.999 and T falls to 0; then q < 0
    and the plasma solver fails.
  - Separate bounds on τ and Z cannot keep q > 0.
- **The fix, the admissibility limiter** (`fct_admissible = 0.5`, the default since 13 Dec 2026;
  Fluid step, above). After Zalesak's limiter it multiplies both fluxes of an edge by one factor, so
  that q of either node stays above half of its value before the fluxes. Its prototype, tests and
  figures are in `verification/experiments/fct_admissible/`, with the checks that the programs
  reproduce the prototype bit for bit.
  - It never acts on the benchmark at η = 2000 and 7000: bit-identical results on dr = 2e-5, no edge
    cut on dr = 1e-5. Of the validation cases it acts only in `M2_unstable`, in the step that fails.
  - On this point η = 2000, 3000, 7000 and 10⁴ run to the end, and so do the growth runs at η = 2000
    and 4000 (dr = 1e-5), all with the explicit source step. It cuts 2–3·10⁻⁴ of the edge-steps at
    η = 10⁴, on dr = 1e-5 and on 5e-6 alike.
  - At η = 10⁴, ξ_w = 0.9133 on both dr = 1e-5 and 5e-6; the upwind step gives 0.9228 and 0.9189.
    Near the inner side of the wall the velocity carries one-node spikes of about 0.1 at
    t ≈ 0.01–0.015, on both lattices; they are gone by t = 0.03.
  - η = 1.5·10⁴, 2·10⁴ and 3·10⁴ still stop (steps 10748, 10859 and 11922; t ≈ 0.011–0.012), at a
    cold node (0.3–0.4 Tₙ) inside the wall. In all three the step that leaves q negative does so in the
    source correction after the low-order step (fix B), a stage the limiter does not act on.
    - At 1.5·10⁴ and 2·10⁴ the plasma at that node accelerates over the last ten steps from v ≈ 0.7
      to 0.87, and each step fix B takes more out of q than the low-order step gives. Summed over the
      450 steps before the stop, q/(τ + P) of the node changed by −0.9 and −1.1 in the low-order step
      and fix B together, and by −0.23 and −0.33 through the antidiffusive fluxes, which the limiter was
      cutting there.
    - At 3·10⁴ the node's velocity oscillates (between −0.13 and 0.73) before the stop.
    - **The cause** (13 Dec 2026, `verification/experiments/fct_admissible/README.md`, The stop at
      large η) is the stability limit of the explicit midpoint step that adds the field's source (the
      low-order step and fix B).
      - The friction makes the source stiff. A deviation along an eigenvector of its Jacobian, with
        eigenvalue λ, grows once λdt < −2.
      - Each stop comes 58–168 steps after the most negative λdt passes −2. Runs that stay above −2
        go on.
      - |λ| grows as the plasma inside the wall cools. The trough there is colder with the
        flux-corrected transport than with the upwind step, so it reaches the limit at a smaller η
        (between 10⁴ and 1.5·10⁴ on dr = 1e-5); the upwind step reaches it at 7·10⁴.
    - Halving dt does not help the flux-corrected transport: at fixed dr its trough cools with dt,
      which keeps λdt near −2. The upwind step's trough does not depend on dt, and with dt/2 it runs
      η = 7·10⁴ and 10⁵ to t = 0.1.
    - A source step stable for every λdt lets the flux-corrected transport pass these stops: first an
      A-stable step in a scratch build, then the L-stable step in the programs (`implicit_source = 1`,
      below), the default since 14 Dec 2026.
    - With the explicit source step (`implicit_source=0`) use `fct=0` on this point for η ≥ 1.5·10⁴: to
      5·10⁴ with dt = 1e-6, and to 10⁵ with dt = 5e-7. With the L-stable source step, the default
      (which brings `sigma_vacuum=1`), the flux-corrected transport ran 1.5·10⁴, 2·10⁴, 3·10⁴, 5·10⁴,
      7·10⁴ and 10⁵, each also at η ± 0.1 % (below); with `sigma_vacuum=0` it runs only 3·10⁴, 7·10⁴
      and 10⁵. At 10⁵ its ξ_w with dt = 1e-6 lies about 0.002 below runs with dt/2 (0.003–0.004 with
      `sigma_vacuum=0`). The upwind step with the L-stable source step (`fct=0 implicit_source=1`) runs
      7·10⁴ and 10⁵ with dt = 1e-6, within 2·10⁻⁴ of the explicit step's ξ_w with dt/2.
- **Reproduce the stop** (step 6170, with the explicit source step of then; with the limiter, i.e.
  without `fct_admissible=0`, or with `fct=0`, the run goes on):

      human_redable\bin\field_fluid_cuda.exe cuda\runs\eta_scan_nZp57\conformal_BL_nZp57.cfg eta=2000 consistent_eos=1 fct_admissible=0 implicit_source=0 nsteps=8000 output_dir=D:\runs\test

**The L-stable source step** (`implicit_source = 1`, since 13 Dec 2026, for either fluid step, and since
14 Dec 2026 the default with `fct = 1`; design and tests in
`verification/experiments/implicit_source/README.md`). It replaces the explicit step that adds the
field's source to the fluid, whose stability limit λdt = −2 caused the stops above.

- **How it works:** the source's Jacobian has rank one. Its one eigenvalue λ (≈ −ηψ²/w) is computed per
  node and step. The low-order step (3.) stops the stiff mode at the balance of the source and the
  fluxes where it would carry it past (λdt < −1). A correction to fix B (4.) then makes the source step
  a W-method with the stability function R(z) = (1 + (1 − 2γ)z)/(1 − γz)², γ = 1 − 1/√2, z = λdt. It
  is second order and L-stable (R → 0 for z → −∞), and it leaves fix B's step unchanged where the
  source follows a drifting balance. The predictor (1.) stays explicit.
- **The damping's rate** (`sigma_vacuum = 1`, since 14 Dec 2026 the default with `implicit_source = 1`;
  `sigma_vacuum = 0` leaves it out): the low-order step stops the stiff mode on σ_lo, the step's whole
  rate along the source's gradient. τ holds the vacuum energy V₀(φ) = V_T(φ, 0), and with the key σ_lo
  includes its change as the field moves, −c_τ (V₀(φ(t + dt)) − V₀(φ(t)))/dt. In the cold wall that
  change cancels most of the pressure gradient's part of the rate; without it the damping can take a
  node's Z through zero. Fix B's correction takes back the same σ_lo, so R(z) does not change. A run's
  `run_info.json` records the value it used (`sigma_vacuum` under `time_loop`).
- **On the g_BL = 0.3 point** (GPU, dr = 1e-5, dt = 1e-6, t = 0.1):
  - The upwind step (`fct=0`) runs η = 7·10⁴ and 10⁵ (ξ_w = 0.88976, 0.88676), within 2·10⁻⁴ of the
    explicit step's with dt/2. `sigma_vacuum = 1` changes these ξ_w by −4·10⁻⁹ and −3·10⁻⁸, and those
    at 3·10⁴ and 5·10⁴ (0.89885, 0.89280) by −8·10⁻⁹ and −2·10⁻⁸.
  - The flux-corrected transport passes the stops at t ≈ 0.011. It is chaotic at these η, so each η
    also ran at η ± 0.1 %. Without `sigma_vacuum` (now `sigma_vacuum = 0`) it reaches t = 0.1 in all three runs at
    η = 3·10⁴, 7·10⁴ and 10⁵ (ξ_w = 0.8862, 0.8781–0.8786, 0.8741–0.8754; at 10⁵ with 8 more runs
    0.8699–0.8766, and with dt/2 0.8776–0.8785), in two of three at 2·10⁴ (0.8937) and in one of three
    at 1.5·10⁴ (0.9007) and 5·10⁴ (0.8803).
  - Its stops come at t ≈ 0.018–0.022 (traced stage by stage in
    `verification/experiments/stop_stages/README.md`):
    - At 1.5·10⁴ and 2·10⁴ a one-node velocity spike forms behind the wall, and the low-order step's
      damping (3.) takes the spike node's Z through zero. Its rate leaves out the change of the vacuum
      energy V₀(φ) in τ as the field moves, which in the cold wall cancels most of the pressure
      gradient's part. With that change in the rate (a debug switch, now `sigma_vacuum = 1`),
      restarts 50 steps before these stops reached t = 0.1, with the same ξ_w as runs that did without
      it.
    - At 5·10⁴ the predictor's half state (1.), whose source is still explicit, is the first state to
      leave the plasma states, at the coldest node of the wall (λdt ≈ −30). Treating the predictor too
      ran 5·10⁴ and 49 950, but made the walls too slow at larger η.
    - With `sigma_vacuum = 1` (`verification/experiments/stop_stages/README.md`, Full runs), 20 of 20
      GPU runs reached t = 0.1 at the η above and at 10³ and 10⁴ (without it: 15 of 20), with the
      predictor unchanged. ξ_w was the same to 6·10⁻⁵ up to 5·10⁴ and within ±3·10⁻⁴ at 7·10⁴. The
      programs stop only at non-finite values, so plasma states were not monitored in these runs.
    - At 10⁵, in 8 runs each at η within ±0.25 %, ξ_w was 0.0011–0.0017 higher with
      `sigma_vacuum = 1` (median and mean; exact rank test p = 0.02): 0.8752–0.8768 in its 11 runs
      (mean 0.8761). With dt/2 the two agree to 2·10⁻⁴ (with the key 0.8773–0.8781); with dt = 1e-6
      the runs without the key lie 0.0029–0.0037 below them, those with it 0.0018–0.0019 (same README,
      The wall speed at 10⁵).
  - Where the explicit step is stable, ξ_w does not change, to 5 digits: η = 10³, 10⁴ (flux-corrected
    transport) and 3·10⁴ (upwind).
- **Cost:** 9 % more time per step on the GPU and 18 % on the CPU (`source_gradient` adds one more
  evaluation of V_T's T-derivatives per node), measured on 13 Dec 2026 without `sigma_vacuum`. On
  14 Dec, with it (two more evaluations of V₀ per node): 10 % on the GPU and 18 % on the CPU, against
  8.6 % and 13 % without it the same day; on the CPU the key's own share varied from −1 % to +9 %
  between pairs of runs (`verification/experiments/stop_stages/README.md`, The default). So the default
  step since 14 Dec 2026 takes about 10 % (GPU) and 18 % (CPU, 8 threads) more time than that of
  13 Dec, `implicit_source = 0` (both timed on 14 Dec, on the η-scan configuration at η = 1000 GeV
  with `consistent_eos = 1`).
- The CPU and the GPU start at rounding level (measured without `sigma_vacuum`). With the
  flux-corrected transport they part from t ≈ 0.01, where its velocity spikes behind the wall start,
  as without the key but faster (in v at t = 0.013 and η = 10⁴: 4·10⁻² against 5·10⁻⁵). With the
  upwind step the difference grows smoothly (1.5·10⁻⁵ in v at t = 0.03, η = 10⁵).

### On the GPU

    human_redable\bin\field_fluid_cuda.exe human_redable\configs\conformal_BL.cfg output_dir=D:\runs\test
    human_redable\bin\field_fluid_cuda.exe --device-info

`field_fluid_cuda` takes the same configuration and writes the same outputs as `field_fluid`; only the
time loop runs on the GPU. One GPU run keeps the GPU busy, so run them one after another. The scan
scripts in `cuda/runs` (`scan.py` and `hysteresis.py` through `bench.py`, `scan_eta.py`, `run_growth.py`)
and their plot scripts take `--scheme`. By default they run this program's default step, with its
keys given explicitly (`implicit_source=1 sigma_vacuum=1` since 15 Dec 2026, the explicit source step
before), and write into a `fct_redesign/` folder next to the earlier results (none run yet).
`--scheme upwind_centred`, `upwind`, `centred` or `original` (per folder; see the READMEs there)
gives the upwind step of the earlier results and their folders. The keys of `field_fluid_cuda` alone:

| key | meaning | default |
|-----|---------|---------|
| `backend` | `gpu`; `cpu` runs the time loop of `field_fluid` instead (on `threads` OpenMP threads) | `gpu` |
| `device` | CUDA device index | 0 |
| `block_size` | threads per block, a multiple of 32; small blocks spread the double-precision work over all multiprocessors | 32 |
| `graph_steps` | time steps per CUDA graph launch (0: the kernels are launched one by one) | 250 |

`run_info.json` has an extra object `gpu`: the device, the launch settings, and `kernel_ms_per_step`
(the GPU time of the kernels alone). Time per step on a GeForce RTX 3080 Ti Laptop GPU, for the time
loop without snapshots, median of three runs (13 Dec 2026). Upwind step (`fct=0`), the redesign without
the admissibility limiter (`fct_admissible=0`), and the default of then, all with the explicit source
step (the L-stable source step, the default since 14 Dec 2026, adds about 10 % on the η-scan
configuration; Fluid step):

- conformal lattice (`conformal_BL.cfg`, N = 10 000): 0.731, 0.748 and 0.756 ms (+3 % over the upwind
  step);
- benchmark lattice (N = 25 000): 0.678, 0.731 and 0.749 ms (+10 %);
- M2 (N = 1150): 0.041, 0.063 and 0.067 ms (+62 %). On a small lattice the four extra kernel launches
  dominate.

The same measurement on 12 Dec 2026, before the limiter, gave 0.768 and 0.806 ms (conformal), 0.735 and
0.793 (benchmark), 0.044 and 0.065 (M2) for the upwind step and the redesign: the machine's speed
varies from day to day by a few per cent.

`field_fluid` on 20 threads takes 0.23 and 0.29 ms per step on M2 for the upwind step and the default of
13 Dec 2026 (Verification, end).

The GPU and the CPU results agree to rounding, not bit for bit. The GPU evaluates integer powers
correctly rounded (MSVC's `pow(x, -1)` is not), and takes log, exp and asinh from the CUDA math library.
`cuda/README.md` (sections How it works and Floating point) describes the kernels and these
differences; both still apply.

## The code

| file | lines | |
|------|------:|---|
| `src/main.cpp` | 58 | the program `field_fluid` |
| `src/run.hpp`, `.cpp` | 136 + 335 | what both programs share: settings, the fluid step's keys (`read_scheme`), initial field, the time loop on the CPU, snapshots, `run_info.json`, and the steps of `main()` (`Run`) |
| `src/evolution.hpp`, `.cpp` | 82 + 284 | the state and the time step, with the flux-corrected transport and the L-stable source step |
| `src/step_formulas.hpp` | 139 | the formulas of a node that the CPU and the GPU step share: the L-stable source step, the coefficients and limiters of the flux-corrected transport, gamma, p and w (compiled by g++, MSVC and nvcc) |
| `src/plasma.hpp`, `.cpp` | 17 + 44 | equation of state; T, P, v from tau, Z (Csolver) |
| `src/lattice.hpp`, `.cpp` | 43 + 72 | radial lattice and its finite-element operators |
| `src/potential.hpp`, `.cpp` | 57 + 177 | V_T of the conformal B-L and the polynomial model, and their constants for the GPU (`constants()`) |
| `src/thermal_functions.hpp`, `.cpp` | 42 + 129 | bosonic thermal function J_b and its derivatives, and its constants and table for the GPU |
| `src/bounce.hpp`, `.cpp` | 27 + 307 | critical bubble: shooting with a Dormand-Prince 5(4) integrator |
| `src/config.hpp` | 113 | `key = value` settings |
| `src/npy.hpp`, `.cpp` | 21 + 104 | `.npy` in, `.npz` out |
| `src/power_throttling.hpp`, `.cpp` | 8 + 31 | opt-out of Windows' slowdown of background processes |
| `cuda/main.cpp` | 105 | the program `field_fluid_cuda` |
| `cuda/gpu_simulation.hpp`, `.cu` | 32 + 428 | the time loop on the GPU, host side: the arrays on the GPU, and the steps launched in segments between snapshots (`TimeLoop`), three kernels per step, seven with `fct = 1`; snapshots written while the GPU computes on |
| `cuda/step_kernels.cuh` | 455 | the lattice and the work arrays as the kernels see them (their layout checked when compiling), and the three kernels of every step |
| `cuda/fct_kernels.cuh` | 101 | the four kernels of the flux-corrected transport |
| `cuda/device_physics.cuh` | 370 | the potentials (filled from the constants of the potentials of `src`), thermal functions, sources and the T, P, v solver on the GPU |

### One time step (`TimeStep::advance` in `evolution.cpp`)

1. Predictor: tau and Z at t + dt/2 with the centred (high-order) fluxes and the sources at t; T, P, v there.
2. Field: phidot from t to t + dt in one step, at phi(t + dt/2) in the predictor's plasma, with the
   friction implicit; phi in two half steps.
3. Fluid from t to t + dt with the upwind (low-order) fluxes and the sources at t. With
   `implicit_source = 1` (the default with `fct = 1`) the stiff mode of a node's source is stopped at
   the balance of the source and the fluxes where the step would carry it past (λdt < −1). With `sigma_vacuum = 1` (the default with
   `implicit_source = 1`) the rate it stops on includes the change of V₀(φ) in τ as the field moves.
4. Fix B: the sources at t are replaced by those with phi(t + dt/2), the mean phidot, and T, P, v
   averaged over the step. With `implicit_source = 1` a correction along (φ̇, −ψ) makes this source step
   L-stable.
5. With `centred_fluxes = 1` the fluxes get the same correction (a Heun step for the fluid).
6. With `fct = 1` (`correct_fluxes`): the acoustic dissipation, then the antidiffusive fluxes, capped
   and less the dissipation, limited (Zalesak), cut further where they would leave a node without a
   plasma state (`keep_admissible`), and added to tau and Z.
7. T, P, v at t + dt.

The step writes the state at t + dt into a second buffer and swaps the two; the last node (r = R) is
never evolved and keeps its initial values in both. The GPU does the same step in three kernels, and
four more with `fct = 1` (`gpu_simulation.cu` lists what each computes).

Some details of `run.py` change the last bits of the results, so they are kept:

- the field step (2.) takes d_r phi at t, not at t + dt/2;
- the sources take phidot = 0 at the last evolved node, and d_r phi = 0 at r = 0 in the low-order tau
  source;
- T, P, v at t are solved for once more at the start of the low-order step (3.);
- the low-order step adds its rate in two half steps;
- the primitive-variable solver uses Csolver's f'', which is not the exact derivative (it changes
  Halley's correction, not the root);
- xi in the snapshots is r over the time at the start of the step.

The equation of state is that of V_T: its T derivatives are those of V_T as written, not those of
Cpotential.pyx (which halve the Z' terms of dV_T/dT and have other J_b2, J_b3 coefficients in the second
and third derivatives); `consistent_eos = 0`, which chose the latter, is gone.

## What is different from `cpp/` and `cuda/`

Left out, with identical results:

- computations whose results were never used: the second high-order update of tau and Z, pressure
  gradients and fluxes that are recomputed before use, the low-order field update (replaced by the
  high-order field at the end of every step), the antidiffusive fluxes of FCT and their prelimiting,
  which run.py computes on the upwind step and never applies (its limiter loop is `range(0)`; with
  `fct = 1` this version computes them on the centred step and applies them), J_b0 terms with a zero
  Jacobian entry;
- `model_preset`: `configs/polynomial_M1.cfg` and `polynomial_M2.cfg` hold the benchmark coefficients,
  written to 17 digits exactly as `model_preset` set them;
- `--bounce-only` (`t_max=0` stops after writing the initial state), and `--dump-functions` and
  `--dump-functions-host` (validation tables: use `cpp/` and `cuda/`);
- `bounce_profile.npz`: the bounce numbers are in `run_info.json` under `initial_state`;
- initial profiles as text or (r, phi) tables: only a `.npy` with one value per node;
- the keys `bounce_rtol`, `bounce_xtol`, `bounce_match_tol` (now fixed at 1e-10, 1e-14, 1e-6) and
  `bounce_tail` (always the exponential tail); these and `model_preset` stop the program with an error;
- the snapshot keys `limiter1_*`, `limiter2_*` (always 1);
- `Makefile`, `CMakeLists.txt`, `build.sh`, and the `-NoOpenMP` option of `cuda\build.ps1`.

Added:

- flux-corrected transport (`fct`, `fct_acoustic`, `fct_exp_pre`; section Fluid step): the code of
  the test port in `verification/experiments/fct_port`, in C++ and as three CUDA kernels, with the
  same results;
- the admissibility limiter (`fct_admissible`, 13 Dec 2026): the prototype in
  `verification/experiments/fct_admissible`, without its debug output and its other candidate, in
  C++ and as a fourth CUDA kernel, with the same results;
- the L-stable source step (`implicit_source`, 13 Dec 2026; section Fluid step), in C++ and in CUDA
  kernels 2 and 3; with `implicit_source = 0` (the default until 14 Dec 2026, and still with `fct = 0`)
  the results are bit-identical to those without it;
- the vacuum energy's change in the damping's rate (`sigma_vacuum`, 14 Dec 2026; section Fluid step),
  in C++ and in CUDA kernel 2 (`verification/experiments/stop_stages/sigma_vacuum.diff`); with
  `sigma_vacuum = 0` the results are bit-identical to those without it. The same day it was made to
  follow `implicit_source` (`sigma_vacuum_default.diff`): runs with `implicit_source = 0` are
  bit-identical to those before, and `implicit_source = 1 sigma_vacuum = 0` gives the source step of
  13 Dec 2026.

Changed:

- The default fluid step is the flux-corrected transport: `fct = 1`, and with it `centred_fluxes = 1`,
  `fct_acoustic = 1`, `fct_exp_pre = 0.02`, `fct_admissible = 0.5` and, since 14 Dec 2026,
  `implicit_source = 1`, which brings `sigma_vacuum = 1`
  (`verification/experiments/implicit_source/implicit_source_default.diff`). `cpp/` and `cuda/` have
  only the upwind step and the explicit source step, by default without centred fluxes; `fct = 0`
  gives their results, with their defaults.
- `run_info.json` records `fct`, `fct_acoustic`, `fct_exp_pre`, `fct_admissible`,
  `fct_admissible_cuts`, `implicit_source` and `sigma_vacuum` under `time_loop` (the values used,
  defaults included). The log has a line
  `fluid step: ...` (ending in `, L-stable source step` with `implicit_source = 1`, and in
  `, L-stable source step (sigma_lo with the vacuum energy)` with `sigma_vacuum = 1` too) and, with the
  limiter on, one with its cut count.
- `nZp` must be an integer. `cpp/`, like Cpotential.pyx, keeps numBosonDof + nZp in an int, so there a
  fractional `nZp` changes the number of light bosons.
- Unused keys are reported, and `key=` unsets any key.
- `run_info.json` records the config file and its keys as given, not with resolved paths.
- A failed run's error names the variable: "non-finite tau[1] in step 5" instead of "non-finite value
  at node 1 in step 5".
- A few log lines are worded differently.

## Verification

    python human_redable\validate.py [--ref EXE] [--lean EXE] [--current [--long]] [--lean-args KEY=VALUE ...] [--args KEY=VALUE ...] [--only CASE ...]

runs two programs on nine cases (outputs in the system's temporary folder). It compares, byte for byte,
every array they both write, and the bounce numbers, step counts and status in `run_info.json`. By
default it compares `cpp\bin\field_fluid.exe` with `human_redable\bin\field_fluid.exe`, and gives the
lean program `fct=0` (`--lean-args`), since the retired programs have only the upwind step and the
explicit source step. For the CUDA programs:

    python human_redable\validate.py --ref cuda\bin\field_fluid_cuda.exe --lean human_redable\bin\field_fluid_cuda.exe --args backend=gpu

The flux-corrected transport is compared with the build of the test port
(`verification\experiments\fct_port\build_fct.ps1` builds it into `%TEMP%\ff_fct_build`). The keys go
to both programs, and `fct_admissible=0 implicit_source=0` to the lean one alone, since the port has
neither the admissibility limiter nor the L-stable source step:

    python human_redable\validate.py --ref %TEMP%\ff_fct_build\cpp\bin\field_fluid.exe --lean-args fct_admissible=0 implicit_source=0 --args centred_fluxes=1 fct=1 fct_acoustic=1 fct_exp_pre=0.02

Results (a different compiler or math library can change the last bits): all identical, in all nine
cases, for each of these comparisons.

To check a change, `--current` compares two builds of this version, `--ref` being the other one (for
instance a copy of `bin` from before the change). Both get the same arguments in every case (the
benchmarks M1 and M2 from `configs`, the default fluid step), and `run_info.json` is compared whole,
apart from the times, the output folder and the threads of `conformal_1thread`; each case's line gives
the count of edge-steps cut by the admissibility limiter. `--long` adds two cases on the conformal
lattice (`configs/conformal_BL.cfg consistent_eos=1 eta_over_Tc=`) where the stiff branch of the
L-stable source step and the admissibility limiter act: `conformal_stiff` (η = 3·10⁴ GeV, 12 000
steps; 3819 edge-steps cut) and `conformal_limiter` (η = 10⁴ GeV, 10 000 steps; 28 895 cut):

    python human_redable\validate.py --current --long --ref %TEMP%\bin_before\field_fluid.exe

Before the flux-corrected transport was added (12 Dec 2026):

- `field_fluid` against `cpp/`, both built with MSYS2 g++ 15.2.0;
- the same two programs built with MSVC 19.44 (the host compiler of the CUDA programs);
- `field_fluid_cuda` against `cuda\bin\field_fluid_cuda.exe` (built 5 Dec 2026), CUDA 13.5, with
  `backend=gpu` and with `backend=cpu`; also with `graph_steps=0 block_size=64` in three cases. A fresh
  build of `cuda/` gives the same results as that executable, and the twelve lattice arrays the kernels
  read are the same as `cuda/`'s on five lattices (dr = 0.02 to 5e-6, N up to 50 000).

After it was added (12 Dec 2026, same compilers):

- with `fct = 0`: `field_fluid` against `cpp/`, and `field_fluid_cuda` against
  `cuda\bin\field_fluid_cuda.exe` with `backend=gpu` and with `backend=cpu`;
- with `fct = 1`, against the port: `field_fluid` for the redesign, the redesign without the cap
  (`fct_exp_pre=0`) and plain FCT (`fct_acoustic=0 fct_exp_pre=0`); `field_fluid_cuda` with
  `backend=gpu` for the same three, for the redesign also with `graph_steps=0 block_size=64` (three
  cases) and with `backend=cpu`;
- the defaults: `field_fluid` without fluid-step keys against `field_fluid` with the redesign's keys,
  and the same for `field_fluid_cuda` with `backend=gpu` (seven cases; the two `model_preset` cases need
  `cpp/`).

After `sigma_vacuum` was added (14 Dec 2026, same compilers;
`verification/experiments/stop_stages/scripts/install_checks.sh`):

- with `fct = 0`: `field_fluid` against `cpp/`, and `field_fluid_cuda` against
  `cuda\bin\field_fluid_cuda.exe` with `backend=gpu` and with `backend=cpu`;
- with `sigma_vacuum = 0`: both programs against their builds before it, with the default fluid step
  of then (`implicit_source = 0`) and with `implicit_source = 1` (seven cases; `field_fluid_cuda` with
  `backend=gpu`);
- with `implicit_source = 1 sigma_vacuum = 1`: both programs against the scratch builds of the test
  runs (seven cases), and three runs in which the key acts, bit-identical at every snapshot (the
  g_BL = 0.3 point, `consistent_eos = 1`): the upwind step at η = 10⁵ GeV to step 30 000 with each
  program, and the default step at 1.5·10⁴ GeV to t = 0.1 with `field_fluid_cuda`.

After `sigma_vacuum` was made to follow `implicit_source` (14 Dec 2026, same compilers;
`verification/experiments/stop_stages/scripts/default_checks.sh`):

- with `fct = 0`: `field_fluid` against `cpp/`, and `field_fluid_cuda` against
  `cuda\bin\field_fluid_cuda.exe` with `backend=gpu` and with `backend=cpu`;
- both programs against their builds before it (seven cases; `field_fluid_cuda` with `backend=gpu`):
  without the keys against without them (then `implicit_source = 0`), `implicit_source = 1` against
  `implicit_source = 1 sigma_vacuum = 1`, and `implicit_source = 1 sigma_vacuum = 0` against
  `implicit_source = 1`;
- the value each program uses (`run_info.json` and the log), without the keys, with
  `implicit_source = 1`, with `sigma_vacuum = 0` added, with `sigma_vacuum = 0` alone, and with
  `sigma_vacuum = 1` alone (refused, exit code 2);
- four runs in which the key acts, bit-identical at every snapshot to runs of the programs before (the
  g_BL = 0.3 point, `consistent_eos = 1`): with `implicit_source = 1` alone, the upwind step at
  η = 10⁵ GeV to step 30 000 with each program and the default step at 100 050 GeV to t = 0.1 with
  `field_fluid_cuda` (against runs with `sigma_vacuum = 1`), and that run with `sigma_vacuum = 0`
  (against the run without the key).

After `implicit_source` was made to follow `fct` (14 Dec 2026, same compilers;
`verification/experiments/implicit_source/scripts/default_checks.sh`):

- with `fct = 0`: `field_fluid` against `cpp/`, and `field_fluid_cuda` against
  `cuda\bin\field_fluid_cuda.exe` with `backend=gpu` and with `backend=cpu`;
- both programs against their builds before it (seven cases; `field_fluid_cuda` with `backend=gpu`):
  without keys against `implicit_source = 1`, `implicit_source = 0` against without keys, and
  `fct = 0` against `fct = 0`;
- the values each program uses (`run_info.json` and the log) for ten sets of keys, among them
  `fct = 0 implicit_source = 1` (the upwind step with the L-stable source step), `sigma_vacuum = 1`
  alone (now accepted) and `implicit_source = 0 sigma_vacuum = 1` (refused, exit code 2); of a key
  given twice, the last value counts;
- runs in which the two source steps differ, bit-identical at every snapshot to runs of the programs
  before (the g_BL = 0.3 point, `consistent_eos = 1`), without keys against `implicit_source = 1` and
  `implicit_source = 0` against without keys: with `field_fluid_cuda` at η = 10⁴ and 100 050 GeV to
  t = 0.1 (with `implicit_source = 0` the run at 100 050 GeV stops at step 22 045, as does the build
  before without keys), and with `field_fluid` at η = 10⁵ GeV to step 3000;
- with `fct = 1`, against the port: the command above, now with `implicit_source=0` in `--lean-args`
  (`verification/experiments/implicit_source/logs/fct_port_command.txt`).

The three configurations in `configs` also ran to their end with each program, without keys and with
`implicit_source = 0`: `conformal_BL` (η = 0) gives bit-identical results with both source steps, and
the wall speeds of `polynomial_M1` and `polynomial_M2` differ by 7·10⁻¹⁰ and 2.4·10⁻⁸
(`verification/experiments/implicit_source/README.md`, The default).

After the code review (15 Dec 2026, same compilers; `verification/experiments/code_review`, whose
`scripts/release_checks.sh` makes these checks and `logs/` has their output), which changed no result:

- with `fct = 0`: `field_fluid` against `cpp/`, and `field_fluid_cuda` against
  `cuda\bin\field_fluid_cuda.exe` with `backend=gpu` and with `backend=cpu`;
- with `fct = 1`, against the port: the redesign, the redesign without the cap and plain FCT, with
  each program (`field_fluid_cuda` with `backend=gpu`);
- both programs against their builds before the review (seven cases; `field_fluid_cuda` with
  `backend=gpu`), with the same keys to both: none, `implicit_source = 0`, the redesign without the
  limiter, without the cap and plain FCT (each with `implicit_source = 0`), `fct = 0` alone, with
  `centred_fluxes = 1` and with `implicit_source = 1`, and `implicit_source = 1 sigma_vacuum = 0`;
  `field_fluid_cuda` with `backend=cpu` also without keys, with `implicit_source = 1 sigma_vacuum = 0`
  and with `fct = 0 implicit_source = 1`;
- the values each program uses for the ten sets of keys of 14 Dec 2026: as then;
- runs where the changed code acts, bit-identical at every snapshot and with the same count of
  edge-steps cut by the admissibility limiter, against the programs before the review (the g_BL = 0.3
  point, `consistent_eos = 1`): `configs/conformal_BL.cfg` with η = 3·10⁴ GeV for 12 000 steps, where
  the stiff branch of the L-stable step (z < −1) acts (3819 cut), and with η = 10⁴ GeV for 10 000 steps
  (28 895 cut), each with `field_fluid`, and with `field_fluid_cuda` on the GPU and with `backend=cpu`;
  and the runs of 14 Dec 2026 at η = 10⁵ GeV to step 3000 (`field_fluid`), and at 10⁴, 1.5·10⁴ and
  100 050 GeV to t = 0.1 (`field_fluid_cuda`; 276 287, 337 539 and 125 049 cut);
- the three configurations in `configs` to their end with each program, against the runs of 14 Dec
  2026;
- the keys the scan scripts pass (`verification/experiments/implicit_source/scripts/scan_pins_check.py`):
  as before the review.

After findings 3–6 of the code review (15 Dec 2026, same compilers; `verification/experiments/code_review`,
Findings 3-6), which changed no result: the checks above again on the final build, with the same outcomes
(`logs/release_checks_2_cpu.txt`, `release_checks_2_gpu.txt`); and against the build before them
(`scripts/stage_gate_2.sh`), on the GPU after each finding and on the CPU after finding 3 and on the final
build: the GPU code the same instruction for instruction, `validate.py --current --long` identical in its 11
cases, and the same output, byte for byte, in 17 to 20 invocations of each program (`scripts/log_diff.sh`: the
log, the exit code, `run_info.json` with the times masked, every `.npz` file). The constants the GPU's
potentials take are the same bit for bit, before and after finding 3, for eight configurations
(`scripts/dump_constants.ps1`).

| case | what it covers | arrays | steps |
|------|----------------|-------:|------:|
| `M2_deflagration` | M2, eta = 0.4 Tc; `cpp/`'s `model_preset` against `polynomial_M2.cfg` | 206 | 10000 |
| `M1_eta0.1` | M1; `model_preset = M1` against `polynomial_M1.cfg` | 206 | 10000 |
| `M2_eta0.18` | M2, eta = 0.18 Tc | 206 | 10000 |
| `M2_centred_schedule` | `centred_fluxes`, `eta_schedule`, `last_snapshots` | 126 | 10000 |
| `M2_unstable` | dt too large: both stop at the same step (5 with g++; 4 with MSVC and on the GPU); a snapshot after every step | 46 | 5 |
| `M2_initial_profile` | `initial_profile` | 46 | 2000 |
| `conformal` | `conformal_BL.cfg` (gBL = 0.3, nZp = 57), N = 10000 | 46 | 2000 |
| `conformal_1thread` | the lean version on one thread: OpenMP does not change results | 26 | 1000 |
| `benchmark_g04_nZp80` | gBL = 0.4, nZp = 80, `consistent_eos`, `centred_fluxes`, N = 25000 | 36 | 600 |

The arrays and steps are those of the upwind step with g++. With the flux-corrected transport
`M2_unstable` stops after 4 or 5 steps, depending on the variant and the compiler; the two programs
always stop at the same step.

Time per step of `field_fluid`, `cpp/` and then the lean version, run back to back with 20 threads:
M2 0.83 and 0.53 ms, conformal 9.4 and 6.5 ms, benchmark 17.3 and 11.9 ms. The machine had other load,
so the absolute times are high and scatter between runs. Over 17 comparisons in three validation runs
the lean version took 31 % less time on average (5 % to 39 %). On the GPU the two CUDA programs take
the same time, since they run the same kernels.

The flux-corrected transport costs time per step of `field_fluid` (13 Dec 2026, 20 threads, no
snapshots, median of five). Below, the upwind step (`fct=0`), then the redesign without the
admissibility limiter (`fct_admissible=0`), then the default of then, all with the explicit source step
(the cost of the L-stable one, the default since 14 Dec 2026, is under Fluid step):

- M2: 0.230, 0.278 and 0.292 ms (+27 % over the upwind step);
- conformal: 2.57, 2.96 and 3.11 ms (+21 %);
- benchmark: 7.0, 7.9 and 7.9 ms (+12 %; single runs scatter by ±10 %).

On 12 Dec 2026 the same machine took about twice as long (the upwind step, with centred fluxes, and
the redesign: M2 0.52, 0.55 and 0.66 ms; conformal 5.8, 6.1 and 6.8; benchmark 12.7, 12.6 and 13.7),
so compare only times measured on the same day.

Its loops run on one thread, so its share is larger on small lattices. The admissibility limiter's
loops are the exception: on one thread they cost only 0.18 ms of the 15 ms of a conformal step, but
serial they made the step on 20 threads 1.6 times slower, so they run in parallel. For the GPU see On
the GPU.
