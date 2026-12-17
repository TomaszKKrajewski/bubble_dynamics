# Thermo-nuclear review of `human_redable/` (state of 15 Dec 2026)

**Scope.** I reviewed:
- `src/`: 20 files, 2040 lines;
- `cuda/`: 6 files, 1610 lines;
- `validate.py`, `build.ps1`, `build_cuda.ps1`.

`README.md` and `configs/` were read for context only. No reviewed file changed during the review: `src/` and `cuda/` last changed 14 Dec 21:33, `validate.py` 21:41.

I wrote nothing in the project. Other sessions modified files there between 00:44 and 02:01 (in `docs/`, `cuda/runs/`, `verification/` and `human_redable/README.md`); I re-checked the README lines cited below against the current file.

I did not use the GPU; CPU runs only. Paths are relative to `C:\Users\marek\Dysk Google\Cpp\fluid_plus_field_conformal\human_redable\` unless given in full.

## Verdict: request changes

The 11 Dec findings are fixed, the kept quirks are intact, and no README statement contradicts the code. The 13–14 Dec numerics are careful and well commented.

Two problems fail the rubric's approval bar:
- **Duplication.** Every per-node formula added since 11 Dec was written twice, once for the CPU and once for the GPU.
- **Loose flags.** Every new key was threaded through about six files as a separate bool.

Both are presumptive blockers. Both have behaviour-preserving remedies, which I built and checked bit-identical:
- **Experiment 1** is finding 1.
- **Experiment 2** is finding 2.

The two experiments were built separately from pristine copies and never combined. I make no speed claims: the timings come from single runs in a fixed order.

---

## 1. Structural / missed code judo: the step's new formulas exist twice, and drift between them cannot be detected. [refactor] Blocker.

### Problem

Each per-node formula added since 11 Dec has a CPU copy and a GPU copy:

| Formula | CPU copy | GPU copy |
|---|---|---|
| implicit_source: `source_gradient`, `kG`, `damping`, `low_order_damping`, `stiff_correction` | `src/evolution.cpp:43-70` | `cuda/device_physics.cuh:309-329` (`damping` is renamed `source_damping` there) |
| Acoustic coefficient | `evolution.cpp:283-289` | `cuda/gpu_simulation.cu:379-385` |
| Expansion cap | `evolution.cpp:311` | `gpu_simulation.cu:483` |
| Prelimiting | `evolution.cpp:320-321` | `gpu_simulation.cu:491-492` |
| Zalesak ratios and factor | `evolution.cpp:92-119` | `gpu_simulation.cu:499-541` |
| Admissibility factor | `evolution.cpp:349-356` | `gpu_simulation.cu:554-562` |
| Helpers | `std::max`/`std::min`, `lorentz_gamma` | `dmax`/`dmin` (`gpu_simulation.cu:112-113`), `gam` (`device_physics.cuh:26-27`) |

The pairs are equivalent today. When the GPU is compiled from the CPU's text, 9 of 11 kernels come out instruction-identical.

Nothing keeps them equivalent, and nothing would notice a slip:
- CPU and GPU agree only to rounding (`ipow` against `std::pow`, device against host math library).
- FCT runs are chaotic and part from t ≈ 0.01.
- `validate.py` only compares each program with an earlier build of itself.

A one-ulp slip in one copy would look exactly like the normal CPU/GPU difference.

On the CPU, implicit_source is bolted onto `advance()` as two extra passes:
- Stage 3 (`evolution.cpp:197-215`) recomputes both low-order rates that the loop at `:192-196` has just computed.
- Stage 4 (`:232-243`) recomputes `phidot`, `psi_m` and `z`.

The GPU fuses both into kernels 2 and 3. So the two steps are not even shaped alike, which is what makes the pairs hard to audit.

The kept quirk "phidot = 0 at node N−1" is written out at 7 sites: `evolution.cpp:27, 202, 234` and `gpu_simulation.cu:222, 283-285, 304, 406`.

### Remedy (built as experiment 1)

**One shared header.** Put the formulas in `src/step_formulas.hpp`, compiled by g++, MSVC and nvcc:
```cpp
#ifdef __CUDACC__
#define FF_HD __host__ __device__ __forceinline__
#else
#define FF_HD inline
#endif
FF_HD double max2(double a, double b) { return (a < b) ? b : a; }  // = std::max = dmax
FF_HD double min2(double a, double b) { return (b < a) ? b : a; }  // = std::min = dmin
FF_HD TauZ source_gradient(const TempDerivatives& d, double T, double v, double phidot, double psi, double eta);
FF_HD double stiff_z(const TauZ& c, double phidot, double psi, double dt) { return dt * (c.tau * phidot - c.Z * psi); }
FF_HD double expansion_cap(double cap, double v0, double v1) { return min2(max2(1. - (v1 - v0) / cap, 0.), 1.); }
// also: lorentz_gamma, pressure_enthalpy, kG, damping, low_order_damping, stiff_correction,
//       acoustic_coefficient, prelimit, zalesak_ratios, zalesak_factor, admissible_factor
```
- `source_gradient` takes `TempDerivatives` instead of the `Potential`, so both the host and the device models can feed it.
- `evolution.cpp`, `device_physics.cuh` and `gpu_simulation.cu` call the header.
- Their own copies go, along with `dmax`/`dmin` and the `q_low` array.

**Merged loops.** Merge stage 3 into the low-order loop and stage 4 into fix B's loop. `advance()` then has the shape of kernels 2 and 3:
```cpp
#pragma omp parallel for schedule(dynamic, 256) if (N > 2048)
for (int j = 0; j < N; ++j) {
    const double tau_rate = L.rate(K, F0_tau, G0_tau, j), Z_rate = L.rate(K, s.Z, G0_Z, j);
    tau_lo[j] = s.tau[j] - hdt * tau_rate - hdt * tau_rate;
    Z_lo[j] = s.Z[j] - hdt * Z_rate - hdt * Z_rate;
    if (!implicit_source) continue;
    const double phidot = j == N - 1 ? 0.0 : phidot_mean[j], psi_m = next.psi[j];
    const TauZ c = source_gradient(V.T_derivatives(s.phi[j], start.T[j]), start.T[j], start.v[j], phidot, psi_m, eta);
    // c_tau, c_Z, sigma_lo from tau_rate and Z_rate; z = stiff_z(c, phidot, psi_m, dt); damping as before
}
```
Optionally, `FF_HD double source_phidot(int j, int N, double phidot)` would name the quirk once.

**Size.** The change adds 203 lines and removes 226:
- `evolution.cpp`: 371 to 283 lines;
- `gpu_simulation.cu`: 918 to 874;
- `device_physics.cuh`: 373 to 353;
- the new header: 139 lines, mostly comments moved out of `evolution.cpp`.

### FP risk: bit-identity holds

Verified on the CPU with both host compilers. On the GPU it holds by construction and was checked statically.

Why it holds:
- Every moved expression keeps its grouping and operand order.
- `max2`/`min2` behave exactly like `std::max`/`std::min` and `dmax`/`dmin`, including which argument wins on ties and NaN.
- The merged loops reuse the same computed rates.
- Inlining cannot change results under `-ffp-contract=off`, `/fp:precise` (SSE2, so no FMA) and `--fmad=false`.

One effect of the merge: the low-order loop becomes parallel for every key set, `fct=0` included. Nodes are independent, so bits hold:
- the conformal cases (N = 10000) take the parallel path;
- M2 (N = 1150) stays serial;
- `conformal_1thread` checks independence from the thread count.

**Verified checks.** "Identical" means byte-equal `.npz` arrays plus the whole `run_info.json` less timings, thread count and output path.

| Check | Program | Against | Result |
|---|---|---|---|
| `fct=0` | g++ `field_fluid` | frozen `cpp/bin` | 9/9 cases identical |
| defaults; `implicit_source=1 sigma_vacuum=0`; `fct=0 implicit_source=1`; `implicit_source=0`; plain FCT (`fct_acoustic=0 fct_exp_pre=0 fct_admissible=0 implicit_source=0`) | g++ | baseline build of the current tree | 7/7 cases identical for each key set |
| `fct=0` | MSVC `field_fluid_cuda backend=cpu` | frozen `cuda/bin` | 9/9 identical |
| defaults; `fct=0 implicit_source=1` | MSVC `backend=cpu` | baseline | 7/7 identical for each |
| Limiter cutting in a run that survives: `conformal_BL.cfg consistent_eos=1 eta_over_Tc= eta=1e4`, 10000 steps | g++ | baseline | identical, 28 895 cuts each |
| Stiff branch (z < −1: `low_order_damping` and the `damping(z)` term): same config, `eta=3e4`, 12000 steps | g++ and MSVC | baseline | identical, 3819 cuts each |

How I know the stiff run reaches z < −1 (the gate):
- `sigma_lo` enters the result only through `damping(z)`, which is non-zero only for z < −1. This holds on both CPU and GPU.
- So I compared the baseline with `sigma_vacuum=1` against the baseline with `sigma_vacuum=0`, arrays only.
- They differ in 8 of 66 arrays, under g++ and under MSVC alike. All 8 are in the step-12000 snapshot; steps 2000–10000 are byte-equal.
- The cut counts also differ (3819 against 3295).

What the η = 1e5 runs do and do not show:
- At η = 1e5 over 12000 steps, the defaults and `fct=0 implicit_source=1` are also identical. That covers the W-method term (z < 0).
- It does not reach z < −1: `sigma_vacuum` changes no array there.
- Stages 3–4 run the same code with or without `fct`.

**GPU (not run).** Static check with `cuobjdump`, sm_86. The project's own `bin/field_fluid_cuda.exe` carries only sm_86 cubins, so this is the code the GPU runs.
- 9 of 11 kernels are identical instruction for instruction, registers included.
- `step_part2<Conformal>` and `fct_limit` have the same multiset of FP64 instructions in a different order. That is scheduling:
  - `step_part2<Polynomial>`, the same template code, is register-identical;
  - experiment 2, which touches no arithmetic, reorders `step_part3` in the same way;
  - `fct_limit`'s arithmetic is textually unchanged.
- SASS can confirm identity but cannot prove it. A GPU run is the definitive check; the commands are at the end.

### CPU and GPU stay in step

Both sides compile the same header, so from now on they change together by construction.

### Where this stops [user decision]

The next move would be to share whole per-node stages between `advance()` and `step_part1`–`3`. That would delete most of the kernel bodies, but it is not bit-neutral:
- The older formulas use `ipow` on the device and `std::pow` on the host.
- The CPU applies `L.rate` to a stored `K`, while the GPU's `low_order_row` builds `K`'s rows on the fly.
- The j = 0 and N−1 special rows are written differently on each side.

Unifying them changes one side's bits.

---

## 2. Spaghetti / boundary: the four fluid-step keys travel as loose flags. [refactor] Blocker.

### Problem

`centred_fluxes` and `implicit_source` default to follow `fct`, and `sigma_vacuum` follows `implicit_source`. Yet the four keys are carried separately everywhere:
- **Settings.** They are 4 separate `Settings` members (`src/run.hpp:31-34`). Their in-class defaults are all off, which contradicts both the comment above them (`:28-30`) and `read_settings` (`run.cpp:84-101`).
- **CPU step.** `TimeStep` takes a 7-argument constructor and keeps 4 members (`evolution.hpp:38-41, 58-61`; called at `run.cpp:215`).
- **GPU copy of `Fct`.** `FctParams` (`gpu_simulation.cu:104-110`, filled at `:716-720`) has `acoustic` renamed to `c`.
- **GPU bools.** Three bare kernel bools: `:260`, `:393`, `:715`, `:722`, `:727-728`.
- **Dead check.** A second check that `fct` implies `centred_fluxes` (`:721`) can never fire, because `read_settings` refuses that combination first (`run.cpp:89-90`; `cuda/main.cpp:63` calls `read_settings`).

`sigma_vacuum` alone appears at 15 code sites in 6 files. 7 of them are pure plumbing: the constructor parameter, initialiser, member and call, plus the kernel parameter, local variable and launch argument.

### Remedy (built as experiment 2)

```cpp
struct Scheme {                    // evolution.hpp, next to Fct; plain data, the kernels take it by value
    bool centred_fluxes = false;
    Fct fct;
    bool implicit_source = false;
    bool sigma_vacuum = false;
};
Scheme read_scheme(const Config& cfg);           // run.cpp: the default chain and every check, out of read_settings
std::string describe_fluid_step(const Scheme&);
TimeStep(const Lattice&, const Potential&, const State& initial, const Scheme&);
template <class Pot> __global__ void step_part2(DevLattice, DevWork, Pot, double eta, Scheme S);  // step_part3 alike
__global__ void fct_flux(DevLattice, DevWork, Fct F);                                              // fct_limit alike
```
- `Settings` holds `Scheme scheme`.
- `FctParams`, the GPU's check and the bools go. Dropping the check refuses nothing new.
- It builds warning-free with g++ and with nvcc/MSVC. `run.cpp` grows by 6 lines and `gpu_simulation.cu` shrinks by 13.

### FP risk: none

No arithmetic is touched.

Verified on the CPU: identical in arrays plus the full `run_info`:
- g++, `fct=0`, against `cpp/bin`: 5 cases;
- g++, defaults and `fct=0 implicit_source=1`, against the baseline: 4 cases each;
- MSVC, defaults: 4 cases;
- the η = 1e4 cutting run and the η = 3e4 stiff run (g++).

The four refused key sets give the same messages; I checked that on the g++ build. The "fluid step:" log line is the same for 6 key sets.

GPU: static only, comparing opcodes but not operands:
- the fct kernels and `step_part1` are identical;
- `step_part2` has the same FP64 sequence;
- `step_part3` has the same FP64 multiset, reordered.

### Delete a mode [user decision]

The project notes say `sigma_vacuum=0` is the variant that stops in 5 of 9 runs at η = 1.5e4–5e4. If comparisons no longer need it, retiring the key removes its branch on both sides and one link of the default chain.

---

## 3. Boundary / canonical layer: the GPU program reads the model a second time. [refactor]

### Problem

`cuda/main.cpp:61-62` builds the model twice, with `make_potential(cfg)` and with `make_model_params(cfg)`. `gpu_model.cpp:51-102`:
- re-reads all 13 model keys and repeats the "unknown model" error;
- re-declares the constants of `potential.cpp:12-15` and `thermal_functions.cpp:11-21` (`gpu_model.cpp:14-25`);
- re-derives ConformalBL's `log_v2_`, `cV0_` and `cdV0_` (`potential.cpp:33-35` against `gpu_model.cpp:71, 78-79`);
- reads the bosonic table again and recomputes its edges (`thermal_functions.cpp:62-70` against `gpu_model.cpp:84-92`).

Then `gpu_simulation.cu:597-630` copies `ModelParams` field by field into the device structs.

A new model parameter therefore needs edits in 5 files. This is inherited from `cuda/src`, but the 12 Dec move onto the shared host code was the moment to remove it.

### Remedy

The host model owns its constants, and the GPU reads them:
- one constants header for `kPi` through `kC3`;
- plain constant structs, e.g. `ConformalConstants {g, nZp, nb, nf, log_v2, cV0, cdV0, consistent}`, built once from the config, held by the host class and copied as-is into the device struct;
- `BosonicJ` exposes its coefficients and edges, so the GPU table is built from the table `make_potential` already loaded.

### FP risk: holds only if each constant moves verbatim

Each constant the device receives is spelled the same on both sides today:

| Constant | Host | GPU model reader |
|---|---|---|
| `a_rad` | `potential.cpp:109` | `gpu_model.cpp:61` |
| `log_v2`, `cV0`, `cdV0` | `potential.cpp:33-35` | `gpu_model.cpp:71, 78-79` |
| `kLogAb`, `kC0`–`kC3` | `thermal_functions.cpp:20-21` | `gpu_model.cpp:24-25` |
| Table edges | `thermal_functions.cpp:62-64` | `gpu_model.cpp:90-92` |

Do not unify `kPi * kPi` (`potential.cpp:40, 59, 109`) with `kPi2 = std::pow(kPi, 2)`: MSVC's `pow` is not `x*x`.

Keep the host formulas as they are; then `field_fluid` is untouched. Not built. Only a GPU run can observe the device side.

---

## 4. File size and orchestration: `gpu_simulation.cu` and `run_with`. [refactor]

### Problem

- **File size.** `gpu_simulation.cu` is 918 lines; the retired `cuda/src` version was 884. One more mode the size of `fct_admissible` takes it past 1000. It holds the device layout, 7 kernels, the model copy and the host loop.
- **`run_with`** (`:658-868`, about 210 lines) is one function with 6 capturing lambdas: step, apply_switches, build_graph, launch, elapsed and finish.

Three layouts are kept in step by hand, with no compile-time tie:
- **Work arrays.** `DevWork` has 45 pointers (`:80-99`, uninitialised), counted by `kWorkArrays = 45` (`:102`) and listed again in `slots[]` (`:696-703`). A member left out of `slots[]` stays an uninitialised device pointer. This is the pattern 11 Dec finding 2 removed on the CPU, now on the GPU, and it grew from 29 arrays to 45.
- **Snapshot order.** `DevWork`'s first 8 members must match `fields[]` (`:668-669`) and `snapshot_fields` (`:791`). The bulk copy from `W.phi` (`:850-851`) assumes those 8 arrays are contiguous.
- **Lattice indices.** `gpu_model.cpp:35-47` writes `at(0..11, j)` and `gpu_simulation.cu:680-691` reads `lat[0..11]`, with literal indices on both sides.

### Remedy

- Move the four fct kernels (121 lines now, 81 after finding 1) into `cuda/fct_kernels.cuh`, included in the same translation unit. That needs no `-rdc` and no build change.
- Make the loop a small class whose members replace the captures.
- Tie the layouts at compile time:
```cpp
struct DevWork { double *phi = nullptr, *phidot = nullptr, /* ... */; unsigned long long* fail = nullptr; /* ... */ };
static_assert(offsetof(DevWork, fail) == kWorkArrays * sizeof(double*), "DevWork arrays vs kWorkArrays");
double** const slots[] = {&W.phi, /* ... */};
static_assert(sizeof(slots) / sizeof(slots[0]) == kWorkArrays, "slots[] vs kWorkArrays");
enum LatticeArray { kR, kRp, kMass, kSources, kKinetic, kDerivPlus, kDerivMinus,
                    kAdvDiag, kAdvUp, kAdvDown, kLapUp, kLapDown, kLatticeArrays };  // gpu_model.hpp
```

### FP risk: none

Layout and orchestration only. Not built.

---

## 5. Modularity: two `main()`s with 52 shared lines. [refactor]; one detail [user decision]

### Problem

`src/main.cpp` (91 lines) and `cuda/main.cpp` (141 lines) share 52 lines once the program tag is normalised:
- setup and the start-of-run logs;
- the initial state;
- the fluid-step and eta-schedule logs;
- the cut-count log (`src:74-76` against `cuda:105-107`);
- `write_run_info`, the final line and the catch.

The fct and limiter log lines were each added twice.

### Remedy

`run.cpp` offers `prepare_run(cfg, tag)` and `finish_run(...)`. `prepare_run` needs a hook so the CUDA program can read its own keys before the unused-key warning. Each `main` then keeps only its backend.

### FP risk: none

Not built.

The final line's precision differs: `%.1f s` / `%.3f ms` on the CPU against `%.2f` / `%.4f` on the GPU. Unifying it is a [user decision] if scripts parse that line.

---

## 6. Tooling: `validate.py` cannot compare two current programs, and misses the new branches where they act. [refactor]

### Problem

- **Case table.** `CASES` (`validate.py:48-61`) ties `M2_deflagration` and `M1_eta0.1` to `cpp/`'s `model_preset`. So every current-against-current check needs `--lean-args --only` with a hand-kept list of 7 names. That list is copied into each check script, e.g. `verification/experiments/implicit_source/scripts/default_checks.sh`.
- **Skipped fields.** `compare_info` (`:119-131`) skips `run_info`'s `time_loop` block, so `fct_admissible_cuts` and the scheme flags are never compared.
- **Coverage.** Neither new branch is exercised where it acts:
  - The two conformal cases run at η = 0 (`configs/conformal_BL.cfg:18`), where c = 0 and the source-gradient path computes nothing.
  - No case reaches z < −1.
  - The limiter cuts only in `M2_unstable`'s failing step.
  - I needed η = 3e4 (12000 steps) and η = 1e4 (10000 steps) to reach the stiff branch and the cutting branch.

### Remedy

- A `--current` mode in which both programs get the lean arguments.
- Compare the whole `run_info` less timings and paths.
- Two conformal cases, each about 70 s on the CPU:
  - `consistent_eos=1 eta_over_Tc= eta=3e4 nsteps=12000`;
  - `consistent_eos=1 eta_over_Tc= eta=1e4 nsteps=10000`.

### FP risk: none

Whether to add them to the default run is a [user decision], because of runtime.

---

## Legibility (short)

- **Settings defaults.** `run.hpp:28-34` has the in-class defaults of the `fct=0` set, while the comment says FCT is the default. Finding 2 fixes this.
- **Naming drift.** The key `fct_exp_pre`, the field `Fct::cap` and the comment's "expansion cap" name the same thing, as do `FctParams::c` and `Fct::acoustic`. Renaming fields is a refactor; renaming keys is a [user decision].
- **README line counts are stale.**
  - Totals (`README.md:16-17`): 2025/1608 should be 2040/1610.
  - Per-file table (`:379-391`): `main` 90 → 91; `run` 96+277 → 97+284; `evolution` 76+367 → 78+371; `gpu_simulation` 33+916 → 33+918.
- **Shared build folder.** `build_cuda.ps1:42` puts nvcc's work folder at `%TEMP%\field_fluid_cuda_build` for every build, so two concurrent builds overwrite each other's objects. Name the folder after the output folder.
- **`TimeStep` scratch arrays.** `TimeStep` holds 39 scratch vectors and 2 matrices (`evolution.hpp:62-77`). 8 are FCT-only and pass between `correct_fluxes` and `keep_admissible` as members. An FCT class owning them would make that explicit; `q_low` already goes with finding 1.

---

## Status of the 11 Dec findings

1. Second implementation: fixed. `human_redable/` is the program, and `cpp/` and `cuda/` are frozen references.
2. TimeStep buffers: fixed on the CPU. The same pointer-list pattern is now on the GPU (finding 4).
3. Config: fixed.
4. nZp: fixed.
5. Orchestration: fixed. The CUDA `main` brings back the duplication (finding 5).
6. `validate.py` coupling: fixed. There are new gaps (finding 6).
7. Kept quirk documented: fixed. It is now written out at 7 sites (finding 1).
8. Decomposition: fixed.

The optional tau/Z twin was not adopted, and the twin arrays multiplied:
- CPU: `c_tau`/`c_Z`, `ac_*`, `f_*`;
- GPU: `cT`/`cZ`, `gac*`, `f*`, `Rp*`/`Rm*`.

The `TauZ` type in the shared header is a start. No fixed finding has regressed.

## Against the approval bar

| Criterion | Result |
|---|---|
| Avoidable canonical-helper duplication | Fails (findings 1 and 3) |
| Obvious simplification left undone | Fails (finding 1, built and verified) |
| Flags scattered through shared code | Fails (finding 2) |
| File size | Passes: the largest file is 918 lines. Decompose before the next mode (finding 4) |

- **Blockers:** findings 1 and 2.
- **Next:** findings 3 and 4.
- **Should do:** findings 5 and 6.

---

## Scratch experiments (all outside the project)

### Experiment 1 (finding 1)

Folder: `C:\Users\marek\AppData\Local\Temp\ff_lstable\review_scratch\r1215\`
- Changed sources: `src\step_formulas.hpp`, `src\evolution.cpp`, `src\evolution.hpp`, `src\plasma.hpp`, `cuda\device_physics.cuh`, `cuda\gpu_simulation.cu`. Pristine copies are in `orig\`.
- g++ 15.2 builds:
  - baseline: `bin_orig\field_fluid.exe`; it differs from the project's own build only in 4 header bytes;
  - experiment: `bin_new\field_fluid.exe`.
- nvcc 13.5 + MSVC builds, sm_86 like the project's:
  - baseline: `orig\bin\field_fluid_cuda.exe`;
  - experiment: `bin\field_fluid_cuda.exe`.
- Scripts in `scripts\`: `validate_all.sh`, `validate_msvc_and_stiff.sh`, `validate_scheme.sh`, `validate_cuts.sh`, `validate_stiff2.sh`, `full_compare.py`, `compare_dirs.py`, `npz_same.py`, `sass_diff.py`, `sass_opseq.py`.
- Logs: `validate_exp1.log`, `validate_exp2.log`, `validate_scheme.log`, `validate_cuts.log`, `validate_stiff2.log`.
- Run folders: `work_exp1\`, `work_cuts\`, `work_stiff2\`.
- SASS listings: `sass\`.

### Experiment 2 (finding 2, `Scheme`)

Folder: `C:\Users\marek\AppData\Local\Temp\ff_lstable\review_scratch\r1215s\`, built from the pristine sources:
- `bin\field_fluid.exe`;
- `bin\field_fluid_cuda.exe`;
- run folders in `work\`.

### GPU check for the parent

Run in Git Bash, one command at a time:
```
export PYTHONDONTWRITEBYTECODE=1; PY=/c/Users/marek/AppData/Local/Python/bin/python.exe
V="C:/Users/marek/Dysk Google/Cpp/fluid_plus_field_conformal/human_redable/validate.py"; R=C:/Users/marek/AppData/Local/Temp/ff_lstable/review_scratch
SEVEN="M2_eta0.18 M2_centred_schedule M2_unstable M2_initial_profile conformal conformal_1thread benchmark_g04_nZp80"
$PY "$V" --ref "C:/Users/marek/Dysk Google/Cpp/fluid_plus_field_conformal/cuda/bin/field_fluid_cuda.exe" --lean $R/r1215/bin/field_fluid_cuda.exe --work $R/gpu/g1
$PY "$V" --ref $R/r1215/orig/bin/field_fluid_cuda.exe --lean $R/r1215/bin/field_fluid_cuda.exe --lean-args --only $SEVEN --work $R/gpu/g2
$PY "$V" --ref $R/r1215/orig/bin/field_fluid_cuda.exe --lean $R/r1215s/bin/field_fluid_cuda.exe --lean-args --only $SEVEN --work $R/gpu/g3
$PY $R/r1215/scripts/full_compare.py $R/gpu/g2 $R/gpu/g3
```
- `g1` checks `fct=0` against the frozen GPU reference.
- `g2` and `g3` check the default keys against the baseline, for experiment 1 and experiment 2 respectively.
- The last line compares the full `run_info` of `g2` and `g3`.

Then run the stiff and cutting runs on the GPU with the keys from `scripts\validate_stiff2.sh` and `scripts\validate_cuts.sh`:
- `conformal_BL.cfg consistent_eos=1 eta_over_Tc= eta=30000 nsteps=12000 psteps=2000`;
- `... eta=10000 nsteps=10000 psteps=2500`.

Run both `orig\bin\field_fluid_cuda.exe` and `bin\field_fluid_cuda.exe` (the backend defaults to gpu), then compare the two output folders with `npz_same.py` or `compare_dirs.py`.
