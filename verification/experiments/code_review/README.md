# Code review of 15 December 2026

The code of `human_redable/` was reviewed again on 15 Dec 2026, with the rubric of the review of
11 Dec 2026: the "thermo-nuclear code quality review" skill of the Cursor team kit
(`github.com/cursor/plugins`, `cursor-team-kit/skills/thermo-nuclear-code-quality-review`), which asks
for code judo (the change that removes code), no avoidable duplication, no flags scattered through
shared code, no file over 1000 lines, clear boundaries and legible names. An agent separate from the one
that wrote the code made the review. It read the code, built its two main remedies in scratch copies
outside the project and checked them there; its report is `review_report.md`.

Reviewed: `human_redable/src` (20 files, 2040 lines), `human_redable/cuda` (6 files, 1610 lines),
`validate.py`, `build.ps1` and `build_cuda.ps1`, as they were on 14 Dec 2026 at 21:41.

## Findings

The eight findings of 11 Dec 2026 were found fixed. The new ones (1 and 2 applied first, with `review.diff`;
3-6 later the same day, with `review_3to6.diff`):

| | finding | kind | done |
|---|---|---|---|
| 1 | Every per-node formula added since 11 Dec was written twice, once for the CPU and once for the GPU: the L-stable source step (`source_gradient`, `low_order_damping`, `stiff_correction`), the acoustic coefficient, the expansion cap, prelimiting, Zalesak's ratios and factor, the admissibility factor. Since the CPU and the GPU agree only to rounding, nothing would notice a slip in one copy. The CPU step also computed the L-stable step in two extra passes, which the GPU fuses into its kernels. | refactor, blocker | applied |
| 2 | The fluid step's four keys travelled as separate flags through six files: four `Settings` members (with defaults that contradict their comment), a seven-argument `TimeStep` constructor, a GPU copy of `Fct` (`FctParams`, with `acoustic` renamed `c`), three bare kernel flags and a check that could never fire. | refactor, blocker | applied |
| 3 | `field_fluid_cuda` reads the model a second time (`cuda/gpu_model.cpp`): its 13 keys, the constants of `potential.cpp` and `thermal_functions.cpp`, and the bosonic table. A new model parameter needs edits in five files. | refactor | applied |
| 4 | `cuda/gpu_simulation.cu` holds the device layout, seven kernels, the model copy and the host loop; `run_with` is one function of about 210 lines with six lambdas; the 45 work arrays, the snapshot order and the 12 lattice arrays are kept in step by hand. | refactor | applied |
| 5 | The two `main()` functions share 52 lines. | refactor | applied |
| 6 | `validate.py` cannot compare two current programs without `--lean-args --only` and a list of seven cases, skips `run_info.json`'s `time_loop`, and has no case where the stiff branch of the L-stable step or the admissibility limiter act. | refactor | applied |

Legibility: the README's line counts were stale (now updated); `build_cuda.ps1` puts nvcc's work folder
at `%TEMP%\field_fluid_cuda_build` for every build, so two builds at once would overwrite each other's
files (open); `TimeStep` keeps 39 scratch vectors, eight of them for the flux-corrected transport only
(open; `q_low` went with finding 1). Seen while applying finding 5, which kept the logs as they were:
`initial_field()` and the CPU's `evolve()` (`src/run.cpp`) tag their lines `[field_fluid]` in
`field_fluid_cuda` too: the initial profile's line on either backend, the progress lines with `backend=cpu`
(open).

For the user to decide, since they change keys, outputs, results or the run time of the tests:

- retiring `sigma_vacuum = 0` (the variant that stops in 5 of 9 runs at η = 1.5·10⁴–5·10⁴ GeV);
- renaming keys whose names drifted from the code (`fct_exp_pre` is the expansion cap);
- one format for the last log line of both programs (`%.1f s` and `%.3f ms` against `%.2f` and `%.4f`),
  if no script reads it;
- adding the two long conformal cases of finding 6 (`validate.py --current --long`: 12 000 and 10 000
  steps on the conformal lattice) to its default run;
- sharing whole stages of the step between the CPU and the GPU. That would delete most of the kernels'
  bodies, but it is not bit-neutral: the older formulas use `ipow` on the GPU and `std::pow` on the CPU,
  the CPU applies a stored matrix where the GPU builds its rows, and the end rows are written
  differently.

## What was applied (`review.diff`)

Findings 1 and 2, merged from the reviewer's two experiments (each was built from the sources of
14 Dec; they overlap in three files). Neither changes a result.

- `src/step_formulas.hpp` (new, 139 lines): the formulas of finding 1, compiled by g++, MSVC and nvcc
  (`__host__ __device__` under nvcc), with every expression in its old order and grouping, and `max2`,
  `min2`, which behave like `std::max`, `std::min` and the GPU's former `dmax`, `dmin` (the same argument
  wins on ties and NaN). `lorentz_gamma` and `pressure_enthalpy` moved there from `plasma.hpp`.
  `source_gradient` takes the T-derivatives instead of the potential, so that the CPU's and the GPU's
  potentials can both feed it. `evolution.cpp`, `device_physics.cuh` and `gpu_simulation.cu` call it,
  and their own copies, `dmax`/`dmin` and the `q_low` array are gone.
- `evolution.cpp`: the L-stable step's two passes are merged into the low-order loop and fix B's loop,
  so that the CPU step has the shape of kernels 2 and 3. The low-order loop now runs on all threads
  (OpenMP, for N > 2048) with every set of keys, `fct = 0` included; the nodes are independent, so the
  results do not depend on the threads (`conformal_1thread` checks this).
- `struct Scheme {centred_fluxes, fct, implicit_source, sigma_vacuum}` (`evolution.hpp`), set with its
  defaults and checks by `read_scheme` (`run.cpp`). `Settings` holds one, `TimeStep` takes one, and the
  GPU kernels take it (or its `Fct`) by value. `FctParams`, the GPU's unreachable check and the bare
  flags are gone.

Lines (blank and comment lines included; code lines in brackets): `src` 2040 (1578) → 2090 (1604),
21 files; `cuda` 1610 (1313) → 1533 (1242). The largest file, `gpu_simulation.cu`, went from 918 to
861 lines.

`review.diff` is against the sources of 14 Dec 2026: in a copy of `human_redable` as it was after findings 1
and 2, `patch -R -p1 < review.diff` gives them back (after findings 3-6, reverse `review_3to6.diff` first). The
older diffs in `verification/experiments` apply to the sources of 14 Dec, so since 15 Dec 2026 their chain
starts by reversing these two (`../stop_stages/scripts/install_extra_checks.sh`).

## Tests

On 15 Dec 2026, after the change, with both programs rebuilt by `build.ps1` and `build_cuda.ps1` (g++
15.2.0 of MSYS2; nvcc 13.5 with MSVC 19.44, as before), against the frozen programs, the test port and
the builds of 14 Dec 2026 kept in `%TEMP%\ff_lstable\pre_review_20261215\bin` ("before the review").
`scripts/release_checks.sh cpu` (`field_fluid`, and `field_fluid_cuda` with `backend=cpu`) and
`scripts/release_checks.sh gpu` (`field_fluid_cuda` on the GPU) make the checks; their output is
`logs/release_checks_cpu.txt` and `logs/release_checks_gpu.txt`. "Identical" means: in 1–3
(`validate.py`), the same bytes in every array of every file both programs write, and the same status,
steps and critical bubble in `run_info.json`; in 5 and 6 (`../stop_stages/scripts/compare_snapshots.py`),
the same bytes in every array of every snapshot, and in 5 the same count of edge-steps cut by the
admissibility limiter (`fct_admissible_cuts` in `run_info.json`).

| | check | `field_fluid` | `field_fluid_cuda` on the GPU | `field_fluid_cuda`, `backend=cpu` |
|---|---|---|---|---|
| 1 | against `cpp/` and `cuda/`, `fct = 0`, nine cases | identical | identical | identical |
| 2 | against the test port: the redesign, the redesign without the cap, plain FCT (nine cases each) | identical | identical | |
| 3 | against the programs before the review, seven cases, the same keys to both: none, `implicit_source=0`, the redesign without the limiter, without the cap, plain FCT (these three with `implicit_source=0`), `fct=0 centred_fluxes=1`, `fct=0 implicit_source=1`, `fct=0`, `implicit_source=1 sigma_vacuum=0` | identical | identical | identical (none, `implicit_source=1 sigma_vacuum=0`, `fct=0 implicit_source=1`) |
| 4 | the values resolved for the ten sets of keys of 14 Dec (`../implicit_source/logs/default_checks.txt`) | as then | as then | |
| 5 | `configs/conformal_BL.cfg consistent_eos=1 eta_over_Tc=`, both programs run now: η = 3·10⁴ GeV for 12 000 steps, where the stiff branch of the L-stable step (z < −1) acts, and η = 10⁴ GeV for 10 000 steps | identical; 3819 and 28 895 cuts | identical; 3819 and 28 895 cuts | identical; 3819 and 28 895 cuts |
| 5 | the runs of 14 Dec on the same point (`cuda/runs/eta_scan_nZp57/conformal_BL_nZp57.cfg consistent_eos=1`): η = 10⁵ GeV to step 3000 on 8 threads; on the GPU to t = 0.1, η = 10⁴ and 100 050 GeV, and 1.5·10⁴ GeV with `implicit_source=1 sigma_vacuum=1` (now the default) | identical (6 snapshots; no cuts in either) | identical (100 snapshots each); 276 287, 125 049 and 337 539 cuts | |
| 6 | the three configurations of `configs` to their end, without keys, against the runs of 14 Dec | identical | identical | |
| 7 | the keys the scan scripts pass (`../implicit_source/scripts/scan_pins_check.py`) | | | as on 15 Dec before the review (`../implicit_source/logs/scan_switch_check.txt`) |

That the stiff branch acts in the first run of 5 is the reviewer's finding (`review_report.md`):
`sigma_vacuum`, which enters only through that branch, changes the run's last snapshot.

Also:

- `scripts/stage_gate.sh A` (`logs/stage_gate_A.txt`), after finding 1 alone: `field_fluid` against
  `cpp/` and, for five sets of keys, against the program before the review; `field_fluid_cuda` with
  `backend=cpu` against `cuda/` and the program before; and the first two runs of 5 with `field_fluid`
  and with `field_fluid_cuda` (`backend=cpu`): identical, with the same cut counts.
- The patch chain (`../stop_stages/scripts/install_extra_checks.sh`, `logs/install_extra_checks.txt`):
  `review.diff` reverses on the sources; after that the older diffs apply or reverse as on 14 Dec, without
  fuzz or offsets. Both programs still refuse `implicit_source=0 sigma_vacuum=1` (exit code 2).
- The GPU code (`cuobjdump -sass`, against the build before the review): of the 11 kernels, six are the
  same instruction for instruction (`step_part1` and `fct_apply` for both models, `fct_flux`,
  `fct_ratio`). In the other five (`fct_limit`, and `step_part2` and `step_part3` for both models) the
  compiler arranged the code differently: the same double-precision operations, apart from register
  names and register-reuse hints, partly in another order; the new code has up to 16 more instructions
  of other kinds. The GPU runs above show that the results did not change.
- The shared copy (`logs/shared_copy_checks.txt`): the zip of `docs/make_share_zip.py`, unpacked into an
  empty folder and built there with its own scripts. Its `validate.py` gives identical results in all
  nine cases, and its programs give results bit-identical to the project's (`polynomial_M2` to its end
  and `conformal_BL` for 2000 steps with `field_fluid`; `polynomial_M2` to its end and `conformal_BL`
  for 500 steps with `field_fluid_cuda` and `backend=cpu`); its GPU code is the project's, instruction
  for instruction.

Another program used the GPU throughout, and the CPU checks ran alongside the GPU checks, so the times
per step in the logs mean nothing.

## Findings 3-6 (`review_3to6.diff`)

Applied later on 15 Dec 2026, at the user's request, one finding per build, each checked before the next
(Tests of findings 3-6, below). None of them changes a result, an instruction of the GPU code or a line of
the logs.

- **3, the model read once.** `Potential::constants()` (`src/potential.hpp`, `.cpp`) gives what the GPU's
  potentials take: the five constants of the polynomial model, or those of the conformal model with the
  constants of the bosonic J and its table (`BosonicJ::constants()` and `coefficients_and_edges()`,
  `src/thermal_functions.hpp`, `.cpp`), taken from the host potential's own members, so that the GPU starts
  from the host's numbers. `PolynomialDevice` and `ConformalDevice` (`cuda/device_physics.cuh`) are built on
  these structs, and `polynomial_device` and `conformal_device` there fill them; `evolve_gpu` takes the
  `Potential`. `cuda/gpu_model.hpp` and `.cpp`, which read the model's keys and the table a second time and
  computed the constants again, are gone: a model's constants are now computed in `potential.cpp` alone.
- **4, the GPU's time loop.** `cuda/gpu_simulation.cu` (861 lines) is split in three: `step_kernels.cuh`
  (455 lines: the lattice and the work arrays as the kernels see them, and the three kernels of every step)
  and `fct_kernels.cuh` (101 lines: the four kernels of the flux-corrected transport), both moved byte for
  byte, and `gpu_simulation.cu` (428 lines), the host side. `run_with`, about 210 lines with six lambdas, is
  the class `TimeLoop`, whose member functions are the lambdas (`step`, `apply_switches`, `build_graph`,
  `launch`, `elapsed`, and `finish`, now `read_back`) and the end of a segment (`segment_end`). The 12
  lattice arrays are named by an enum (`kR` ... `kLaplDown`), used where they are copied to the GPU and where
  the kernels' pointers to them are set; the 45 work arrays by a table of the members of `DevWork`
  (`kWorkMembers`), from which their pointers are set; and the snapshot's eight arrays by `snapshot_fields`.
  Two `static_assert`s refuse to compile a table that misses or repeats a member of `DevWork`, or whose first
  eight are not phi, phidot, psi, v, T, P, tau, Z, the order in which `snapshot_fields` reads them back.
- **5, the two `main()`s.** The class `Run` (`src/run.hpp`, `.cpp`) takes the steps the two programs share,
  in their order: the potential and the settings; the warning of unused keys, the threads, the lattice, the
  output folder, the first lines of the log and the initial state; the log's line on the time loop; and the
  end (the admissibility limiter's line, `run_info.json`, the last line and the exit code). `src/main.cpp`
  went from 91 to 58 lines, `cuda/main.cpp` from 141 to 105. The last line keeps each program's format
  (`Run::finish` takes the number of decimals).
- **6, `validate.py`.** `--current` compares two builds of the lean version, `--ref` being the other one:
  both get the same arguments (the benchmarks M1 and M2 of `configs`, the default fluid step), and
  `run_info.json` is compared whole, apart from the times, the output folder and the threads of
  `conformal_1thread`; each case's line gives the admissibility limiter's cut count. `--long` (with
  `--current`) adds `conformal_stiff` and `conformal_limiter`, the two runs of check 5 that are run there and
  then (3819 and 28 895 cuts). Without `--current` it runs as before.

Lines (blank and comment lines included; code lines in brackets): `src` 2090 (1604) → 2226 (1709), 21
files; `cuda` 1533 (1242) → 1491 (1191), 6 files (`gpu_model.hpp` and `.cpp` out, `step_kernels.cuh` and
`fct_kernels.cuh` in); `validate.py` 180 → 245. `src` took over what `gpu_model.cpp` and the two `main()`s
did (`constants()`, `Run`), with comments; the largest file is now `step_kernels.cuh`, with 455 lines.

`review_3to6.diff` is `diff -ruN` of `src`, `cuda` and `validate.py`, from the sources after findings 1 and 2
to those after findings 3-6. In a copy of `human_redable`, `patch -R -p1 < review_3to6.diff` gives the
sources after findings 1 and 2 back, the new files removed and the deleted ones restored; applied to those,
it gives the current ones.

### Tests of findings 3-6

On 15 Dec 2026, with the same compilers, against the frozen programs and against the build of 15 Dec 03:21,
after findings 1 and 2 (kept in `%TEMP%\ff_lstable\pre_findings36_20261215\bin`, "before findings 3-6").
"Identical" means what it means above; with `validate.py --current`, also the same `run_info.json` apart from
the times and the same cut counts.

- After each finding and on the final build (`scripts/stage_gate_2.sh`): `field_fluid_cuda` on the GPU after
  3, 4, 5 and finally (`logs/stage_gate_3_gpu.txt`, `stage_gate_4_gpu.txt`, `stage_gate_5_gpu.txt`,
  `stage_gate_final_gpu.txt`); `field_fluid` and `field_fluid_cuda` with `backend=cpu` after 3 and finally
  (`logs/stage_gate_3_cpu.txt`, `stage_gate_final_cpu.txt`; finding 4 changed only the GPU's side, and after
  finding 5 `log_diff.sh` gave the same for all 17 invocations of `field_fluid`, a run not kept in a log).
  Each time:
  - (with the GPU's checks) the GPU code the same instruction for instruction, all 11 kernels
    (`scripts/sass_compare.py`);
  - the nine cases of `validate.py` against `cpp/` and `cuda/` (`fct = 0`): identical;
  - `validate.py --current --long` against the build before findings 3-6: identical in all 11 cases (3819 and
    28 895 cuts in the long ones); on the GPU also with `graph_steps = 0` and `7` (two cases each);
  - `scripts/log_diff.sh`: the same stdout, stderr, exit code, `run_info.json` (the times masked) and `.npz`
    files in every invocation, 17 of `field_fluid`, 20 of `field_fluid_cuda` with `backend=cpu` and 19 on the
    GPU: the usage (no arguments, `--help`, `-h`), the errors and warnings of the configuration (a missing
    file, unused, refused and missing keys, an unknown model, a lattice too small; on the GPU a block size
    that is not a multiple of 32), runs with snapshots, the eta schedule, `last_snapshots` and progress
    lines, an initial profile, a run that fails, and `field_fluid_cuda`'s own (an unknown backend,
    `--device-info`; on the GPU `graph_steps = 0` and 7).
- The constants the GPU's potentials take (`scripts/dump_constants.ps1`, `logs/dump_constants.txt`), printed
  in hexadecimal by a program built once from the sources before finding 3 and once from the current ones: the
  same, bit for bit, for eight configurations (the three of `configs`, `conformal_BL.cfg` with
  `consistent_eos = 1`, the eta-scan and benchmark points, and one point of each model with every key of the
  model changed).
- Finding 4's checks at compile time (`scripts/layout_asserts.ps1`, `logs/layout_asserts.txt`):
  `step_kernels.cuh` as it is compiles, and four broken copies are refused with the check's message (a member
  listed twice, a member left out, a member added to `DevWork`, two of the snapshot's arrays swapped).
- `validate.py` (`scripts/validate_modes.sh`, `logs/validate_modes.txt`): the invocations of the earlier check
  scripts (against `cpp/`, against the program before the review, against the test port) give the same lines
  as with `validate.py` before the change, the times masked; `--current --long` finds the build of 15 Dec 03:21
  and the program before the review identical in all 11 cases; it reports the differences it should, each with
  exit code 1 (`implicit_source=1 sigma_vacuum=0` given to one program in the stiff case: 8 arrays and the cut
  count differ, 3819 against 3295; a key that changes no array, `progress_every`: `run_info.json`'s
  configuration; `cpp/` as `--ref`: its `run_info.json`); and it refuses four invalid invocations with exit
  code 2.
- The release checks again, on the final build (`scripts/release_checks.sh`, `logs/release_checks_2_cpu.txt`,
  `release_checks_2_gpu.txt`): the same lines as on their first run, the times masked, so the table of Tests
  holds for the final build too.
- The patch chain (`../stop_stages/scripts/install_extra_checks.sh`, `logs/install_extra_checks.txt`):
  `review_3to6.diff` and then `review.diff` reverse on the sources, and the older diffs apply or reverse as
  before; both programs still refuse `implicit_source=0 sigma_vacuum=1` (exit code 2).
- The shared copy (`scripts/shared_copy_checks.sh`, `logs/shared_copy_checks_2.txt`): a zip of
  `docs/make_share_zip.py` made from the same sources as `share/fluid_plus_field_conformal_2026-12-15b.zip`
  (which differs from it only in the notes: `human_redable/README.md`, `../implicit_source/README.md`, this
  folder's README and two of its logs, `docs/code_summary.pdf`), unpacked into an empty folder. It holds the files of findings 3-6 and not the
  deleted ones, and no executables, run data or LaTeX sources; its four build scripts built the programs
  without errors. Its `field_fluid` and `cpp/`'s differ from the project's builds in the time stamp and
  checksum of the executable's header only; its CUDA programs in the names that nvcc and MSVC gave to
  anonymous namespaces (and, in `cuda/`'s, in two short pieces of host code in another order), with the GPU
  code the same instruction for instruction. Its `validate.py` gives identical
  results in the nine cases, for its `field_fluid` against its `cpp/` and for its `field_fluid_cuda` against
  its `cuda/` (`backend=cpu`), and with `--current` its programs give results identical to the project's:
  the nine cases with `field_fluid` and with `field_fluid_cuda`'s CPU loop, and the eleven of `--long` on the
  GPU.

As in the first round, another program used the GPU throughout and these checks ran alongside each other, so
the times in their logs mean nothing.

## Files

- `review_report.md`: the reviewer's report. The scratch experiments it names are outside the project
  (`%TEMP%\ff_lstable\review_scratch`) and are not kept with it.
- `review.diff`: the change (`diff -ruN` of `src` and `cuda`, 14 Dec 2026 → 15 Dec 2026).
- `scripts/stage_gate.sh A` → `logs/stage_gate_A.txt`: the CPU checks after the first of the two steps
  of applying it (finding 1), before the second (finding 2), which `release_checks.sh` checked with the
  rest.
- `scripts/release_checks.sh cpu|gpu` → `logs/release_checks_cpu.txt`, `logs/release_checks_gpu.txt`
  (Tests; the times per step in them mean nothing).
- `logs/install_extra_checks.txt`: `../stop_stages/scripts/install_extra_checks.sh` after the change,
  run again after findings 3-6.
- `logs/shared_copy_checks.txt`: the checks of the first shared copy (Tests),
  `share/fluid_plus_field_conformal_2026-12-15.zip`.

Findings 3-6:

- `review_3to6.diff`: the change (`diff -ruN` of `src`, `cuda` and `validate.py`, after findings 1 and 2 →
  after findings 3-6).
- `scripts/stage_gate_2.sh LABEL cpu|cuda_cpu|gpu` → `logs/stage_gate_LABEL_cpu.txt`, `_gpu.txt`: the checks
  after each finding (3, 4, 5) and on the final build (`final`), against the build before findings 3-6 and the
  frozen programs. It calls `scripts/sass_compare.py OLD.exe NEW.exe` (the GPU code of two builds, kernel by
  kernel) and `scripts/log_diff.sh OLD.exe NEW.exe cpu|gpu` (two builds compared by all they print and write,
  invocation by invocation).
- `scripts/dump_constants.cu`, `dump_constants.ps1` → `logs/dump_constants.txt`: the constants the GPU's
  potentials take, from the sources before finding 3 and from the current ones.
- `scripts/layout_asserts.ps1` → `logs/layout_asserts.txt`: finding 4's checks at compile time.
- `scripts/validate_modes.sh` → `logs/validate_modes.txt`: `validate.py` before and after finding 6.
- `scripts/release_checks.sh cpu|gpu` → `logs/release_checks_2_cpu.txt`, `logs/release_checks_2_gpu.txt`:
  the release checks again, on the final build.
- `scripts/shared_copy_checks.sh ZIP` → `logs/shared_copy_checks_2.txt`: the checks of the second shared
  copy, `share/fluid_plus_field_conformal_2026-12-15b.zip`.
