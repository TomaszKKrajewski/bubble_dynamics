# The default fluid step with and without its acoustic dissipation (16 Dec 2026)

This experiment compares today's default fluid step with the same step without the acoustic (Rusanov) dissipation (`fct_acoustic=0`). All other keys are those of the default, given explicitly to both runs: `fct=1 centred_fluxes=1 fct_exp_pre=0.02 fct_admissible=0.5 implicit_source=1 sigma_vacuum=1`.

- Program: `human_redable/bin/field_fluid_cuda.exe`, the build of 15 Dec 2026, md5 487f88bb211a45aa7975bf21caab0035.
- Runs: on the GPU, one after another.
- Keys: each log's scheme line ("acoustic c = 1" or "c = 0") and `run_info.json` confirm them.

The conformal-benchmark runs of 11 Dec 2026 (`../fct_results/benchmark_g04_nZp80/`) had no case with the cap but without the acoustic term: `lo`, `fct`, `fct2` and `fctac`. The Python runs on the M2 benchmark of that day did have it (`cap02`; see "The M2 benchmark in Python" below).

A third variant, the limiter of the `Cflux_corrected_transport.pyx` of 16 Dec 2026 in place of Zalesak's, has a section of its own with its runs and controls: "The limiter of 16 Dec 2026".

## Benchmark g_BL = 0.4, n_Z′ = 80

The setup:
- the cases of `../fct_results/benchmark_g04_nZp80/`, run through `../fct_port/bench_run.py` (config `cuda_lo` plus the keys) and measured with `../fct_port/bench_metrics.py`;
- x1 means dr = 10⁻⁵ GeV⁻¹ and xe means dr = 8·10⁻⁵ GeV⁻¹, with dt = dr/10;
- R = t_end = 0.15 GeV⁻¹, or 0.2 GeV⁻¹ for η = 1200 → 0 GeV.

| case | ξ_w default / without | shock overshoot default / without (plain FCT, 11 Dec build) | shell extrema | ring_max | centre_max (median) |
|---|---|---|---|---|---|
| η = 2000, x1 | 0.71539 / 0.71537 | −0.0016 / +0.0295 (+0.0308) | 0 / 0 | 2.0·10⁻⁴ / 3.9·10⁻⁴ | 0.025 / 0.027 (0.0081 / 0.0099) |
| η = 7000, x1 | 0.58239 / 0.58238 | −0.0020 / +0.0390 (+0.0376) | 0 / 16 | 4.2·10⁻⁴ / 6.0·10⁻⁴ | 0.0059 / 0.034 (0.0025 / 0.0064) |
| η = 1200 → 0 at t = 0.05, x1 | 0.77016 / 0.77015 | −0.0012 / +0.0274 (+0.0199, stopped) | 4 / 0 | 2.5·10⁻⁴ / 3.0·10⁻⁴ | not meaningful (the switch's compression wave reaches the centre) |
| η = 2000, xe | 0.70002 / 0.69998 | −0.0012 / +0.0270 (+0.0426, rarefaction lost) | 0 / 3 | 5.1·10⁻⁴ / 2.0·10⁻³ | 0.036 / 0.023 (0.0035 / 0.0047) |

- Every run reached its end, and the admissibility limiter made no cut in any of them.
- **Shock:** the overshoot is the largest v within 3 widths W before the shock, less the shell level (`bench_metrics.py`).
  - Without the acoustic term the overshoot peaks 3–5 cells behind the default's shock position, and 2–4 cells behind its own (the middle panels of the figure, which align each run on its own shock).
  - Its own front lags the default's by 1–1.5 cells (ξ_shock, the shock's position over t_end, is 0.73057 against 0.73067 at η = 2000).
  - The largest difference between paired final profiles, 0.10–0.19 in v, sits within a cell of the shock (`logs/compare.txt`, "differences"). Away from the shock it is largest at the bubble centre, 0.015–0.045.
- **Where the default is not ahead:**
  - At η = 1200 → 0 its shell has 4 local extrema against none without the term; its largest cell slope there is +0.86, not monotone.
  - On xe the run without the term has the smaller largest |v| at the centre (0.023 against 0.036) and half the interior rms (0.0011 against 0.0021). Its median there is larger (0.0047 against 0.0035).
- **Against plain FCT:** without the acoustic dissipation, today's step still keeps the rarefaction on xe and runs through the η = 0 case. Plain FCT did neither on 11 Dec.
  - It differs from plain FCT in the cap and in the L-stable source step; the limiter made no cut.
- **Against the 11 Dec record:** the default run's ξ_w and shock measures are those of the 11 Dec redesign (`fct2`).
  - Its shell measures differ slightly; at η = 1200 → 0, for example, there are 4 local extrema against 2.
  - The 11 Dec runs had the explicit source step.
- **Figure:** `acoustic_benchmark.png` shows, for the default, the step without the acoustic term and the limiter of 16 Dec, the final profiles, the shock fronts (each run aligned on its own shock) and the largest |v| at the bubble centre over time.

## g_BL = 0.3, n_Z′ = 57, consistent EoS

These runs use the η-scan configuration (`cuda/runs/eta_scan_nZp57/conformal_BL_nZp57.cfg`, `consistent_eos=1`), on x1 to t = 0.1 GeV⁻¹. The η values near 10⁴ and 3·10⁴ include runs within ±0.1 %, because stops at large η can depend on η that finely.

| η [GeV] | default | without the acoustic dissipation |
|---|---|---|
| 2000 | runs; ξ_w 0.96350; 183 edge-steps cut | runs; ξ_w 0.96343; 156 cut |
| 9990, 10 000, 10 010 | 3 of 3 run; ξ_w 0.91324–0.91331 | 3 of 3 stop at steps 10 722–10 732 (t ≈ 0.0107), non-finite τ at nodes 268–271 |
| 29 970, 30 000, 30 030 | 3 of 3 run; ξ_w 0.88622–0.88624 | 3 of 3 stop at steps 16 053–16 394 (t ≈ 0.016), non-finite τ at nodes 347–373 |

- **ξ_w at η = 2000:** no difference seen. There ξ_w compares only to about 2·10⁻⁴, because the walls still accelerate (`../fct_admissible/README.md`).
- **Where the η = 10⁴ run stopped:** at its last snapshot (step 10 000, 722 steps before the stop), node 268 lay 23 nodes ahead of R_w, at φ = 0.18 φ_b and T = 1.28 Tₙ. The stops were not traced further.
- **Earlier restarts:** they found the opposite, because the setup differed. In `../stop_stages/README.md`, 300-step restarts with `fct_acoustic=0` ran or stopped later where that day's step stopped:
  - the restarts started just before the stops at η = 14 985, 15 015, 19 980, 49 950 and 50 000;
  - that day's step had σ_lo without the vacuum energy (`sigma_vacuum=0`);
  - that README lists why the acoustic dissipation keeps the cold node stiff as open.
  - The runs here run from the start with the corrected σ_lo (`sigma_vacuum=1`).

## Summary

- **Wall speeds:** the acoustic dissipation leaves them as they are. On the benchmark ξ_w changes by at most 4·10⁻⁵, and at g_BL = 0.3, η = 2000 no difference is seen.
- **Shock:** without it the shock overshoots by +0.027 to +0.039, as with plain FCT.
- **Shell:** without it the shell oscillates at η = 7000 (16 extrema) and on xe (3 extrema), but not at η = 1200 → 0, where the default has 4.
- **Bubble centre:** the effect is mixed. At η = 7000 the largest |v| there is 5.8 times the default's and its median 2.6 times; on xe the largest is smaller without the term.
- **Robustness:** without it the step stops at g_BL = 0.3, η ≈ 10⁴ and 3·10⁴ (6 of 6 runs), where the default runs (6 of 6).
- **Not run:** finer lattices (x2), other η, and the tracing of the stops.

## The M2 benchmark in Python (11 Dec 2026, the drivers of `../run_fct2.py`)

These are the polynomial model M2 on the verification lattice (δr = 0.02, t = 20), from `../fct_results/summary.csv`. They had no admissibility limiter and the explicit source step. `fct2` is the cap with the acoustic term; `cap02` is the cap without it. Both are on the centred low-order step.

| M2 hybrid | ξ_w | noise rms | centre largest \|v\| | shell ring max | shell extrema |
|---|---|---|---|---|---|
| `fct2`, δr | 0.62527 | 2.3·10⁻⁵ | 0.0011 | 7.7·10⁻⁴ | 0 |
| `cap02`, δr | 0.62517 | 1.0·10⁻⁴ | 0.0031 | 0.0022 | 2 |
| `fct2_dr2`, δr/2 | 0.63081 | 1.9·10⁻⁶ | 0.00097 | 0.0015 | 0 |
| `cap02_dr2`, δr/2 | 0.63074 | 3.2·10⁻⁴ | 0.012 | 0.0059 | 5 |

## The limiter of 16 Dec 2026 (`limiter_1216/`)

The limiter of the `Cflux_corrected_transport.pyx` of 16 Dec 2026 (`limit_fluxes`) was run in place of Zalesak's limiter:

- on the GPU, in today's default step (`fct_limiter=1`; all other keys those of the `ac1` runs);
- in Python on the M2 hybrid, in the redesigned step of 11 Dec (`fct2` of `../run_fct2.py`: centred fluxes, `fct_acoustic` = 1, `fct_exp_pre` = 0.02, the explicit source step, no admissibility limiter).

The file and what changed:

- **The file:** copied byte for byte as `limiter_1216/Cflux_corrected_transport_1216.pyx` (md5 eab3379e435d339fcad2cb6540f82e4a) and built by `scripts/build_limiter_1216.py` outside the project folder. The project's `Cflux_corrected_transport.pyx` of 27 Nov is unchanged.
- **Against the 27 Nov module:** the bounds and ratios (`P_vectors`, `Q_values_plus/minus`, `R_values`) are the same. On the probe's arrays the factors agree on every row from 2 to N − 2 (`logs/probe_limiter_1216.txt`). New are:
  - the OpenMP loops;
  - the subtraction of the limited fluxes from the input matrix inside the function;
  - `apply_sources`, `apply_fluxes` and `check`.

### How it was run

- **When:** once per step, where Zalesak's limiter is: after the time-centred sources (fix B), the centred fluxes and the acoustic dissipation. The admissibility limiter follows it, unchanged.
- **Arguments:** those of `run.py`'s loop:
  - the antidiffusive flux of each edge, A[e, 1] = f_e and A[e + 1, −1] = −f_e. These are in `run.py`'s units, the change of u times the cell volume (`run.py` divides the limited fluxes by `mass_matrix`).
  - τ and Z at t after the low-order sources at t (u − δt G/vol, `run.py`'s EXPERIMENTAL block);
  - v at t;
  - the low-order solution it corrects.
- **Source mismatch:** in `run.py` the (disabled) loop sits before fix B, so the solution it corrects has the same sources as its bounds.
  - Here that solution has the time-centred sources of fix B, and with `implicit_source=1` also the L-stable damping.
  - The bounds keep the sources at t.
  - The control `l1216ex` (explicit source step) removes the second part.
- **Python:** the compiled module itself, through the key `fct_limiter: 1` of `../run_fct2.py`. With `fct_limiter_passes` > 1 it is called again on what the earlier calls left (using its `apply_fluxes`), until its `check()` finds no flux moved.
- **C++ and CUDA:** a port in a test build, `limiter_1216/port.diff` on `human_redable/`'s sources.
  - Keys: `fct_limiter` (0 Zalesak's, 1 that of 16 Dec, 2 none, 3 that of 16 Dec with the weight vol_i, see below), `fct_limiter_rule`, and the environment variable `FF_LIMITER_DUMP`.
  - Every run writes the counts of its factors to its log and `run_info.json`.
  - The project's programs are unchanged (md5s 7a462e58… and 487f88bb…).

### What the .pyx leaves undefined, and the port's rule

| where | in the .pyx | port (rule 0) | rule 1 (`fct_limiter_rule=1`) |
|---|---|---|---|
| R± of node 0 | never computed (its loop starts at node 1) | 0 | 1 |
| U[−1], U[−2] of node 1 | read from memory it never wrote | node 0 (U = r²u = 0) and the mirror image of node 1 | U[0] |
| U[1], U[2] of node N − 1 | left from an earlier node | node N, and u_N at r_{N+1} | as rule 0 |

- **Node 0 in practice:** in every probe and dump the memory of R± at node 0 held 0 or a denormal (10⁻³¹¹ to 10⁻³²²), so edge 0|1 got no antidiffusion.
- **The 27 Nov module** also leaves such a denormal at edge 0|1 (`alpha[1, −1]`), a different one in each process (`logs/probe_limiter_1216.txt`, "old: hash").
- **Determinism:** the two identical M2 runs `lim1216` and `lim1216_again` differ.
  - None of the 20 snapshot pairs agree; |Δv| reaches 0.0035, and 0.0003 at r > 0.5.
  - Their ξ_w agrees to six digits.
  - In an earlier probe, one of three identical calls gave other factors at edges 0|1 and 1|2. In the probe saved in `logs/` (three processes, three calls each) all calls agreed.
  - On the benchmark's dumped arrays, byte-identical in two processes, the compiled function gave edge 1 (nodes 1|2) of τ at step 2000 factor 0 in one and 1 in the other (`logs/crosscheck_limiter_1216.txt` against `logs/crosscheck_limiter_1216_rerun.txt`). Every other edge from 2 to N − 3 agreed.

### Checks of the port

- **Against the compiled function**, on six steps of a CPU run (xe, η = 2000, `FF_LIMITER_DUMP`): the limited fluxes are identical on all 3498 τ and 6002 Z edge-steps with f ≠ 0 from edge 2 to N − 3 (`logs/crosscheck_limiter_1216.txt`). There every factor is 0 or 1.
- **On the M2 probe's arrays** (G = 0), where factors between 0 and 1 occur (122 τ and 116 Z edges; 161 τ edges with the fluxes scaled by 10³, none with 10⁻³): identical on every edge from 2 to N − 3 (`logs/crosscheck_arith_1216.txt`).
- **CPU against GPU** with the limiter (xe, η = 2000, 3750 steps, 3 snapshots): |Δv| ≤ 2.3·10⁻¹², |ΔT|/Tₙ ≤ 1.1·10⁻¹² and |Δφ|/v_t ≤ 4.4·10⁻¹². For the project's programs (the default step, 2500 steps of the same case) the bounds are 4.7·10⁻¹², 4·10⁻¹² and 1.1·10⁻¹¹.
- **Key off:** with `fct_limiter=0` the test build's snapshots are byte-identical to those of `human_redable/bin`:
  - CPU and GPU, 2500 steps on xe;
  - the whole x1 run at η = 2000 (`zal` against `ac1`, 60 of 60 snapshots, `logs/compare.txt`).
- **r²:** the port computes r² as r·r; Cython compiles the .pyx's `r**2` to `pow(r, 2.0)`.
  - With the C library's pow (Python's `math.pow`) the two differ at 1 of the 1876 nodes of xe and 8 of the 15 001 of x1, and at none of the M2 lattice.
  - No limited flux differed in the checks above, but those on the benchmark lattice had factors 0 and 1 only.

### Results

**M2 hybrid** (Python, model M2, η = 0.18 T_c, δr = 0.02 and δr/2, t = 20; `scripts/m2_runs.py`, `scripts/m2_metrics.py`, `logs/m2_metrics.txt`). The reference ξ_w (C++ code, δr/8, `ref8` of `../fct_results`) is 0.63337.

| run | ξ_w δr | ξ_w δr/2 | centre: largest \|v\|, δr | held back, τ / Z, δr |
|---|---|---|---|---|
| Zalesak's limiter (`fct2`, as on 11 Dec) | 0.62527 | 0.63081 | 0.0011 | 0.065 / 0.039 |
| the limiter of 16 Dec (`lim1216`, `lim1216_again`) | 0.65385 | 0.63516 | 0.0045–0.0050 | 0.9985 / 0.9981 |
| the same, called until its `check()` (`lim1216_passes`) | 0.65339 | – | 0.00051 | 0.98 / 0.98 |
| no antidiffusion (`fct_alpha` = 0) | 0.65380 | 0.63516 | 1.7·10⁻⁵ | 1 / 1 |

- **Definitions:** "held back" is Σ|(1 − α) f| / Σ|f| over all edges and steps. "Centre" is the largest |v| at r < 0.25 over the snapshots from t = 5 on.
- **The run without antidiffusion:** with this limiter, ξ_w equals that run's to 5·10⁻⁵ on δr and 1·10⁻⁵ on δr/2. That run is the low-order step of `fct2`, acoustic dissipation included. Only the centre differs.
- **Shell measures:** on δr the shell between the wall and the shock is 4–5 cells wide, too narrow for them. On δr/2 they are those of the run without antidiffusion (`logs/m2_metrics.txt`).
- **Factors on M2:** 91% of the τ edge-steps with f ≠ 0 are cut, and 57% get factor 0. Zalesak's limiter (`fct2`) cuts 40% and gives factor 0 to 38%.
- **`lim1216_passes`** called the limiter 19.8 times per step on average; the most it allowed was 20.
- **Reruns:** those of `fct2` and `fct2_dr2` reproduce the 11 Dec snapshots byte for byte, and the record's metrics to the six digits it was written with.

**Benchmark g_BL = 0.4, n_Z′ = 80** (GPU; measures as in the first table, `logs/compare.txt`): default / the limiter of 16 Dec.

| case | ξ_w | shock overshoot | shell extrema | rarefaction extrema | ring_max | centre_max | held back τ / Z (16 Dec) |
|---|---|---|---|---|---|---|---|
| η = 2000, x1 | 0.71539 / 0.71083 | −0.0016 / +0.018 | 0 / 373 | 0 / 1485 | 2.0·10⁻⁴ / 1.5·10⁻³ | 0.025 / 0.41 | 0.62 / 0.28 |
| η = 7000, x1 | 0.58239 / 0.58537 | −0.0020 / −0.0004 | 0 / 501 | 0 / 191 | 4.2·10⁻⁴ / 4.3·10⁻³ | 0.0059 / 0.39 | 0.29 / 0.17 |
| η = 1200 → 0, x1 | 0.77016 / 0.75995 | −0.0012 / +0.032 | 4 / 0 | 0 / 1931 | 2.5·10⁻⁴ / 9.4·10⁻⁵ | – | 0.98 / 0.59 |
| η = 2000, xe | 0.70002 / 0.69847 | −0.0012 / +0.026 | 0 / 56 | 0 / 149 | 5.1·10⁻⁴ / 0.026 | 0.036 / 0.059 | 0.77 / 0.35 |

- **Runs:** every run reached its end, and the admissibility limiter cut nothing.
- **All-or-nothing:** with the limiter of 16 Dec, the factor was 0 or 1 on all but 7·10⁻⁶ to 1.2·10⁻⁴ of the edge-steps with f ≠ 0 (rows `partial_*`). Zalesak's limiter, in the same x1 run at η = 2000:
  - cuts 45% of the τ edge-steps with f ≠ 0 and gives factor 0 to 43%;
  - leaves 1.6% (τ) and 1.1% (Z) between 0 and 1;
  - holds back 4.6% and 4.7%.

The controls at η = 2000 (`scripts/limiter_1216_controls.sh`):

| run | lattice | ξ_w | shell extrema | rarefaction extrema | centre_max | held back τ / Z |
|---|---|---|---|---|---|---|
| `l1216` | x1 | 0.71083 | 373 | 1485 | 0.41 | 0.62 / 0.28 |
| `l1216r1`: rule 1 | x1 | 0.71052 | 373 | 1128 | 0.48 | 0.60 / 0.28 |
| `l1216ex`: explicit source step | x1 | 0.71094 | 401 | 1289 | 0.48 | 0.68 / 0.29 |
| `zal`: Zalesak's limiter, test build | x1 | 0.71539 | 0 | 0 | 0.025 | 0.046 / 0.047 |
| `l1216` | xe | 0.69847 | 56 | 149 | 0.059 | 0.77 / 0.35 |
| `l1216r1`: rule 1 | xe | 0.69848 | 56 | 149 | 0.060 | 0.77 / 0.35 |
| `l1216ex`: explicit source step | xe | 0.69848 | 56 | 149 | 0.063 | 0.77 / 0.35 |
| `nolim`: no limiter | xe | 0.69986 | 14 | 0 | 0.0045 | 0 / 0 |

- **Rule 1:** ξ_w moves by 3·10⁻⁴ on x1 and 1·10⁻⁵ on xe, and the shell keeps its count of extrema. The paired snapshots differ by up to |Δv| = 0.65 on x1 (0.31 at the end) and 0.053 on xe (0.0036 at the end).
- **Explicit source step:** the oscillations stay (401 shell extrema on x1; the same counts on xe). They do not come from the L-stable part of the source mismatch.
- **No limiter** (`nolim`: every antidiffusive flux added in full after the cap): 14 shell extrema, none in the rarefaction, and 0.0045 at the centre. That is less oscillation than with the limiter of 16 Dec.

**g_BL = 0.3, n_Z′ = 57, consistent EoS** (x1, to t = 0.1):

| η [GeV] | default | the limiter of 16 Dec |
|---|---|---|
| 2000 | ξ_w 0.96350; 183 admissibility cuts | runs; ξ_w 0.96653; 20 017 cuts; held back 0.996 / 0.997 |
| 9990, 10 000, 10 010 | ξ_w 0.91324–0.91331; 2.8·10⁵ cuts | 3 of 3 run; ξ_w 0.92419–0.92425 (upwind scan at 10⁴: 0.92276); 2.0–2.8·10⁵ cuts; held back 0.998 / 0.999 |
| 29 970, 30 000, 30 030 | ξ_w 0.88622–0.88624; 3.7–3.8·10⁵ cuts | 3 of 3 run; ξ_w 0.90186–0.90189 (upwind scan at 3·10⁴: 0.89885); 1.2–1.4·10⁵ cuts; held back 0.998 / 0.999 |

- There the limiter is nearly closed, and all seven runs reach the end, as the default's do; without the acoustic dissipation six of these stop.
- No control with the explicit source step was run at this point.

### Reading of the formulas

Not measured, but they account for the counts above.

- **The weight:** Q = δr · (room of r²u) / r_i², while P sums fluxes that carry the cell volume vol_i ≈ r_i² δr.
  - For the same room, Q/P is therefore δr/vol_i ≈ 1/r_i² times the ratio in Zalesak's units, Q = vol_i · room / r_i². That factor has units: GeV² on the conformal lattices.
  - It exceeds 1 for r < 1. It is at least 44 on the benchmark (r ≤ 0.15 GeV⁻¹; 25 for R = 0.2) and at least 100 at g_BL = 0.3 (r ≤ 0.1). On M2 it falls below 1/9 for r > 3 (r up to 23).
  - So on the conformal lattices Q/P exceeds 1, and R = 1, unless the room is 0 or very small. There the limiter decides whether a correction is applied, not how much of it.
- **The room:** the bounds of node i are its own low-order value, its own value at t after the sources, and a peak estimate from its upwind neighbours. Zalesak's are the low-order values of i − 1, i and i + 1.
  - Where the low-order step moved r²u_i past both its value at t and the estimate, the room on that side is exactly 0.
  - Every edge that pushes further that way gets factor 0.
- **Both together:** on the conformal lattices the factors are 0 or 1. On M2 they are mostly 0 or small, so the run is the one without antidiffusion, except near the centre, where the weight exceeds 1.
- **The corrected weight:** `fct_limiter=3` (vol_i in place of δr) is in the test build; it was not run.

### Summary

- **Scope:** the limiter was called once per step, after fix B.
  - Called once, the limiter of 16 Dec is that of 27 Nov: the same bounds and ratios.
  - What is new in the file (the subtraction from A, `apply_fluxes`, `check`) serves repeated calls. Only the M2 run `lim1216_passes` made them.
- **On the M2 benchmark** the limiter of 16 Dec holds back 99.8% of the antidiffusive flux.
  - The run is the one without antidiffusion: ξ_w 0.6538 on δr, against Zalesak's 0.6253 and the reference 0.6334.
  - Its centre is disturbed more than with Zalesak's limiter (largest |v| 0.0045–0.0050 against 0.0011).
  - Called until its `check()` (`lim1216_passes`), it holds back 98%, ξ_w is 0.6534, and the centre's largest |v| is 0.00051, below Zalesak's.
- **On the conformal benchmark** its factors are 0 or 1, and the runs oscillate:
  - 56–501 local extrema in the shell in three of the four cases, where the default has none (none at η = 1200 → 0, where the default has 4);
  - 149–1931 in the rarefaction, and at the centre |v| up to 0.41 at η = 2000 and 0.39 at η = 7000 on x1 (default: 0.025 and 0.0059);
  - on xe, more than with no limiter at all.
  - ξ_w moves by −0.010 to +0.003.
- **At g_BL = 0.3** it is nearly closed, and all seven runs reach t = 0.1, with ξ_w 0.003–0.016 above the default's.
- **Determinism:** the .pyx reads memory it never wrote at nodes 0, 1 and N − 1, so two identical Python runs differ. The port fixes a rule there; the other rule moves ξ_w by 3·10⁻⁴ on x1.
- **Not run:** several calls per step on the conformal lattices (the port has no passes loop), the corrected weight (`fct_limiter=3`), the limiter before fix B as in `run.py`'s loop, and finer lattices.

## Files

| file | content |
|---|---|
| `scripts/pairs.sh` | the paired runs: benchmark x1 at η = 2000, 7000 and 1200 → 0; xe at η = 2000; g_BL = 0.3 at η = 2000, 10⁴ and 3·10⁴ |
| `scripts/ens.sh` | both variants at the η given (here 9990, 10 010, 29 970 and 30 030) |
| `scripts/compare.py` | the tables: benchmark measures next to the 11 Dec record (with the limiter of 16 Dec, its counts, and at η = 2000 its controls), the g_BL = 0.3 runs, all g_BL = 0.3 runs (`ens`), and the differences between paired snapshots |
| `scripts/plot.py` | `acoustic_benchmark.png`, all three variants |
| `logs/pairs_status.txt`, `logs/ens_status.txt` | each run's result line, with the times removed |
| `logs/compare.txt` | the output of `compare.py` |
| `limiter_1216/Cflux_corrected_transport_1216.pyx` | the file of 16 Dec 2026, byte for byte, under a module name of its own |
| `limiter_1216/port.diff` | the port to C++ and CUDA: `diff -ruN` of `human_redable/`'s `src/` and `cuda/` against the test build |
| `scripts/build_limiter_1216.py` | builds the module (Cython, MSVC, OpenMP) into `%TEMP%\ff_lstable\pyx\lib` |
| `scripts/probe_limiter_1216.py` | both modules (27 Nov and 16 Dec) on the same arrays from an M2 snapshot, with a hash of the factors of each call |
| `scripts/crosscheck_limiter_1216.py` | the port's limited fluxes, dumped by the test build (`FF_LIMITER_DUMP`), against the compiled function |
| `scripts/crosscheck_arith_1216.py`, `scripts/crosscheck_arith_1216.cpp` | the port's formulas (compiled with g++ from the test build's sources) against the compiled function, on the M2 probe's arrays |
| `scripts/m2_runs.py`, `scripts/m2_metrics.py` | the M2 runs of `../run_fct2.py` and their measures |
| `scripts/limiter_1216.sh`, `scripts/limiter_1216_controls.sh` | the GPU runs with the test build, and the controls |
| `logs/limiter_1216_status.txt` | each of those runs' result line, with the times removed |
| `logs/m2_metrics.txt`, `logs/probe_limiter_1216.txt`, `logs/crosscheck_limiter_1216.txt`, `logs/crosscheck_arith_1216.txt` | the outputs of those scripts |
| `logs/crosscheck_limiter_1216_rerun.txt` | the same cross-check on a second dump of the same run (the README's command, in another process) |

## Reproducing

- The scripts take the program from a copy in `%TEMP%\ff_lstable\acoustic\build\cuda\bin` and write to `%TEMP%\ff_lstable\acoustic`.
- The snapshots stay there and are not part of the project folder.

From the project root (bash; Python with numpy, scipy, matplotlib):

```
mkdir -p $TEMP/ff_lstable/acoustic/build/cuda/bin
cp human_redable/bin/field_fluid_cuda.exe $TEMP/ff_lstable/acoustic/build/cuda/bin/
bash verification/experiments/fct_acoustic/scripts/pairs.sh
bash verification/experiments/fct_acoustic/scripts/ens.sh 9990 10010 29970 30030
python verification/experiments/fct_acoustic/scripts/compare.py > verification/experiments/fct_acoustic/logs/compare.txt
python verification/experiments/fct_acoustic/scripts/plot.py verification/experiments/fct_acoustic/acoustic_benchmark.png
```

The limiter of 16 Dec 2026, in the same way (also Cython and MSVC for the module, g++ for `crosscheck_arith_1216.py`). The test build is `human_redable/`'s sources with `port.diff`, built in a copy outside the project folder:

```
T=$TEMP/ff_lstable/pyx/hr
TM=$(cygpath -m "$TEMP")
mkdir -p $T $TEMP/ff_lstable/pyx/build/cpp/bin $TEMP/ff_lstable/pyx/build/cuda/bin $TM/ff_lstable/pyx/cpu_check/dump
cp -r human_redable/src human_redable/cuda human_redable/build.ps1 human_redable/build_cuda.ps1 $T/
(cd $T && patch -p1 --binary < "$OLDPWD/verification/experiments/fct_acoustic/limiter_1216/port.diff")
(cd $T && powershell -NoProfile -ExecutionPolicy Bypass -File build.ps1)
(cd $T && powershell -NoProfile -ExecutionPolicy Bypass -File build_cuda.ps1)
cp $T/bin/field_fluid.exe $TEMP/ff_lstable/pyx/build/cpp/bin/
cp $T/bin/field_fluid_cuda.exe $TEMP/ff_lstable/pyx/build/cuda/bin/
bash verification/experiments/fct_acoustic/scripts/limiter_1216.sh
bash verification/experiments/fct_acoustic/scripts/limiter_1216_controls.sh
python verification/experiments/fct_acoustic/scripts/build_limiter_1216.py
python verification/experiments/fct_acoustic/scripts/m2_runs.py
python verification/experiments/fct_acoustic/scripts/m2_metrics.py > verification/experiments/fct_acoustic/logs/m2_metrics.txt
for n in 1 1 8; do echo "=== process with OMP_NUM_THREADS=$n"; OMP_NUM_THREADS=$n python verification/experiments/fct_acoustic/scripts/probe_limiter_1216.py; done > verification/experiments/fct_acoustic/logs/probe_limiter_1216.txt
python verification/experiments/fct_acoustic/scripts/crosscheck_arith_1216.py > verification/experiments/fct_acoustic/logs/crosscheck_arith_1216.txt
FF_LIMITER_DUMP="$TM/ff_lstable/pyx/cpu_check/dump;1,100,1000,2000,3000,3750" $T/bin/field_fluid.exe cuda/runs/benchmark_g04_nZp80/conformal_BL_g04_nZp80.cfg eta=2000 R=0.15 dr=8e-05 dt=8e-06 t_max=0.03 psteps=1250 fct_limiter=1 output_dir=$TM/ff_lstable/pyx/cpu_check/lim1
python verification/experiments/fct_acoustic/scripts/crosscheck_limiter_1216.py $TM/ff_lstable/pyx/cpu_check/dump 0.15 8e-05 8e-06 > verification/experiments/fct_acoustic/logs/crosscheck_limiter_1216.txt
```

The dump folder must exist before the run; `TM` is `%TEMP%` with forward slashes, since the Windows program gets the path inside `FF_LIMITER_DUMP` as it is. `compare.py` and `plot.py` above then read the new runs as well.
