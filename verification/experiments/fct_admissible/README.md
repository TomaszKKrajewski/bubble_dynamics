# Admissibility limiter for the redesigned FCT (13 Dec 2026; in the programs since then)

The redesigned FCT, the default fluid step of `human_redable/` since 12 Dec 2026, stopped on the g_BL = 0.3,
n_Z′ = 57 point with `consistent_eos = 1` for η ≥ 2000 GeV. `human_redable/README.md` (Fluid step, "The stop
on the g_BL = 0.3 point") gives the cause at η = 2000. This folder keeps the prototype of the fix, its tests,
and the checks of its adoption.

**Since 13 Dec 2026 the limiter is in both programs** (`fct_admissible`, 0.5 by default with `fct = 1`). The
results below were made with the prototype; the programs reproduce it bit for bit (Adoption, below).

**The stops that remain at η = 1.5·10⁴–3·10⁴ GeV, the η tried, are the stability limit of the explicit
field-source step** (λdt = −2), which the upwind step reaches too, at η = 7·10⁴. See "The stop at large
η", below. (A run at 100 050 on 14 Dec 2026 stopped later, near the centre, not traced:
`../implicit_source/README.md`, The default.) Since 13 Dec 2026 an L-stable source step is in the
programs as the key `implicit_source`, on by default with `fct = 1` since 14 Dec 2026
(`../implicit_source/README.md`). Every run in this folder has the explicit source step: with the
programs since then, `implicit_source=0`. With the key as installed on 13 Dec, the upwind step runs
η = 7·10⁴ and 10⁵ with dt, and the default scheme 3·10⁴, 7·10⁴ and 10⁵. At 1.5·10⁴, 2·10⁴ and 5·10⁴
the default scheme still stops in 5 of 9 runs, later, through the key's low-order damping and the
explicit predictor (`../stop_stages/README.md`). With the damping's rate corrected, in scratch builds,
all 9 reached t = 0.1; both programs have that correction since 14 Dec 2026 as the key
`sigma_vacuum`, which `implicit_source=1` turns on by default.

## The limiter

A plasma state (T > 0, |v| < 1) exists only while q = τ − V₀(φ) − |Z| > 0. The limiter acts after
Zalesak's limiter, on edges e = (j, j + 1):

- f(j) = 1 if q_half ≥ κ q_low; (1 − κ) q_low / (q_low − q_half) otherwise; 0 if q_low ≤ 0.
- q_low is q of the node before the antidiffusive fluxes (V₀ at φ(t + dt)).
- q_half is q of the node after n times the edge's flux, with n = 2 for interior nodes and 1 at the ends.
- Both limited fluxes of edge e are multiplied by a_e = min(f(j), f(j + 1)).

q is concave in (τ, Z), and the node's new state is the mean of its n half states, so q_new ≥ κ q_low.
Tested with κ = 0.5, the programs' default. Key: `fct_admissible = κ` (0 = off). In the programs V₀(φ) is
`Potential::V_vacuum(φ)` = V_T(φ, 0), which for the conformal model is V₀(φ).

The other candidate, `fct_thermal = 1`, has Zalesak's bounds and the acoustic dissipation act on
τ − V₀(φ). It cured only η = 2000. With it, η = 3000–3·10⁴ stop, also when combined with the limiter.
It was dropped.

## Results (GPU, η-scan configuration, dr = 1e-5, dt = 1e-6, to t = 0.1 unless noted)

| case | redesign without the limiter | with the limiter (κ = 0.5) |
|---|---|---|
| benchmark (g_BL = 0.4, n_Z′ = 80), η = 2000, 7000, t = 0.15 | — | no edge cut; bit-identical on dr = 2e-5 (CPU, 60 snapshots each) |
| η = 2000 | stops, step 6170 | runs; 182 edge-steps cut; ξ_w 0.9635 (upwind 0.9661) |
| η = 3000 | stops, step 6078 | runs; 30 922 cut; ξ_w 0.9550 (upwind 0.9562) |
| η = 7000 | stops, step 7224 | runs; 207 696 cut; ξ_w 0.9262 (upwind 0.9333) |
| η = 10⁴ | stops, step 7908 | runs; 274 971 cut (2.7·10⁻⁴ of edge-steps); ξ_w 0.9133 (upwind 0.9228) |
| η = 10⁴, dr = 5e-6 | — | runs; 874 254 cut (2.2·10⁻⁴); ξ_w 0.9133 (upwind 0.9189) |
| η = 1.5·10⁴ (the programs) | — | stops, step 10748 (t = 0.0107); 20 218 cut before |
| η = 2·10⁴ (the programs) | — | stops, step 10859 (t = 0.0109); 9070 cut before |
| η = 3·10⁴ | stops, step 10961 | stops, step 11922 (CPU 11926); with dt/2 at the same time and node |
| growth configuration, η = 2000, 4000 (t = 0.05) | stop | run; 182 and 95 320 cut |

- **Upwind:** the upwind values are those of the η scan (`fct=0 centred_fluxes=0`), which runs up to
  η = 5·10⁴. It stops at 7·10⁴ at the same limit as the default scheme here (The stop at large η,
  below).
- **Overlay at η = 2000:** on dr = 1e-5 the limiter run overlays the shipped redesign on dr = 5e-6
  (which does not stop), once the later onset there (0.0006 GeV⁻¹) is allowed for. See
  `variants_x2_shift.png`.
- **ξ_w agreement:** the walls still accelerate, so ξ_w compares only to about 2·10⁻⁴. At η = 10⁴
  the onset delay of dr = 5e-6 is about 0.0013 GeV⁻¹.
- **Spikes at η = 10⁴:** one-node velocity spikes of about 0.1 near the inner side of the wall at
  t ≈ 0.01–0.015, on both lattices (upwind on dr = 5e-6: below 0.01). They are gone by t = 0.03.
  The cold regions there (the wall's inner side at 0.1–0.4 Tₙ, the centre at 0.01 Tₙ at t ≈ 0.02)
  are in the upwind runs too.
- **η = 3·10⁴:** q first becomes negative in the low-order step and its source correction (fix B),
  at a cold trough (0.36 Tₙ) inside the thick wall. The centred upwind step (`fct=0
  centred_fluxes=1`, the redesign without the acoustic dissipation and the antidiffusive fluxes) runs
  this η to the end.
  - A friction source too stiff for the Heun step looked likely: Γ_eff dt ≈ 2 there at dt = 1e-6.
    It was set aside because the dt/2 run stops too. That was wrong: it is the cause, and the dt/2
    run stops because the default scheme's trough cools with dt. That was measured at 3·10⁴ in the
    trough; λdt with dt/2 was read out only at 1.5·10⁴ (The stop at large η, below).
  - The step that leaves q negative (step 11924, CPU) does so in fix B; the node's velocity oscillated
    between −0.13 and 0.73 over the five steps before.
- **η = 1.5·10⁴ and 2·10⁴** (`scripts/adopt_stop_stage.sh`, the CPU debug build; CPU stops at steps
  10747 and 10858): q turns negative in fix B, at one node inside the wall at 0.34 and 0.32 Tₙ.
  - Over the last ten steps the plasma there accelerates from v = 0.74 to 0.87 (from 0.64 to 0.86),
    and each step fix B takes more out of q than the low-order step gives, by a margin that grows each
    step faster (at η = 1.5·10⁴ from 0.002 to 0.07 of τ + P). In these steps the antidiffusive fluxes
    add a little to q of the node, while the limiter cuts the fluxes of its upper edge (α = 0.73–0.95
    and 0.55–0.95; 0 in the last step).
  - Summed over the steps recorded before the stop (10300–10745 and 10400–10856), q/(τ + P) of the
    node changed by +0.51 and +1.03 in the low-order step, −1.41 and −2.10 in fix B, −0.23 and −0.33
    through the antidiffusive fluxes, and +0.07 and +0.19 through the acoustic dissipation.
  - The centred upwind step has fix B too and runs η = 3·10⁴, so the stage in which q turns negative
    does not tell the cause by itself. It is the explicit source step's limit (The stop at large η,
    below). The centred upwind step stays further from it: at η = 1.5·10⁴ its trough is warmer (0.447
    against 0.383 Tₙ at t = 0.010), and λdt there is −0.73 against −1.85 (step 10400). At 3·10⁴ it
    was not read out.
- **Cut counts:** those of failed GPU runs of the prototype are not meaningful. After the stop, the GPU
  runs on to the end of the next snapshot segment with non-finite values, and every such edge counts.
  The programs count only the steps up to the stop: at η = 3·10⁴, 3428 edge-steps on the GPU and 3440 on
  the CPU, against 1 258 932 from the prototype on the GPU.
- **GPU time per step:** it follows the plasma state, not the limiter. On dr = 1e-5 the limiter runs
  took 0.7–2.0 ms per step against 0.6–0.8 for the upwind scan; at η = 10⁴ on dr = 5e-6 they took
  2.6 ms against 3.8 for upwind.

## The stop at large η: the source step's stability limit (13 Dec 2026)

The stops that remain with the limiter (η = 1.5·10⁴–3·10⁴ GeV on this point, the η tried), and those
of the upwind step (η ≥ 7·10⁴, η scan), come from the step that adds the field's source to the fluid.
It is explicit and becomes unstable when the friction makes the source too stiff for dt.
`stop_mechanism.png` shows the readout.

- **The source step.** The field's source adds (dV_T/dφ + F) φ̇ to τ̇ and −(dV_T/dφ + F) ψ to Ż, with
  the friction F = η γ (φ̇ + v ψ). The fluid step adds it by the explicit midpoint rule: the low-order
  step adds dt S at t, and fix B replaces that by dt S at the mean of the start and the end of the step.
  - Let λ < 0 be an eigenvalue of the source's Jacobian ∂(τ̇, Ż)/∂(τ, Z). A deviation along its
    eigenvector is multiplied by 1 + λdt + (λdt)²/2 per step, which is above 1 for λdt < −2.
  - The stiff direction is the friction pulling v back to v* = −φ̇/ψ, where it vanishes.
  - At a fixed state λ is proportional to η. Without the friction it is 0 everywhere (to the
    readout's precision), and the eigenvalues found are real.
  - |λ| is largest inside the wall, where ψ is large, and grows as the plasma there cools.
- **The readout.** `stop_debug.diff` gives, per step, the most negative λdt over r < 0.01 GeV⁻¹ (CPU,
  `scripts/stop_readout.sh`, dt = 1e-6; tables in `logs/stop_readout_tables.txt`):

| run | most negative λdt, where it stays above −2 | first below −2 at step | result |
|---|---|---|---|
| default, η = 10⁴ | −1.40 (t ≈ 0.010–0.0115) | — | runs |
| default, η = 1.5·10⁴ | | 10689 | stops at 10747 |
| default, η = 2·10⁴ | | 10784 | stops at 10858 |
| default, η = 3·10⁴ | | 11799 | stops at 11926 |
| upwind (`fct=0`), η = 3·10⁴ | −1.33 (t ≈ 0.014) | — | runs |
| upwind, η = 5·10⁴ | −1.98 (t ≈ 0.017–0.019) | — | runs |
| upwind, η = 7·10⁴ | | 19878 | stops at 20046 |
| default, A-stable source step, η = 1.5·10⁴ | | 10767 (4524 steps below −2 up to 15735), down to −3.7 | passes the stop; run to t = 0.02 |
| default, A-stable source step, η = 3·10⁴ | | 11798 (3203 steps, to the end), down to −5.5 and still falling | passes the stop; run to t = 0.015 |

- **What the readout shows:**
  - Each stop comes 58–168 steps after λdt first falls below −2.
  - No run that stays above −2 stops. The upwind step at η = 5·10⁴ comes within 1 % of the limit
    and runs on.
- **The failing node** (η = 1.5·10⁴, node 196). Its source was read out per node (`scripts/stop_stiffness.sh`,
  `logs/stop_stiffness.txt`; panel d).
  - λdt reaches −2 at step 10726.
  - Over the next 20 steps v rises from 0.70 to 0.87 while v* stays at 0.69. The node cools, and λdt
    falls to −3.8.
  - In the next step τ becomes non-finite.
- **Direct test with dt** (GPU, the production program, to t = 0.1; `scripts/stop_upwind_dt.sh`). The
  upwind step's trough does not depend on dt: 0.444 and 0.445 Tₙ at η = 1.5·10⁴, t = 0.010, with dt
  and dt/2 (`logs/stop_trough.txt`). So a smaller dt lowers λdt in proportion.
  - η = 7·10⁴ with dt/2 runs to t = 0.1. With dt it stops at step 20046.
  - η = 10⁵ with dt/2 runs to t = 0.1. With dt it stops at step 24439.
  - η = 10⁵ with dt/4 runs to t = 0.1 too.
  - Wall speeds (`scripts/stop_upwind_dt_analyse.py`, `logs/stop_upwind_dt.txt`): ξ_w = 0.88996 at
    7·10⁴ and 0.88684 at 10⁵, both hybrids. At 10⁵, dt/2 and dt/4 agree to 10⁻⁵.
  - At 5·10⁴, which also runs with dt, dt/2 moves ξ_w from 0.89281 to 0.89318. That is far more than
    the change from dt/2 to dt/4 at 10⁵. With dt the 5·10⁴ run passes within 1 % of the limit, where
    the explicit step damps the stiff mode by only a factor 0.98 per step. So the η scan's 5·10⁴
    entry is sensitive to dt at the 4·10⁻⁴ level.
    - **Corrected** (13 Dec 2026, `../implicit_source/README.md`): the sensitivity stands, but its
      cause is not the weak damping. The L-stable source step damps the mode by 0.07 per step there
      and still gives 0.89280 with dt. It is the time-step error, which grows towards smaller η.
- **The A-stable source step** (`FF_IMPLICIT_SOURCE=1`, scratch build of `stop_debug.diff`).
  - **How it works:** per node, fix B's increment dt S_m becomes dt (I − dt/2 J)⁻¹ [S_m − (dt/2) J S_0],
    with J the source's Jacobian at the start of the step (central differences). It agrees with the
    explicit step to second order in dt. For a linear source it is the trapezoidal rule, stable for
    every λdt < 0.
  - **Result:** with it the default scheme passes its stops (table). At η = 1.5·10⁴ its trough is the
    explicit run's (0.383 Tₙ at t = 0.010).
  - **Cost:** the scratch version took 54–59 ms per step, against 18–21 ms for the same build without
    it (CPU, 8 threads, readout on; other jobs ran at times).
  - **Weak damping:** the trapezoidal rule damps a stiff mode only weakly. Its factor
    (1 + λdt/2)/(1 − λdt/2) is −0.47 at λdt = −5.5 and tends to −1. An L-stable step would damp it.
  - **Spikes:** from t ≈ 0.011 the η = 1.5·10⁴ run carries one-node velocity spikes behind the inner
    side of the wall. The largest |Δ²v| (twice a spike's height) is 0.09–0.29 from t = 0.0115, at
    T = 0.08–0.47 Tₙ (`scripts/stop_spikes.py`, `logs/stop_spikes.txt`). The default scheme at
    η = 10⁴, which runs with λdt ≥ −1.4, has spikes of the same kind (0.09–0.56 from t = 0.010). So
    they do not come from the source step's stability.
- **Why a smaller dt does not help the default scheme.** At fixed dr its trough cools as dt shrinks.
  - The minimum T with φ in [7·10³, 1.45·10⁴] GeV at t = 0.010 is 0.383, 0.330 and 0.276 Tₙ with dt,
    dt/2 and dt/4. It drops by the same amount per halving and is not converging
    (`logs/stop_trough.txt`).
  - If λ ∝ 1/w ∝ T⁻⁴, λ grows 1.8 and 3.7 times, which nearly cancels the smaller dt.
  - At dt/2, the per-node readout over nodes 230–300 gives λdt −1.83 to −1.89 over steps 23300–23750.
    It falls below −2 at step 23783, and the run stops at 23797 (t = 0.0119).
  - At dt/4 (stop at step 47055, t = 0.0118) λdt was not read out.
  - At 3·10⁴ the trough cools with dt too, once it has formed: dt and dt/2 agree to t = 0.0105, then
    give 0.353 and 0.298 Tₙ at t = 0.0118 (`scripts/stop_runs_controls.sh`,
    `logs/stop_trough_controls.txt`). Both stop at t = 0.0119, at node 78. λdt was not read out
    there with dt/2.
  - **The cooling is in the flux correction (stage 6):**
    - the troughs with dt and dt/2 differ already at t = 0.0084, where |λ|dt < 1;
    - the A-stable source step keeps the explicit trough at dt;
    - the troughs of the plain and the centred upwind step do not move with dt (0.444 and 0.445, and
      0.447 and 0.447 Tₙ at t = 0.010). The centred upwind step is the default scheme without
      stage 6.
  - **Which part of stage 6 is not established.** The expansion cap compares a velocity jump across
    one cell, and the acoustic dissipation is a diffusion per unit time; neither depends on dt.
    Zalesak's limiter and the admissibility limiter bound the change in one step, so a smaller dt
    loosens them.
- **Lattice.** On dr/2 (with dt/2) and dr/4 (with dt/4) the default scheme stops later: at t = 0.0128
  and 0.0149 (steps 25517 and 59570; `logs/stop_runs.txt`). λdt was not read out there.
  - The trough on finer lattices is colder than the upwind step gives on dr = 1e-5. The centred upwind
    step's trough falls from 0.447 Tₙ to about 0.40 and 0.36 on dr/2 and dr/4. These runs also had
    the smaller dt, but the centred step's trough does not depend on dt (above), so this is the
    lattice.
  - The default scheme's trough lies at 0.29–0.33 Tₙ on both. That is about what the smaller dt
    alone gives on dr = 1e-5 (0.330 with dt/2, 0.276 with dt/4), so for the default scheme these
    runs do not separate dr from dt.
- **Retracted:** the earlier note that the dt/2 run excludes a too-stiff friction source (Results,
  η = 3·10⁴). That run stops at the same time and node because the trough cools with dt there too
  (above). λdt was read out with dt/2 only at 1.5·10⁴.
- **What to use.** On this lattice the default scheme runs to η = 10⁴. The upwind step (`fct=0`)
  runs to 5·10⁴ with dt = 1e-6, and to 10⁵ with dt = 5e-7 (above; 7·10⁴ and 10⁵ tried).
  - In the programs, a source step stable for every λdt (A-stable, better L-stable) would remove the
    limit for both fluid steps.
  - **Done** on 13 Dec 2026: the L-stable step, `implicit_source = 1` (`../implicit_source/README.md`).
    - With it the upwind step runs 7·10⁴ and 10⁵ with dt, and the default scheme 3·10⁴, 7·10⁴ and
      10⁵.
    - The default scheme still stops in 5 of 9 runs at 1.5·10⁴, 2·10⁴ and 5·10⁴ (η and η ± 0.1 %), at
      t ≈ 0.02: a velocity spike runs away in the wall (1.5·10⁴, 2·10⁴), or its coldest node, likely
      through the explicit predictor (5·10⁴).

## Adoption (13 Dec 2026)

The limiter went into `human_redable/src` (`TimeStep::keep_admissible` in `evolution.cpp`,
`Potential::V_vacuum`) and `human_redable/cuda` (the kernel `fct_limit`, between `fct_ratio` and
`fct_apply`), without the debug dump and without `fct_thermal`. `run_info.json` records `fct_admissible`
and `fct_admissible_cuts` under `time_loop`, and the log gives the cut count. The GPU counts only the
steps up to a failure, as the CPU does. `adoption.diff` is the change to `human_redable/src` and `cuda`.

Unlike the prototype and the rest of the flux correction, the C++ limiter runs its two loops in parallel
(OpenMP). On one thread it costs 0.18 ms of the 15 ms of a step on the conformal lattice, but serial it
made the step on 20 threads 1.6 times slower there (4.6 ms instead of 3.0). In parallel it costs 5 %
there (3.11 against 2.96 ms per step; M2 5 %, the benchmark less than the scatter). The results do not
depend on it: each edge changes only its own fluxes. On the GPU the limiter's kernel costs 1 % of the
step on the conformal lattice, 2 % on the benchmark and 7 % on M2 (`human_redable/README.md`, On the
GPU).

The checks (scripts `adopt_*`). Every comparison is byte for byte, of every array of every snapshot, unless
noted. The `validate.py` comparisons and the CPU η runs were repeated on the programs with the parallel
loops, with the same results. The full-length GPU runs were made before that; η = 3000 made again with
the final program is identical to them.

| comparison | cases | result |
|---|---|---|
| `fct=0`: `cpp/`, and `cuda/` with `backend=cpu` and `gpu`, against the new programs | the 9 of `validate.py` | identical |
| `fct_admissible=0`: the programs before the adoption against now, CPU and GPU | 7 of the 9 (all but `M2_deflagration`, `M1_eta0.1`) | identical |
| `fct_admissible=0`: the FCT test port (`../fct_port`) against `field_fluid` | 9 | identical |
| the default against `fct_admissible=0`: CPU, GPU, `field_fluid_cuda` with `backend=cpu` | 7 | identical: the limiter cuts only in `M2_unstable` (4 edge-steps on the CPU, 9 on the GPU), in the step in which it fails anyway |
| `fct_admissible=0.99`: the prototype against the new programs: CPU, GPU, `backend=cpu` | 7 | identical, with equal cut counts (`M2_eta0.18` 2304, `M2_centred_schedule` 71, `M2_unstable` 14); the prototype's GPU count for `M2_unstable`, 21, includes steps after the failure |
| GPU, `graph_steps=0 block_size=64` against the defaults, κ = 0.99 | 3 | identical |
| `run_fct2.py` with `fct_admissible = 0.99` against `field_fluid` and `field_fluid_cuda`: M2 hybrid, dr = 0.02, to t = 20 | 1 | 2304 edge-steps cut in all three; largest relative differences 2.3·10⁻¹³ (C++) and 4.2·10⁻¹² (CUDA), as for the redesign without the limiter (1.3·10⁻¹³, 3.4·10⁻¹²) |
| η scan, GPU, to t = 0.1, against the prototype | η = 2000, 3000, 7000, 10⁴ | identical (100 snapshots each), equal cut counts |
| η scan, GPU, against the prototype | η = 3·10⁴ | the same stop (step 11922); the 11 snapshots before it identical |
| η scan, CPU, against the CPU prototype | η = 2000 and 3000 to step 10⁴; 3·10⁴ to the stop | identical, equal cut counts (182, 30 682); the same stop (step 11926) |
| benchmark, x1, GPU, to t = 0.15, against the prototype | η = 2000, 7000 | identical (60 snapshots each), no edge cut |
| growth configuration, x1, GPU, to t = 0.05, against the prototype | η = 2000, 4000 | identical (200 snapshots each), equal cut counts (182, 95 320) |

`run_fct2.py` got the key `fct_admissible` for the cross-check (`../README.md`, its key table).

## Files

- `adoption.diff`: the adoption, `human_redable/src` and `human_redable/cuda` before and after it.
- `src.diff`, `cuda.diff`: the prototype's scratch builds, against `human_redable/src` and
  `human_redable/cuda` as they were before the adoption.
  - The C++ diff also holds a stage-by-stage debug dump, which the programs do not have. It is driven by
    the environment variables `FF_DBG_FROM` (first step), `FF_DBG_J0`, `FF_DBG_J1` (nodes) and
    `FF_DBG_FILE` (CSV); `scripts/dbg_look.py` and `scripts/adopt_stop_stage.py` read its output.
  - To build, copy `human_redable` to a scratch folder and run there `patch -R -p1 < adoption.diff`, then
    `patch -p1 < src.diff` and `patch -p1 < cuda.diff`. Then run `build.ps1` or `build_cuda.ps1`. Tested
    on 13 Dec 2026: the sources are the prototype's, and the C++ build gives its results bit for bit
    (with the limiter cutting, and the debug dump).
- `crash_mechanism_eta2000.png`: η = 2000, the node where the shipped redesign stops (v, T, the
  q budget per step, and the fraction of the τ and Z fluxes the limiter passes).
- `variants_x2_shift.png`: η = 2000, both candidates on dr = 1e-5 against dr = 5e-6.
- `scripts/`: the runs and analyses; `adopt_*` are the checks of the adoption. They read and write
  `C:/Users/marek/AppData/Local/Temp/...`; the paths are inside the scripts.
  - The other scripts were written before the adoption. Where they run `human_redable/bin` with the
    default keys, they meant the redesign without the limiter: today that needs `fct_admissible=0`.
  - Since 14 Dec 2026 the scripts that run `human_redable/bin` with the flux-corrected transport pass
    `implicit_source=0`, the source step they ran: `adopt_check_eta30000_cpu.sh`, `adopt_checks_cpu.sh`,
    `adopt_checks_cuda_cpu.sh`, `adopt_checks_eta_cpu.sh`, `adopt_checks_gpu.sh`, `adopt_python_m2.py`,
    `adopt_runs_gpu.sh`, `stop_runs_controls.sh`, `stop_runs_dt.sh`, `stop_runs_gpu.sh`,
    `stop_runs_ref.sh`, and the command in `stop_spikes.py`. Four of the older scripts that ran it with
    the default keys, `bench_variants.sh`, `crash_runs.sh`, `gpu_tests.sh` and `gpu_tests3.sh`, got
    `fct_admissible=0` with it, as the point above says. None of these scripts was run again.
  - The scratch builds (`ff_dbg`, `ff_cuda_fix`), the backup of the programs before the adoption, and
    all the runs and outputs there were deleted after the checks (13 Dec 2026). To run the scripts
    again, rebuild the prototype as above.
- `logs/`: the outputs of the checks: `cpu.log`, `gpu.log`, `cuda_cpu.log`, `eta_cpu.log` and
  `eta30000_cpu_check.log` (the final programs), `gpu_runs.log` (the full-length GPU runs),
  `python_m2.log`, `stop_stage.log` (η = 1.5·10⁴, 2·10⁴), `eta_runs_analysis.txt` (wall metrics of the
  η-scan runs, `adopt_analyse.py`), and the timings: `timing_gpu.txt`, `timing_cpu.txt` (final),
  `timing_cpu_serial_limiter.txt` (the limiter's loops serial) and `timing_cpu_parallel_scratch.txt`.

The stop at large η (13 Dec 2026):

- `stop_mechanism.png`: the readout (`scripts/stop_mechanism_plot.py`). Its data are in
  `data/stop_readouts.npz`, collected from the scratch runs with `--collect`.
- `stop_debug.diff`: the readout and the A-stable source step, on top of the prototype's C++ build.
  - To build, rebuild the prototype as above, then `patch -p1 < stop_debug.diff`, then `build.ps1`.
    Tested on 13 Dec 2026: it gives the scratch build's sources.
  - Environment variables:
    - `FF_DBG_FILE2`: per node, nodes `FF_DBG_J0`–`FF_DBG_J1` (state, Jacobian, eigenvalues, sources);
    - `FF_DBG_FILE3`: per step, the most negative λdt over the nodes below `FF_DBG_JMAX` (default 1000);
    - `FF_IMPLICIT_SOURCE=1`: the A-stable source step.
- `scripts/stop_*`:
  - GPU runs of the production programs: `stop_runs_gpu.sh`, `stop_runs_dt.sh`, `stop_runs_ref.sh`,
    `stop_runs_controls.sh`, `stop_upwind_dt.sh`;
  - runs of the debug build: `stop_stiffness.sh`, `stop_readout.sh`, `stop_implicit.sh`;
  - analyses: `stop_compare.py`, `stop_compare_dt.py`, `stop_roughness.py`, `stop_trough.py`,
    `stop_stiffness.py`, `stop_readout.py`, `stop_spikes.py`, `stop_upwind_dt_analyse.py`,
    `stop_mechanism_plot.py`.
  - They write to `C:/Users/marek/AppData/Local/Temp/ff_stop`: 2.6 GB on 13 Dec 2026, kept for now.
- `logs/`: `stop_runs.txt` (the GPU runs), `stop_readout_tables.txt`, `stop_stiffness.txt`,
  `stop_trough.txt`, `stop_trough_controls.txt`, `stop_roughness.txt`, `stop_compare.txt`,
  `stop_spikes.txt` and `stop_upwind_dt.txt`.
