# L-stable source step (13 Dec 2026; in the programs as `implicit_source`, the default with `fct = 1` since 14 Dec 2026)

The stops of the fluid step at large η on the g_BL = 0.3, n_Z′ = 57 point (consistent EoS) were traced
to the explicit step that adds the field's source to the fluid. The friction makes that source stiff,
and the step amplifies a deviation once λdt < −2 (`../fct_admissible/README.md`, The stop at large η).
That analysis tried an A-stable source step in a scratch build. This folder has the L-stable step that
replaced it: its design, toy tests and port into both programs of `human_redable/` (`src.diff`,
`cuda.diff`), and the tests of the programs. Three versions were tried; the second is in the programs
(Versions, below).

**In both programs since 13 Dec 2026 as the key `implicit_source`; opt-in at first, since 14 Dec 2026
the default with the flux-corrected transport (`fct = 1`; The default, below).** With the key off the
results are bit-identical to the programs before the port. Since 14 Dec 2026 `implicit_source=1` also
brings the corrected stage-3 rate (`sigma_vacuum=1`, below). Every run in this folder is without it:
with the programs since then, `implicit_source=1 sigma_vacuum=0`. "The default scheme" in this folder
is the flux-corrected transport with the admissibility limiter, the default fluid step of 13 Dec 2026,
and its runs without the key are those of the explicit source step: with the programs since 14 Dec
2026, `implicit_source=0`.

**Results** (GPU, η-scan configuration, dr = 1e-5, dt = 1e-6, to t = 0.1):

- **The source step is L-stable**, a linear property; the runs that reached the end took it to
  λdt ≈ −15 (default scheme) and −3.7 (upwind step). The upwind step (`fct=0`) runs η = 7·10⁴ and 10⁵
  to the end with dt = 1e-6, where without the key it stops, and its ξ_w is within 2·10⁻⁴ of the
  explicit step's with dt/2.
- **The default scheme passes the source step's stops, but not all of its own.** Without the key it
  stops at η = 1.5·10⁴–3·10⁴ at t ≈ 0.011 (and, run on 14 Dec, at 100 050 at t ≈ 0.022, near the
  centre; The default, below). With the key it reaches t = 0.1 in all three runs at η, η − 0.1 %
  and η + 0.1 % for η = 3·10⁴, 7·10⁴ and 10⁵ (at 10⁵ with spikes up to v = 0.93–0.99, so with little
  margin); in two of three at 2·10⁴; in one of three at 1.5·10⁴ and at 5·10⁴ (The ensemble, below).
  The stops come at t ≈ 0.018–0.022 and are of two kinds:
  - at 1.5·10⁴ and 2·10⁴ a one-node velocity spike of the default scheme runs away while its λdt stays
    above −3.2, where neither the source step nor the predictor amplifies a linear stiff mode. The
    stage-3 term ends these runs: its rate σ_lo leaves out the change of the vacuum energy as the field
    moves, and it takes the spike node's Z through zero (`../stop_stages/README.md`);
  - at 5·10⁴ the coldest node of the wall parts from its neighbours at λdt ≈ −30: the predictor, whose
    source is still explicit, is the first state to leave the plasma states (`../stop_stages/`). The
    third version, which treats the predictor too, runs 5·10⁴ and 49 950, where the first and second
    versions stop.
  - With the stage-3 rate corrected (V₀'s change in σ_lo; `../stop_stages/README.md`, Full runs), 20 of
    20 GPU runs reached t = 0.1 at the η of the second version's 20 runs, which reached it in 15. That
    includes 9 of 9 at 1.5·10⁴, 2·10⁴ and 5·10⁴, with this version's explicit predictor. Both programs
    have it since 14 Dec 2026 as the key `sigma_vacuum`, on by default with `implicit_source=1`
    (`sigma_vacuum=0` gives this version). At 10⁵ this version's ξ_w with dt = 1e-6 lies 0.0029–0.0037
    below runs with dt/2 (median to mean), the corrected rate's 0.0018–0.0019
    (`../stop_stages/README.md`, The wall speed at 10⁵).
- **Wall speeds:** where the explicit step is stable they do not change (to 5 digits at η = 10³ and
  10⁴). Where the default scheme runs to the end they keep the known offset of 0.009–0.013 below the
  upwind step; at 10⁵ about 0.003–0.004 of it is the default scheme's time-step error at dt (Results
  on the g_BL = 0.3 point, below). The default scheme is chaotic at these η: η ± 0.1 % moves its ξ_w
  by up to 2·10⁻⁵ at 2·10⁴ and 3·10⁴ and 5·10⁻⁴ at 7·10⁴; at 10⁵, in 5 runs within ±0.1 %, it spans
  0.8725–0.8754 (`../stop_stages/README.md`, The wall speed at 10⁵).
- **Cost:** 9 % more time per step on the GPU and 18 % on the CPU (13 Dec 2026). On 14 Dec, with the
  corrected rate that `implicit_source=1` brings since then: 10 % and 18 %, against 8.6 % and 13 % for
  this version the same day; on the CPU the corrected rate's own share varied from −1 % to +9 %
  between pairs of runs (`../stop_stages/README.md`, The default).

## The step

The fluid step (`human_redable/README.md`, One time step) adds the field's source by the explicit
midpoint rule. The low-order step (3.) adds dt S₀, with S₀ the source at t. Fix B (4.) adds
dt (S_m − S₀), with S_m the source at the mean of the start and the end of the low-order step and the
field at t + dt/2. Before that, a predictor (1.) gives the field equation its plasma at t + dt/2, with
the source at t over dt/2; the key leaves the predictor explicit. The source adds (dV_T/dφ + F) φ̇ to
τ̇ and −(dV_T/dφ + F) ψ to Ż, where F = ηγ(φ̇ + vψ) and ψ = ∂_r φ.

- **Jacobian.** The source depends on (τ, Z) through T and v. Its v-dependence through F is the stiff
  part. Without dV_T/dφ's T-dependence and the pressure gradient, the Jacobian has rank one:
  J = b cᵀ with b = (φ̇, −ψ) and c = (∂F/∂v) ∇v, where ∂F/∂v = ηγ³(vφ̇ + ψ) and ∇v = ∂v/∂(τ, Z):

      c = η γ (v φ̇ + ψ) / (w (w_T − s (1 + v²))) · (−w_T v, w_T − s (1 − v²)),

  with s = ∂p/∂T, w = Ts and w_T = ∂w/∂T. Its one eigenvalue is λ = c·b, which is −ηψ²/w at v = 0.
  `source_gradient` in `evolution.cpp` and `device_physics.cuh` gives c, per node, from the plasma at
  t and the field of S_m (φ̇ averaged over the step, ψ at t + dt/2). The terms left out keep the step
  second order (a W-method is second order with any J); only its stability depends on them.
- **The step** (z = λdt, γ = 1 − 1/√2, σ = c·S, p(z) = −(1 + z)/z² for z < −1 and 0 otherwise):
  - stage 3, where z < −1: + dt² p(z) σ_lo b, with σ_lo the low-order step's increment per dt along c
    (its fluxes and the source at t). The low-order step carries the stiff mode by 1 + z, past the
    balance of its source and fluxes for z < −1. This term stops it at that balance.
  - stage 4, where z < 0: + dt² [a(z)(σ_m − σ₀) − p(z)(1 + (1 + z a(z)) z/2) σ_lo] b, with
    a(z) = γ(2(1 − γ) − γz)/(1 − γz)².
- **Properties:**
  - **Stability:** a linear stiff mode is multiplied by R(z) = (1 + (1 − 2γ)z)/(1 − γz)² per step, with
    or without the stage-3 term, whatever σ_lo is: the stage-4 term takes back what it adds.
    - R → 0 for z → −∞ (L-stable), R = 0 at z = −2.41, and R has its minimum, −0.207, at z = −8.24;
      R(−1) = 0.35 and R(−2) = 0.068.
    - The explicit step's 1 + z + z²/2 is 1 at z = −2. The A-stable (trapezoidal) step of the scratch
      build tends to −1.
  - **Accuracy:** second order: R = 1 + z + z²/2 − 0.040 z³ + …
  - **At rest in the balance** (σ_lo = 0) the stage-3 term vanishes, and where the sources at t and
    t + dt/2 agree (σ₀ = σ_m) so does the stage-4 term: fix B's step, which follows a drifting
    balance, is unchanged.
    - This is for a field at rest. Where the field moves, the vacuum energy V₀(φ) in τ changes, and
      σ_lo leaves that out. In the cold wall it cancels most of σ_lo's pressure-gradient part, so
      there σ_lo is far from 0 at the balance and the stage-3 term moves the low-order state. That
      ends the spike stops at 1.5·10⁴ and 2·10⁴ (`../stop_stages/README.md`).
  - **The stage-3 term** keeps the state at which S_m is taken, and which the centred-flux correction
    and FCT read (stages 5 and 6), from passing the balance. The linear step does not need it. Without
    it the default scheme fails at η = 3·10⁴ and 5·10⁴, and the toy model far from the balance.
  - **Not covered: the predictor.** Its half step carries the stiff mode by 1 + z/2 and amplifies a
    deviation from the balance for z < −4, and the field equation takes v of its plasma, explicitly,
    in the friction ηγvψ. The default scheme runs with z down to −6 … −10 at η = 3·10⁴, 7·10⁴ and
    10⁵, and −15 … −18 at 5·10⁴. Its stops at 5·10⁴ come through this predictor, whose half
    state is the first to leave the plasma states (`../stop_stages/README.md`). Stopping the
    predictor at the balance as well (the third version) ran 5·10⁴ and 49 950, but made the wall too
    slow at larger η (Versions, below).
- **In the code:** `low_order_damping` and `stiff_correction` in `evolution.cpp`, and their copies in
  `device_physics.cuh`. On the GPU, kernel 2 computes c, z and σ_lo and keeps them in three work
  arrays (`cT`, `cZ`, `sigL`); kernel 3 adds the stage-4 term before the centred-flux correction.

## Toy models (`scripts/toy_source_step.py`, `scripts/toy_balance.py`, `logs/`)

One node without advection: the source of a given field, with φ̇ and ψ chosen so that v* = −φ̇/ψ moves
as 0.5 + 0.2 sin 2πt, and the EoS p = T⁴ + 0.2T² − 0.3. The step is evolution.cpp's stages 3 and 4: the
low-order step, T and v averaged over it, fix B. The toy has no predictor.

**`toy_source_step.py`:** no fluxes, so the node rests at v* and σ_lo = σ₀. Four variants:
- `explicit`: fix B alone, the programs without the key;
- `first`: an earlier L-stable formula, dt²γ[(2 − μ)σ_m − 2σ₀]/(1 − μ)² with μ = γz;
- `exact`: the stage-4 term without the stage-3 term;
- `clipped`: the programs' stages 3 and 4.

- **The gradient:** ∇v from the formula above equals the finite-difference one.
- **Moving equilibrium** (error of v at t = 1; λdt down to −357):
  - `clipped` runs everywhere, with errors of 10⁻⁶–10⁻⁵ for η ≥ 10³.
  - `explicit` stops once λdt < −2.
  - `exact` stops at η = 10⁵ with dt ≥ 0.01.
  - `first` is less accurate than `explicit` even at η = 100. It changes fix B's step on a drifting
    equilibrium (error 5·10⁻³ at η = 10³, dt = 0.02, against 2.5·10⁻⁶), and it stops at η = 10⁴ with
    dt = 0.02 and at 10⁵.
  - At η = 10²–10³ `clipped` is 3–190 times more accurate than `explicit` (second order: the error
    falls 4.2 times per halving of dt).
- **Far from equilibrium** (v = 0 at t = 0, v* = 0.5): `clipped` reaches v* for η up to 10⁵ and stops
  at 10⁶. The others stop from η = 3·10³, or reach a wrong state.
- **Random kicks** of v (10⁻³ and 10⁻² per step): only `clipped` survives at η = 10⁵.
- Earlier toy versions, not kept, rejected two more variants:
  - a stage-3 cut at z = −2: it mirrors the state past v* and fails far from equilibrium;
  - a damped predictor with a large error constant.

**`toy_balance.py`:** the same node with a constant rate of Z standing for the fluxes. The stiff mode
then rests at the balance v_b, not at v*. Variants: `explicit`, `exact`, `clipped` (stage 3 on σ₀, the
first version) and `total` (stage 3 on σ_lo, the programs).
- **At rest in the balance** (dt = 0.01, η = 10³–10⁵): `clipped` moves the low-order state by
  1.6–4.0·10⁻³ in v, about |z| − 1 times one step's increment; `exact` and `total` by 1.6·10⁻⁸. At
  t = 1 `total` is as close to v_b as `exact` (1.6·10⁻⁷ at η = 10⁴), `clipped` 30 times farther.
- **Moving v\*:** all three L-stable variants are second order. `total` lies between `exact` and
  `clipped` (errors 2.2·10⁻⁶, 1.0·10⁻⁵ and 1.5·10⁻⁵ at η = 10⁴, dt = 0.01).
- **Far from the balance** (v = 0 at t = 0): `exact` stops for η ≥ 10⁴. `clipped` and `total` reach
  v_b, `total` to 1.6·10⁻⁷–1.6·10⁻⁹ and `clipped` to 5.5–8.2·10⁻⁶.

## Versions

All three have the stage-4 term and R(z) above. They differ in stage 3, and the third in stage 1, the
predictor. Each was built from both programs' sources and run on the GPU; the second is in the
programs.

**The first version** (`scripts/runs.sh`, `scripts/stop_runs.sh`, `scripts/stop_trace.py`;
`logs/runs.txt`, `logs/analysis.txt`, `logs/stop_runs.txt`, `logs/stop_trace_15000.txt`,
`logs/cpu_gpu.txt`): stage 3 on σ₀ = c·S₀, the source's increment alone.
- The default scheme ran 3·10⁴–10⁵ and stopped at η = 1.5·10⁴ and 2·10⁴, at t = 0.0196 and 0.0215
  (steps 19 596 and 21 544; without the key 10 748 and 10 859). With dt/2, 2·10⁴ ran (ξ_w = 0.89413)
  and 1.5·10⁴ stopped sooner (step 33 066).
- **The trace at 1.5·10⁴** (a snapshot after each of the last 300 steps):
  - The stop is inside the wall, about 25 nodes behind its midpoint (φ ≈ 0.9 v_φ), with the plasma at
    0.2–0.3 Tₙ. The interior is then very cold too: T(0) = 0.04 Tₙ.
  - Up to step ≈ 19 570 v is smooth across nodes 892–898. Then a velocity spike grows, a fast, cold
    node with a slow, hot one behind it: at step 19 594 v = 0.896, 0.916, 0.890, 0.830, 0.937, 0.861,
    0.870.
  - Over steps 19 588–19 594 node 896 accelerates from v = 0.896 to 0.937 and cools from 0.249 to
    0.221 Tₙ, while its λdt falls from −2.0 to −2.8. In step 19 595 it jumps to v = 0.661 and
    T = 0.488 Tₙ, and in the next step τ of node 895 becomes non-finite.
  - λdt of nodes 892–898 is −1.12, −0.94, −1.01, −0.86, −2.03, −1.30, −1.07 (approximate). The
    stage-3 term, which grows from 0 at λdt = −1, moved the low-order state of node 896 most and that
    of nodes 893 and 895 not at all.
- **A suspect, not the cause:** at a node where the source balances the fluxes, σ₀ is minus the
  fluxes' increment along c, not 0. For z < −1 the stage-3 term then moves the low-order state, by up
  to one step's flux increment, although the step's linear result does not depend on it (stage 4 takes
  it back). The centred-flux correction and FCT (stages 5 and 6) read that state: τ, Z and P at the
  end of the low-order step, and the mean velocity. This led to the second version. But the ensemble
  (below) has both versions stopping at 1.5·10⁴ and 2·10⁴, the second through the same runaway
  spike: its single runs there that reached the end were luck.
- **Tests** (`scripts/clip_runs.sh`, `logs/clip_runs.txt`, `python analyse.py tests`):
  - Without the stage-3 term (a test build), η = 1.5·10⁴ and 2·10⁴ run to the end (ξ_w = 0.90074 and
    0.89367; single runs), and 3·10⁴ and 5·10⁴ fail (steps 15 233 and 18 321). The term is needed, as
    in the toy model.
  - The first version with the centred upwind step (`fct=0`, centred fluxes, which read the low-order
    state too) runs 7·10⁴ and 10⁵ (ξ_w = 0.89089, 0.88782).

**The second version, the programs** (`scripts/runs_v2.sh`, `scripts/trace_v2.sh`;
`logs/runs_v2.txt`, `logs/analysis_v2.txt`, `logs/trace_v2.txt`): stage 3 on σ_lo.
- The default scheme ran 1.5·10⁴, 2·10⁴, 3·10⁴, 7·10⁴ and 10⁵ (single runs), and stopped at 5·10⁴
  (step 20 369, t = 0.0204), which the first version ran. With dt/2 it runs 5·10⁴ (ξ_w = 0.88075).
- **The trace** (`python stop_trace.py .../trace_tot_fct_imp_50000 389 5e4`):
  - The wall reaches nodes 386–392 over steps 20 250–20 310. Their plasma cools from 1.2 to 0.33 Tₙ,
    and λdt falls from 0 to −17 within 60 steps. The interior is at 0.8 Tₙ.
  - At node 389, the coldest, λdt reaches −24 to −32 over steps 20 361–20 366. Its v falls from 0.713
    to 0.635 while the neighbours' rises.
  - Then φ at node 389 drops while its neighbours' rises (φ/v_φ 0.425 → 0.412 against 0.447 → 0.449
    and 0.407 → 0.410). The field gets a kink, λdt at node 389 jumps to −658, and a step later T of
    node 390 is negative.
- **The failing stage is the predictor's explicit source**, as measured since
  (`../stop_stages/README.md`): at 49 950 and 50 000 its half state is the first state to leave the
  plasma states, and with the third version's predictor restarts 50 steps before the stops ran 300
  steps. At λdt = −30 its half step multiplies a
  deviation from the balance by 1 + z/2 = −14, and the field equation takes v of that plasma,
  explicitly, in its friction ηγvψ. The third version, which changes only the predictor, runs 5·10⁴
  and 49 950, and the second runs 5·10⁴ with dt/2. The first version stops at η = 49 950 at nearly
  the same node and step as the second (The ensemble), so the change of stage 3 did not cause this
  stop.
- The upwind step's ξ_w is the first version's to 5 digits at 3·10⁴–10⁵. With the default scheme the
  two versions agree to 3·10⁻⁵ at 3·10⁴ and 7·10⁴, and differ by 2.4·10⁻³ at 10⁵ (0.87503 against
  0.87740), twice the spread of the second version's runs at η ± 0.1 % there.

**The third version, dropped** (`predictor.diff` on top of the programs; `scripts/runs_v3.sh`,
`scripts/dt4_runs.sh`; `logs/runs_v3.txt`, `logs/analysis_v3.txt`, `logs/dt4_runs.txt`): the second
with a stage-1 term, + (dt/2)² p(z/2) σ_H b where z/2 < −1, with σ_H the predictor's increment per
dt/2 along c (its centred fluxes and the source at t) and c, b of the plasma and the field at t. It
stops the predictor's stiff mode at the balance; nothing takes it back, since only the field equation
reads the predictor.
- The default scheme ran every η tried, 1.5·10⁴–10⁵ (single runs), and 49 950 (`scripts/ensemble_v3.sh`,
  `logs/ensemble_v3.txt`; ξ_w = 0.87858, as at 5·10⁴), where the first and second versions stop. ξ_w
  is the second version's to 10⁻⁵ at 1.5·10⁴ and 2·10⁴ and to 5 digits at 10³ and 10⁴; the upwind
  step's is within 7·10⁻⁵ of it at 3·10⁴–10⁵.
- **But its walls are too slow at large η:** ξ_w = 0.88605 at 3·10⁴ (second version 0.88623),
  0.87858 at 5·10⁴ (first and second 0.88034–0.88046), 0.84728 at 7·10⁴ (second 0.87858) and
  0.44896 at 10⁵ (second 0.87503).
  - The wall is the second version's until it starts to move (t ≈ 0.018). Then it runs at about
    0.45c, with colder plasma inside (λdt down to −31 and −53 at 7·10⁴ and 10⁵, against −9).
  - At 7·10⁴ it speeds up after t ≈ 0.05 and has the fast wall's speed by t ≈ 0.08, so 0.84728 is
    an average over that transition. At 10⁵ it stays slow to t = 0.1.
- **With dt/4** (`scripts/dt4_runs.sh`, CPU, to t = 0.03) both versions take the fast branch at
  7·10⁴: at t = 0.03 the wall's midpoint is at node 836 (second version) and 817 (third), against
  833 and 572 with dt. So the third version's slow wall is the time-step error of its stage-1 term
  at large |z|, and the second version with dt is within 3 nodes of dt/4.

**The ensemble** (`scripts/ensemble.sh`, `scripts/ensemble2.sh`, `scripts/trace_ens.sh`;
`logs/ensemble.txt`, `logs/ensemble2.txt`, `logs/analysis_ensemble.txt`, `logs/trace_ensemble.txt`).
The default scheme is chaotic at these η: its velocity spikes behind the wall carry rounding
differences up to O(0.1) within about 2000 steps (CPU against GPU, below). So whether one run stops
says little about a version. The first and second versions ran at η − 0.1 % and η + 0.1 % where
either had stopped, and the second also where its single runs had reached the end. ξ_w, or the step
of the stop:

| η (GeV) | first version | second version (the programs) |
|---|---|---|
| 14 985 | stops, 19 291 | stops, 18 387 |
| 15 000 | stops, 19 596 | 0.90074 |
| 15 015 | stops, 18 726 | stops, 18 434 |
| 19 980 | stops, 21 620 | stops, 21 651 |
| 20 000 | stops, 21 544 | 0.89368 |
| 20 020 | stops, 21 381 | 0.89366 |
| 29 970 | | 0.88624 |
| 30 000 | 0.88623 | 0.88623 |
| 30 030 | | 0.88622 |
| 49 950 | stops, 20 340 | stops, 20 348 |
| 50 000 | 0.88046 | stops, 20 369 |
| 50 050 | 0.88041 | 0.88034 |
| 69 930 | | 0.87811 |
| 70 000 | 0.87861 | 0.87858 |
| 70 070 | | 0.87814 |
| 99 900 | | 0.87412 |
| 100 000 | 0.87740 | 0.87503 |
| 100 100 | | 0.87538 |

- Of the 12 η both versions ran, the second reaches t = 0.1 in 7 and the first in 5; of the 9 at
  1.5·10⁴, 2·10⁴ and 5·10⁴, in 4 and 2. Counts this small do not separate them: the second is in the
  programs for its result at rest in the balance (`toy_balance.py`). Both stop in most runs at
  1.5·10⁴ and 2·10⁴. Their stops at 49 950 are at nearly the same node and step (385 and 388; steps
  20 340 and 20 348), as is the second version's at 5·10⁴ (389, 20 369).
- At 10⁵ the second version's three runs reach the end, but their largest v is 0.93, 0.99 and 0.92,
  against 0.88–0.89 at 3·10⁴ and 7·10⁴: spikes that did not run away.
- **The traces of the second version's stops** (a snapshot after each of the last 300 steps; the
  program is deterministic, and each rerun stopped at the same step and node):
  - **14 985, 15 015 and 19 980:** one-node velocity spikes form behind the wall's midpoint, where
    φ ≈ 0.94 v_φ and T ≈ 0.2 Tₙ: a fast, cold node with a slow, hot one behind it. They move out with
    the wall, a node every 10–20 steps. In its last ten steps one of them speeds up to v = 0.94–1.00
    and cools by 13–17 %, while its λdt goes from about −1.8 to −2.2 … −3.2. Within a step its state
    or a neighbour's then turns unphysical (v > 1 or T < 0).
  - At these λdt the source step damps a linear stiff mode (|R| ≤ 0.11) and the predictor's 1 + z/2
    is between −0.6 and 0.1, so neither amplifies it in the linear picture. **The stage budget**
    (`../stop_stages/README.md`) found the stage that ends them: the low-order step, whose stage-3
    term (−0.63 … −0.72 (τ + P) in Z) takes the spike node's Z through zero. σ_lo leaves out the
    change of V₀(φ) in τ as the field moves, which cancels most of its pressure-gradient part in the
    wall. With that change in σ_lo, restarts 50 steps before these stops ran their 300 steps, where
    the unchanged ones and 12 controls stop after 50–53, and, continued, reached t = 0.1 with the same
    ξ_w as the runs that did without it. Spikes remain, but do not run away.
  - The first version's σ₀ = c·S₀ has the pressure gradient (S includes it) but not V₀'s change
    either. Its stop at 1.5·10⁴ (trace above: node 896,
    v 0.896 → 0.937, λdt −2.0 → −2.8) looks the same, and its test build without the stage-3 term ran
    1.5·10⁴ and 2·10⁴, but it was not budgeted. The stops without the key at these η look alike too
    (one node, about ten steps, v up and T down; `../fct_admissible/README.md`), but have no stage-3
    term.
  - **49 950:** as the second version's stop at 5·10⁴ (trace above); the predictor's half state leaves
    the plasma states first (`../stop_stages/`). In full runs with the corrected σ_lo the three runs at
    5·10⁴ reach t = 0.1. Restarted from them at step 20 000, every stage kept a plasma state for 600
    steps, and their coldest wall node had 0.39 Tₙ and z_pred ≥ −4.5. At node 388, the coldest (0.33 Tₙ), λdt falls from
    −17 to −31 over 20 steps; its v drops from 0.72 to 0.62 while its neighbour's rises; then T of
    nodes 387–389 jumps to 5, −5 and 30 Tₙ.

## Checks of the port

- **Key off, bit-identical to the programs before the port** (`scripts/preport_checks.sh`,
  `logs/preport_checks.txt`): the installed programs against `field_fluid` and `field_fluid_cuda`
  built from the pre-port sources (the old side of `src.diff` and `cuda.diff`) with `build.ps1` and
  `build_cuda.ps1`. The 7 cases without `cpp/`'s presets with the default fluid step and with
  `fct=0`, C++ and on the GPU, and `field_fluid_cuda backend=cpu` for `M2_eta0.18`, conformal and
  benchmark: all 31 identical.
  - Each version was also checked against the one before: the first against the pre-port programs
    (the same cases, and the 2 with `cpp/`'s presets with matched keys; that output was not kept),
    the second against the first (`scripts/cpu_v2.sh`, `scripts/gpu_v2.sh`; `logs/cpu_v2.txt`,
    `logs/gpu_v2.txt`; all identical).
- **The installed programs** (`scripts/install_checks.sh`, `logs/install_checks.txt`): `validate.py`
  against `cpp/` and `cuda/` (fct = 0; CUDA on the GPU and with `backend=cpu`), and with the key on
  against the scratch builds of the tests (7 cases, C++ and GPU). All identical: 9 + 9 + 9 cases
  against `cpp/` and `cuda/`, 7 + 7 with the key.
- **CPU against GPU, key on** (`logs/cpu_gpu_v2.txt`; the first version's in `logs/cpu_gpu.txt`;
  largest difference over the nodes relative to the array's largest value):
  - **Upwind step, η = 10⁵:** λdt falls below −1 at step ≈ 23 000, and the stage-3 term acts from
    there. The difference grows smoothly from 10⁻¹⁰ (step 10⁴) through 2.5·10⁻⁷ (2·10⁴) to 1.5·10⁻⁵ in
    v (3·10⁴), with no jump where the term sets in; the same in the first version.
  - **Default scheme:** the two agree to 10⁻¹¹ up to step 9000–10 000 (η = 10⁴ and 1.5·10⁴), then
    part, from where the default scheme's one-node velocity spikes behind the wall start
    (t ≈ 0.01; `../fct_admissible/README.md`, Spikes).
    - In v at step 13 000: 3.6·10⁻² at η = 10⁴ and 9.5·10⁻² at 1.5·10⁴ (first version: 5.1·10⁻²
      and 0.12).
    - Without the key (η = 10⁴) they part at the same step, more slowly: 4.8·10⁻⁵ at step 13 000.
    - The GPU runs at η = 10⁴ with and without the key differ in the same places, by more. In v: up
      to 0.9 in the spikes behind the wall (t ≈ 0.01–0.021), up to 1.2 at r < 2·10⁻³ GeV⁻¹ from
      t ≈ 0.022 (the centre disturbance), up to 4·10⁻² in the shell ahead of the wall, and ≤ 7·10⁻⁴
      within 10 nodes of the wall's midpoint after t = 0.03. ξ_w agrees to 5 digits.
- **Determinism:** a rerun of the first version's η = 1.5·10⁴ run stopped at the same step and node,
  bit-identical at step 19 000, and the trace of the second version's stop at η = 5·10⁴ reproduced
  its step and node.

## Results on the g_BL = 0.3 point (`scripts/runs_v2.sh`, `scripts/analyse.py`, `logs/runs_v2.txt`, `logs/analysis_v2.txt`)

GPU runs, dr = 1e-5, dt = 1e-6, t = 0.1. ξ_w comes from `scan_eta.analyse`. "Without" is the program
without the key:
- for the default scheme, the stops of `../fct_admissible`;
- for the upwind step, the η scan (`cuda/runs/eta_scan_nZp57/consistent`), or `stop_upwind_dt.txt`
  for dt/2 and dt/4.

min λdt is the most negative over the snapshots (every 1000 steps), from w = (τ + P)/γ² and
s/w_T = 1/4 (exact for c_s² = 1/3), so it is approximate. These are single runs; the ensemble (above)
repeats the default scheme's at η ± 0.1 %.

| η (GeV) | default, without | default, with | min λdt | upwind, without | upwind, with | min λdt |
|---|---|---|---|---|---|---|
| 10³ | 0.97834 | 0.97834 | −0.00 | 0.98321 | | |
| 10⁴ | 0.91327 | 0.91327 | −1.56 | 0.92276 | | |
| 1.5·10⁴ | stops, step 10 748 | 0.90074 | −2.06 | 0.91200 | | |
| 2·10⁴ | stops, step 10 859 | 0.89368 | −3.30 | 0.90571 | | |
| 3·10⁴ | stops, step 11 922 | 0.88623 | −9.13 | 0.89885 | 0.89885 | −1.33 |
| 5·10⁴ | not run | stops, step 20 369; dt/2: 0.88075 | −16.18 | 0.89281; dt/2: 0.89318 | 0.89280; dt/2: 0.89318 | −1.99 |
| 7·10⁴ | not run | 0.87858 | −8.78 | stops, step 20 046; dt/2: 0.88996 | 0.88976 | −2.64 |
| 10⁵ | not run | 0.87503 | −8.89 | stops, step 24 439; dt/2 and dt/4: 0.88684 | 0.88676 | −3.69 |

All the walls that run to the end are hybrids, except the detonation at η = 10³.

- **The default scheme** gives ξ_w 0.009–0.013 below the upwind step at η ≥ 10⁴ (0.005 at 10³).
  This is the offset known from η = 10⁴, where the default scheme is converged on dr = 1e-5 and the
  upwind step is not (`human_redable/README.md`, Fluid step). At 10⁵ part of it is the default
  scheme's time-step error: with dt/2 its ξ_w is 0.0029–0.0037 higher (0.8780;
  `../stop_stages/README.md`, The wall speed at 10⁵), the upwind step's 8·10⁻⁵ (next bullet), so with
  dt/2 the offset there is 0.0088–0.0090.
- **The upwind step:** with the key, ξ_w differs from the explicit step's with dt/2 by 2·10⁻⁴ at
  7·10⁴ and by 8·10⁻⁵ at 10⁵. That is the time-step error of dt = 1e-6.
- **The η = 5·10⁴ entry of the η scan:** with the key the upwind step gives 0.89280 with dt and
  0.89318 with dt/2, the explicit step's values (the stage-3 term never acts with dt/2: λdt ≥ −0.97).
  So the shift with dt/2 is the time-step error, not the weak damping of the stiff mode near
  λdt = −2 that `../fct_admissible/README.md` suggested: the key damps the mode by R(−2) = 0.07 per
  step and does not move ξ_w. The time-step error grows towards smaller η: 8·10⁻⁵ at 10⁵, 2·10⁻⁴
  at 7·10⁴, 4·10⁻⁴ at 5·10⁴.
- **The η ± 0.1 % runs** of the default scheme (The ensemble) give ξ_w within 2·10⁻⁵ of the table's
  at 2·10⁴ and 3·10⁴, within 5·10⁻⁴ at 7·10⁴ and within 9·10⁻⁴ at 10⁵ (0.87412–0.87538): at large η
  the chaos of the interior reaches the wall. 1.5·10⁴, 2·10⁴ and 5·10⁴ stop in some of them. More
  runs at 10⁵ widen the range there: 0.8725–0.8754 within ±0.1 % (5 runs), 0.8699–0.8766 within
  ±0.25 % (11; `../stop_stages/README.md`, The wall speed at 10⁵).

## Cost (`scripts/timing.sh`, `logs/timing.txt`)

Time per step without snapshots on the production lattice (η = 1000, the default fluid step), three
runs each, alternating, with the CPU otherwise idle:

| | without the key | with it | |
|---|---|---|---|
| GPU, 20 000 steps | 1.243–1.248 ms | 1.356–1.360 ms | +9.0 % |
| CPU (`field_fluid`, 8 threads), 2000 steps | 4.53–4.84 ms | 5.46–5.69 ms | +18 % (15–21 % per pair) |

The key adds `source_gradient` per node (one more evaluation of V_T's T-derivatives) and a few
operations for z, σ_lo and the two corrections. The first version cost 9 % on the GPU and 14 % on the
CPU.

## The default (14 Dec 2026; `implicit_source_default.diff`, `scripts/default_checks.sh`, `scripts/shipped_configs.sh`, `scripts/scan_pins_check.py`)

On 14 Dec 2026, after `sigma_vacuum` was made to follow it, `implicit_source` was made to follow `fct`,
as `centred_fluxes` does (`implicit_source_default.diff`, in `human_redable/src/run.cpp`, which both
programs read): unless it is given, it is 1 with `fct = 1` and 0 with `fct = 0`.

- Without keys the programs run the flux-corrected transport with the admissibility limiter, the L-stable
  source step and the corrected stage-3 rate (`implicit_source = 1`, `sigma_vacuum = 1`).
- `implicit_source=0` gives the default step of 13 Dec 2026, and `implicit_source=1 sigma_vacuum=0` the
  second version of this folder.
- `fct=0` gives, as before, the upwind step and the explicit source step of `run.py`, `cpp/` and
  `cuda/`, so `validate.py` still compares the programs with `cpp/` and `cuda/` bit for bit.
  `fct=0 implicit_source=1` gives the upwind step with the L-stable source step.
- `sigma_vacuum=1` alone is now accepted with the flux-corrected transport. It is refused with
  `implicit_source=0`, and with `fct=0` unless `implicit_source=1` is given too.

The usage texts of both programs say so. Both were rebuilt with `build.ps1` and `build_cuda.ps1`; the
programs before are kept in `ff_lstable\bin_before_implicit_source_default`. A run's `run_info.json`
records the values it used (`implicit_source` and `sigma_vacuum` under `time_loop`).

**Checks** (`scripts/default_checks.sh` → `logs/default_checks.txt`), all passed:

- `validate.py` with `fct=0`: `field_fluid` against `cpp/`, and `field_fluid_cuda` against `cuda/` with
  `backend=gpu` and with `backend=cpu`. All 9 cases identical in each.
- `validate.py` with the command for the FCT port (`human_redable/README.md`, Verification; now with
  `implicit_source=0` in `--lean-args`): `field_fluid` against the test port's build, all 9 cases
  identical (`logs/fct_port_command.txt`, run separately).
- The values used (10 steps on the η-scan configuration; `run_info.json` and the log's fluid-step line),
  the same in both programs:

  | keys | `implicit_source`, `sigma_vacuum` |
  |---|---|
  | none | 1, 1 |
  | `implicit_source=0` | 0, 0 |
  | `fct=0` | 0, 0 (the log: "upwind") |
  | `fct=0 implicit_source=1` | 1, 1 (the log: "upwind, L-stable source step (sigma_lo with the vacuum energy)") |
  | `sigma_vacuum=0` | 1, 0 |
  | `sigma_vacuum=1` | 1, 1 |
  | `implicit_source=0 sigma_vacuum=1`, `fct=0 sigma_vacuum=1` | refused: exit code 2, "sigma_vacuum needs implicit_source = 1" |
  | `implicit_source=0 implicit_source=1` | 1, 1 |
  | `implicit_source=1 implicit_source=0` | 0, 0 |

  A key given twice takes its last value; the scripts pinned below rely on that.
- Against the programs before (the 7 cases without `cpp/`'s model preset; `field_fluid`, and
  `field_fluid_cuda` with `backend=gpu`): without keys against the programs before with
  `implicit_source=1`; `implicit_source=0` against the programs before without keys; `fct=0` against
  `fct=0`. All 7 cases identical in each of the six comparisons. These short cases need not reach
  λdt < −1, where the stiff-mode damping acts, so also:
- Runs on the g_BL = 0.3 point (`consistent_eos=1`), against runs of the programs before, every snapshot
  compared byte for byte (`../stop_stages/scripts/compare_snapshots.py`). All bit-identical:
  - GPU, η = 100 050 to t = 0.1: without keys against `df_dt1_100050` of
    `../stop_stages/scripts/default_checks.sh` (`implicit_source=1`; 100 snapshots);
  - GPU, η = 100 050: `implicit_source=0` against the program before without keys. Both stop at step
    22 045, with a non-finite τ at node 24 (22 snapshots);
  - GPU, η = 10⁴ to t = 0.1, both directions (100 snapshots each);
  - CPU (8 threads), η = 10⁵ to step 3000, both directions (6 snapshots each).

  The runs without keys and with `implicit_source=0` differ from their first snapshot on (step 1000 at
  10⁴ on the GPU, step 500 at 10⁵ on the CPU). So these comparisons do tell the two source steps apart.
  That the programs now use the L-stable step without keys is shown by the table of values above.
- The patch chain (`../stop_stages/scripts/install_extra_checks.sh`, now reversing
  `implicit_source_default.diff` first). On the sources as installed, `../stop_stages/stage_debug.diff`
  and `predictor.diff` do not apply, and neither `../stop_stages/sigma_vacuum_default.diff` nor
  `sigma_vacuum.diff` reverses. After `patch -R -p1 < implicit_source_default.diff`,
  `sigma_vacuum_default.diff` reverses; after that, `sigma_vacuum.diff`; after both, `stage_debug.diff`
  and `predictor.diff` apply, and `src.diff` and `cuda.diff` reverse. The dry runs reported no fuzz or
  offsets. With `implicit_source=0 sigma_vacuum=1` both programs stop with exit code 2.

**With the explicit source step at η = 100 050** (the check above) the default scheme of 13 Dec 2026
stops at step 22 045 (t ≈ 0.022), the first run of that scheme at η ≈ 10⁵ (the table of Results says
"not run"). The non-finite τ is at node 24 (r = 2.4·10⁻⁴ GeV⁻¹), inside the bubble near its centre
(φ = 0.99 φ(0)), not in the wall as at 1.5·10⁴–3·10⁴ (t ≈ 0.011). From the snapshots:

- The wall has not yet moved: r_w ≈ 1.0·10⁻³ GeV⁻¹ at t = 0.020–0.022.
- Over t = 0.020–0.022 the plasma at the centre cools from 759 to 315 GeV, and |v| there grows from
  0.03 to 0.72.
- The run without keys (L-stable step) shows the same at t = 0.022 (315 GeV, |v| up to 0.72) and goes
  on to t = 0.1. By t = 0.03 its centre has reheated (T ≥ 986 GeV at r < 5·10⁻⁴ GeV⁻¹) and the wall
  has started to move (r_w = 4.4·10⁻³ GeV⁻¹).

The stop was not traced further.

**The shipped configurations** (`scripts/shipped_configs.sh`, `scripts/shipped_configs_analysis.py` →
`logs/shipped_configs.txt`). The three configurations in `human_redable/configs` ran without further
keys and with `implicit_source=0`, in `field_fluid` and in `field_fluid_cuda` on the GPU:
`conformal_BL` (g_BL = 0.3, η = 0, the old EoS, to t = 0.1 GeV⁻¹), and `polynomial_M1` and
`polynomial_M2` (η = 0.1 and 0.4 T_c, to t = 20). All 12 runs reached their end.

- `conformal_BL`: the two source steps give bit-identical results at all 200 snapshots, in each
  program. At η = 0 the source has no friction part.
- `polynomial_M1` and `polynomial_M2`: the two steps differ from the first snapshot (step 500) on, by
  little, and by the same in both programs to the digits below:

  | | `polynomial_M1` | `polynomial_M2` |
  |---|---|---|
  | r_w at t = 20, L-stable step | 13.209717 | 8.4215003 |
  | its difference from the explicit step | 8.9·10⁻⁹ | 4.6·10⁻⁷ |
  | v_w, L-stable step | 0.70008314 | 0.44743387 |
  | its difference from the explicit step | 7.0·10⁻¹⁰ | 2.4·10⁻⁸ |
  | largest difference in v over all snapshots | 3.0·10⁻⁷ | 1.1·10⁻⁵ |

  r_w is where φ falls through half its value at r = 0, and v_w the slope of r_w over the last fifth of
  the snapshots. The difference in v is the largest over the nodes of a snapshot, relative to that
  snapshot's largest |v| with the L-stable step, and the largest over the snapshots. In φ, φ̇, T and τ
  these differences are smaller; in Z they are about as large.

The tracker's speed for `conformal_BL`, 1.00066, is not a wall speed: the wall is then at
r_w = 0.0974 GeV⁻¹, close to the end of the lattice (R = 0.1). The times per step in the log are not a
timing: the CPU runs overlapped the GPU runs and other programs.

**The scan scripts** (`scripts/scan_pins_check.py`, `scripts/scan_switch_runs.py`). `scan_eta.py`,
`bench.py` and `run_growth.py` (`cuda/runs`) pass the keys of each scheme explicitly. On 14 Dec 2026
their default scheme `fct_redesign` got `implicit_source=0`, which kept the explicit source step, the
program's default of 13 Dec 2026. With it, the consistent-EoS runs on the g_BL = 0.3 point stop at
every η tried from 1.5·10⁴ GeV up. Since 15 Dec 2026 the scheme passes `implicit_source=1
sigma_vacuum=1` instead, the program's default step. Their upwind schemes pass `fct=0`, which keeps
the explicit step. No `fct_redesign/` results existed in `cuda/runs` at either change, so no folder
holds runs of both steps.

- Each script's own run function, pointed at a scratch folder with `backend=cpu` added, ran 10 steps
  per scheme. On 14 Dec `run_info.json` recorded `implicit_source` and `sigma_vacuum` off in all
  seven (`logs/scan_pins_check.txt`). On 15 Dec both were on in the three `fct_redesign` runs and off
  in the four upwind ones (`logs/scan_switch_check.txt`).
- `scan_eta.py`'s `run_one`, into a scratch folder with its snapshots kept, ran η = 100 050 and
  1.5·10⁴ GeV with `fct_redesign` (consistent EoS, 100 000 steps, GPU; `logs/scan_switch_runs.txt`).
  With the explicit source step both stop (100 050 at step 22 045, 1.5·10⁴ at t ≈ 0.011). Both reached
  t = 0.1 as hybrids (ξ_w = 0.87561 and 0.90074, the script's own analysis).
  - All 100 snapshots of each are bit-identical to those of the runs of `field_fluid_cuda` without keys
    at 100 050 (`default_checks.sh`, above) and with `implicit_source=1 sigma_vacuum=1` at 1.5·10⁴
    (`../stop_stages/scripts/install_checks.sh`), both of 14 Dec 2026.
  - The step run and the limiter's count of cut edge-steps (125 049 and 337 539) agree with them too.
- `bench.py`'s `run` and `analyse`, called as `scan.py --tag x1_t015` calls them, ran the benchmark
  (g_BL = 0.4, n_Z′ = 80) at η = 2000 GeV on x1 to t = 0.15 GeV⁻¹ (GPU). They ran it once with
  `fct_redesign` and once with its keys of before the switch (`implicit_source=0`).
  - Both are hybrids with ξ_w = 0.7153898 and v_w at the end 0.7156103. The L-stable step's values are
    larger by 8·10⁻¹⁰ and 1.1·10⁻⁹. The largest T/Tₙ and v ahead of the wall differ by 1.0·10⁻⁸ and
    1.6·10⁻⁸, and the limiter cut no edge-step in either run.
  - The redesign's test run of 11 Dec 2026 on that lattice gave the same two numbers to the digits
    kept (`../fct_results/benchmark_g04_nZp80/summary.csv`, `eta2000`, `x1`, `fct2`: without the
    limiter, which cuts nothing here).
  - Other η, the hysteresis runs and finer lattices of the benchmark have not been run with the L-stable
    step.

**Scripts changed, not run again.** Scripts of earlier experiments that ran `human_redable/bin` with
the flux-corrected transport and without `implicit_source` now pass `implicit_source=0`. That is the
source step they ran.

- Here, `scripts/preport_checks.sh`.
- In `../fct_admissible/scripts`: `adopt_check_eta30000_cpu.sh`, `adopt_checks_cpu.sh`,
  `adopt_checks_cuda_cpu.sh`, `adopt_checks_eta_cpu.sh`, `adopt_checks_gpu.sh`, `adopt_python_m2.py`,
  `adopt_runs_gpu.sh`, `stop_runs_controls.sh`, `stop_runs_dt.sh`, `stop_runs_gpu.sh` and
  `stop_runs_ref.sh`, and the command in `stop_spikes.py`.
- `bench_variants.sh`, `crash_runs.sh`, `gpu_tests.sh` and `gpu_tests3.sh` there also got
  `fct_admissible=0`. They were written before the limiter existed (`../fct_admissible/README.md`,
  Files).
- In `../stop_stages/scripts`: `default_checks.sh` and `install_checks.sh`.
- In `human_redable/validate.py`, the docstring's command for the FCT port.

Only `install_extra_checks.sh` was run again (above).

**Cost:** the default step now costs what `implicit_source=1` costs. That is 10.0 % more time per step
on the GPU and 18 % more on the CPU (8 threads) than with `implicit_source=0`
(`../stop_stages/logs/default_timing.txt`: the η-scan configuration at η = 1000, 14 Dec 2026).

**Limits.** At large η the L-stable step has been run only on the g_BL = 0.3, n_Z′ = 57 point. On
the benchmark (g_BL = 0.4, n_Z′ = 80) it has run `validate.py`'s case (η = 1000, 600 steps) and, on
15 Dec 2026, η = 2000 on x1 to t = 0.15 (The scan scripts, above).
Every flux-corrected result before this change that does not name `implicit_source` used the explicit
step: among them the benchmark tests of the redesign and the runs of `../fct_admissible`. The
upwind results (`fct=0`), such as the η scan and the growth runs, are not affected: `fct=0` keeps the
explicit step. The default equation of state is still the old one (`consistent_eos = 0`).

## Files

- `src.diff`, `cuda.diff`: the port (the second version), `human_redable/src` and `human_redable/cuda`
  before and after it. `predictor.diff`: the third version's change on top of it (`patch -p1` in
  `human_redable`). On the sources since 14 Dec 2026 all three apply after
  `patch -R -p1 < implicit_source_default.diff`, then
  `patch -R -p1 < ../stop_stages/sigma_vacuum_default.diff` and
  `patch -R -p1 < ../stop_stages/sigma_vacuum.diff` (`logs/default_checks.txt`). On the sources since the
  code review of 15 Dec 2026, `patch -R -p1 < ../code_review/review.diff` comes first, and before it, since
  findings 3-6 of that review, `patch -R -p1 < ../code_review/review_3to6.diff`
  (`../code_review/logs/install_extra_checks.txt`).
- `implicit_source_default.diff`: `implicit_source` follows `fct` (14 Dec 2026; The default),
  `human_redable/src` and `human_redable/cuda` before and after it.
- `scripts/`:
  - `toy_source_step.py`, `toy_balance.py`: the toy models;
  - `runs.sh`, `runs_v2.sh`, `runs_v3.sh`: the GPU runs of the three versions;
  - `stop_runs.sh`, `trace_v2.sh`: the per-step traces of the first and second versions' stops, and
    their dt/2 runs; `trace_ens.sh`: the traces of the second version's stops in the ensemble;
  - `clip_runs.sh`: the tests of the first version's stage-3 term (the test build without it has
    `source_damping` return 0);
  - `ensemble.sh`, `ensemble2.sh`: the first and second versions at η ± 0.1 %; `ensemble_v3.sh`: the
    third version at 49 950;
  - `dt4_runs.sh`: the second and third versions with dt/4 at η = 7·10⁴ (CPU);
  - `cpu_v2.sh`, `gpu_v2.sh`: key off against the first version, and CPU against GPU with the key;
    `gpu_v2.sh` then runs `timing.sh`;
  - `install_checks.sh`: the installed programs; `preport_checks.sh`: the installed programs, key off,
    against a build of the pre-port sources. Since 14 Dec 2026 `install_checks.sh` and `clip_runs.sh`
    give the installed programs `sigma_vacuum=0`, so that they would run the step they ran then (not
    run again since);
  - `timing.sh`: the cost;
  - `default_checks.sh`: the checks of the default; `shipped_configs.sh` (`cpu` or `gpu`) and
    `shipped_configs_analysis.py`: the shipped configurations with both source steps;
    `scan_pins_check.py`: the keys the scan scripts pass; `scan_switch_runs.py`: the scan scripts'
    default scheme after its switch, run end to end on the GPU;
  - `analyse.py`: wall metrics and λdt (`python analyse.py v2`, or `v1`, `v3`, `tests`, `ensemble`);
  - `compare_cpu_gpu.py`: snapshot differences;
  - `stop_trace.py`: the last steps before a stop.
  - The runs used scratch builds in `C:/Users/marek/AppData/Local/Temp/ff_lstable` (C++ `new`, `new2`,
    `new3` and CUDA `build`, `build2`, `build3`: the three versions) and wrote there. The second
    version's sources are in `human_redable`, with `sigma_vacuum` added on 14 Dec 2026. `GPU=...`,
    `CPU=...` (`V1=`, `V2=` in `ensemble.sh`) select the programs: to run the second version's runs
    again with `human_redable/bin`, add `sigma_vacuum=0` to their keys, since `implicit_source=1` brings
    `sigma_vacuum=1` there; to run the runs without the key again, add `implicit_source=0`, since the
    programs there use the L-stable step without keys since 14 Dec 2026.
- `logs/`:
  - the toy models: `toy_source_step.txt`, `toy_balance.txt`;
  - the first version: `runs.txt`, `analysis.txt`, `stop_runs.txt`, `stop_trace_15000.txt`,
    `cpu_gpu.txt`, and `clip_runs.txt` (its tests);
  - the second version: `runs_v2.txt`, `analysis_v2.txt`, `trace_v2.txt`, `cpu_v2.txt`, `gpu_v2.txt`,
    `cpu_gpu_v2.txt`, `timing.txt`, `install_checks.txt`, `preport_checks.txt`;
  - the third version: `runs_v3.txt`, `analysis_v3.txt`, `ensemble_v3.txt`, and with the second
    `dt4_runs.txt`;
  - the first and second: `ensemble.txt`, `ensemble2.txt`, `analysis_ensemble.txt`,
    `trace_ensemble.txt`;
  - the default: `default_checks.txt`, `shipped_configs.txt`, `scan_pins_check.txt`,
    `fct_port_command.txt`;
  - the scan scripts' switch: `scan_switch_check.txt`, `scan_switch_runs.txt`.
