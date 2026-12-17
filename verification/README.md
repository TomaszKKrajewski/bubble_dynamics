# Verification suite

Fast runs of the project's `run.py` on the benchmark models of
Krajewski, Lewicki & Zych, *Hydrodynamical constraints on bubble wall velocity*,
PRD 108 (2023) 103523, [arXiv:2303.18216](https://arxiv.org/abs/2303.18216), with known results:
the stationary wall velocity ξ_w against the friction η (Fig. 5) and the three kinds of fluid
profile (deflagration, hybrid, detonation; Fig. 6).

Use it to check the code after changes, or on a new machine, before running expensive simulations.

## What runs

* **Solver: the project's own.** `run.py` and all solver modules (`Cevolution_functions`,
  `Cflux_corrected_transport`, `Cthermo`, `Csolver`, `Cscaled`, `matrices_*`) are used unchanged.
* **Model: the paper's.** This folder replaces only the model-specific modules: `parameters.py`,
  `lattice.py`, `Cpotential.pyx` (polynomial potential, same C interface as the project's
  `Cpotential.pxd`), `potential.py`, `bubble.py` and `initialization.py`.
  `run_case.py` puts this folder first on `sys.path`, so these shadow the project's versions.
* **Potential** (Eq. 3 of the paper, plus the radiation term, p = aT⁴ − V):
  V(φ,T) = ½γ(T² − T₀²)φ² − ⅓δTφ³ + ¼λφ⁴, a = π²g*/90, with Table I's benchmarks
  M1 (α = 0.005) and M2 (α = 0.05). g* = 34.25 is not quoted in the paper; it reproduces
  Table I's α (0.0046 and 0.0495). The bounce from CosmoTransitions gives S₃/Tₙ = 142.9 (M1)
  and 142.3 (M2), consistent with the paper's nucleation condition S₃/Tₙ ≈ 140.
* **Initial state:** critical bubble at Tₙ, T = Tₙ, v = 0 (as in the paper).
* **Step count:** `run.py` hard-codes 100 000 steps. `run_case.py` gives it a stand-in for `tqdm`
  that ends the loop after t_max/dt steps, and runs it headless.

## Quick start

```
python build_extensions.py      # once, and after editing Cpotential.pyx
python verify.py                # runs the verification set in parallel, prints PASS/FAIL
python verify.py --force        # rerun after changing the code (otherwise results are reused)
```

## Settings, runtime and the verification set

Lattice δr = 0.02 GeV⁻¹, δt = 0.002 GeV⁻¹ (δt/δr = 0.1 as in the paper), t_max = 20 GeV⁻¹,
R = 23 GeV⁻¹: 1150 points, 10 000 steps, 3–6.5 min per case (all cases run in parallel).
ξ_w is the slope of the wall position (φ = φ_b(Tₙ)/2) fitted on [t_max/2, t_max]; the type follows
from ξ_w against c_s and c_J, as in the paper.

| case | η/T_c | type | expected ξ_w | paper (Fig. 5) |
|---|---|---|---|---|
| M2_deflagration | 0.40 | deflagration | 0.4456 | 0.449 |
| M2_hybrid | 0.18 | hybrid | 0.6245 | 0.629 |
| M2_detonation | 0.09 | detonation | 0.8801 | 0.889 |
| M1_deflagration | 0.30 | deflagration | 0.3087 | 0.315 |
| M1_detonation | 0.05 | detonation | 0.8797 | 0.885 |

A case passes if the run finishes, the type matches and |ξ_w − expected| ≤ 0.01. First run on
28 Nov 2026: 5/5 passed, identical to the scan values, 3.5 min with the five cases in parallel.
The expected values sit 0.003–0.009 below the paper because t_max = 20 instead of 120.

## Known issues the suite exposes (see docs/code_summary.pdf)

* Grid-scale noise starts at r = 0 in every run, spreads at about the sound speed and fills the
  bubble interior (rms ≈ 0.013 in v at δt/δr = 0.1 on both δr = 0.02 and the paper's δr = 0.01).
  The `noise` column of `verify.py` tracks it. Its cause and an opt-in cure are described below.
* Four runs stopped with an overflow or NaN: the M2 hybrid at δt/δr = 0.2, and 3 of 23 weak M1
  deflagrations at δt/δr = 0.1 (η/T_c = 0.14, 0.25, 1.0). This was not the noise.
  - **Cause:** `advection()` in `../matrices_low_order_dynamically.py` allocated its two matrices
    with `np.ndarray`, i.e. uninitialised memory, and never sets five entries of each. Their sum
    overflowed at random, and `run.py` treats warnings as errors.
  - **Fix (29 Nov 2026):** `np.zeros`. The solution is unchanged (bit-identical), since those entries
    are never used.
  - **Check:** the `run.py` of that time (`experiments/run_original.py`) now finishes all four runs.
* In `run.py` the FCT limiter loop is disabled (`for m in range(0)`) and the low-order update is
  explicit, unlike the paper's description (backward Euler). Flux correction and the high-order
  scheme alone were tested on 11 Dec 2026; neither was adopted ("Flux-corrected transport" below).
* `../run_implicit.py` is `run.py` plus the paper's backward-Euler low-order step (Newton
  iterations with `lo_newton_fast`). Select it with `"driver": "run_implicit.py"` in a case
  (`suites/implicit_test.json`). Every failing test run finishes with it and ξ_w is unchanged, but
  the noise is not reduced and a step costs about three times as much.
* Fixes of the end-of-step source correction τ = τ_L − δt (G_H − G_L)/M are in `experiments/`
  (suite `suites/fix_tests.json`; docs/code_summary.pdf, Sec. 6.7). The noise disappears only with
  the implicit low-order step *and* the correction switched off, which shifts the hybrid profile
  by ~10% and failed for one detonation. Fix B (correction re-evaluated with the low-order fluid
  variables) changes neither ξ_w nor the profiles, costs nothing and let every failing test run
  finish, but leaves the noise.
* **Fix B is in `run.py` since 28 Nov 2026** (previous version: `experiments/run_original.py`).
  The verification set passes with it (ξ_w within 1e-4 of `expected.json`). Results in the
  scan/explore/implicit folders were produced with the previous `run.py`.
* **Cause of the noise (29 Nov 2026):** a sound-wave instability of the explicit fluid step:
  forward-Euler fluxes with a time-centred pressure gradient, and no upwind diffusion where the
  plasma is at rest (growth rate c_s² δt/(4 δr²); docs/code_summary.pdf, Sec. 6.8). An opt-in
  cure time-centres the fluxes too: `centred_fluxes = True` in the project's `parameters.py` for
  `run.py` (here the case key `centred_fluxes`: `python verify.py --set centred_fluxes=true`), and
  `centred_fluxes = 1` in the C++ and CUDA codes. With it the noise of the verification set is
  20–700 times lower and ξ_w moves by at most 2·10⁻⁴ (`runs/verify_centred_fluxes/`; C++:
  `../cpp/validation/verify_cpp.py --set centred_fluxes=1`).

## Flux-corrected transport (11 Dec 2026)

`run.py` computes and prelimits antidiffusive fluxes, but its limiter loop never runs, so the fluid
is advanced with the low-order (upwind) step alone. The loop was examined, a working FCT step
was tested on the verification set and compared with the high-order scheme alone, and the M2 hybrid
was repeated on finer lattices and, with FCT, to t = 40: drivers in `experiments/` (README there),
numbers, profiles and time histories in `experiments/fct_results/`, details in
docs/code_summary.pdf (Sec. 6.9).

* **The loop as written** (`limit_fluxes` in `../Cflux_corrected_transport.pyx`; code reading):
  - **Bounds:** Q± are differences of r²u times δr/r_i², while the flux sums P± carry the weight
    M_i ≈ r_i² δr, so R = Q/P is off by a factor 1/r_i².
  - **Not conservative:** R± of cell 0 is never computed but used for edge 0|1, whose two sides get
    different α.
  - **Stale and uninitialised values:** at cell 1 two neighbour values are left over from the
    previous call, and row N of the flux arrays is uninitialised (`np.ndarray`).
  - **Peak branch:** compares a value with increments.
  - **Node 0** receives the source correction twice.
  - **High-order flux:** mixes time levels, (τⁿ + p^{n+½}) v^{n+½}.
  - **The paper** (arXiv v2, App. B) describes its limiter only in words: Zalesak's limiter with
    peak preservation, using the values a distance δt|v| away (|v| set to 1) instead of the
    neighbouring nodes.

  Run once per step (`experiments/run_fct_as_written.py`, M2 deflagration), the loop limits
  4–69% (τ) and 16–96% (Z) of the edges at r < 1. The solution is the low-order one to four digits
  and the interior noise is 30% higher. A step took about three times as long (56 against 19 ms,
  under different machine load).
* **A working FCT step** (`experiments/run_fct.py`):
  - After the low-order step, fix B and the optional centred-flux correction, it adds the
    antidiffusive fluxes −δt (K_H F_H − K_L F_L). F_H are central fluxes of the state averaged over
    t and t + δt.
  - The fluxes are limited by Zalesak's limiter, with bounds from τ and Z over a cell and its two
    neighbours. There is one α per edge, so the step is conservative.
  - The corrected τ and Z stay within their bounds at every step (`fct_check`: four variants,
    10 000 steps each). Without the limiter (α = 1) the same check reports violations within
    500 steps.
* **Results, M2 hybrid on the verification lattice** (δr = 0.02, t = 20; reference: C++ with centred
  fluxes, δr and δt / 8):

  | run | ξ_w | v_max | T_max/T_c | shock width (cells) | noise |
  |---|---|---|---|---|---|
  | reference (δr/8) | 0.6334 | 0.2630 | 0.9300 | — | 1·10⁻⁷ |
  | low order, centred fluxes | 0.6247 | 0.2471 | 0.9208 | 5.6 | 1.7·10⁻⁵ |
  | FCT, centred fluxes | 0.6228 | 0.2619 | 0.9284 | 4.2 | 1.2·10⁻³ |
  | FCT, compressive edges only | 0.6243 | 0.2476 | 0.9214 | 4.2 | 8.9·10⁻⁵ |
  | same, one α, bounds × δt/δr | 0.6244 | 0.2473 | 0.9211 | 4.2 | 1.7·10⁻⁵ |
  | central fluxes, no limiter (α = 1) | 0.6281 | 0.2770 | 0.9375 | 4.5 | 2.0·10⁻⁴ |
  | high order alone | 0.6285 | 0.2771 | 0.9376 | 4.5 | 3.3·10⁻⁵ |
  | high order alone, `run.py`'s fluxes | 0.6421 | 0.3002 | 0.9533 | 4.6 | 3.4·10⁻⁵ |

  - **Standard FCT:** sharpens the shock and brings the shell's peak v and T to the reference. But
    on this lattice it removes the rarefaction behind the wall: v turns negative there (down to
    −0.03). The interior noise rises 70-fold.
  - **Other variants:** one α for τ and Z, bounds × δt/δr, predictor-state fluxes, no prelimiting
    and no correction on the first 10 edges each lower the noise by up to a factor 3. All of them,
    and unlimited central fluxes, lose the rarefaction on this lattice.
  - **Compressive edges only** (v falling outward): keeps the rarefaction and the sharp shock, but
    leaves v_max and T_max at the low-order values and puts a spike behind the shock.
  - **ξ_w:** no limited variant moves it towards the reference on this lattice. On the other four
    cases the variants change ξ_w by at most 7·10⁻⁴.
* **The high-order scheme alone** (`experiments/run_high_order.py`):
  - **What runs:** `run.py`'s high-order step (explicit midpoint rule, central fluxes) with its
    commented-out full step switched on, and no low-order step or limiter. This is what the
    authors' `../run_noFCT_HO.py` did; that driver no longer runs with the current modules, and it
    never recovered T, p, v at the end of a step.
  - **`run.py`'s fluxes are first order in time:** they combine τⁿ, Zⁿ with the half-step p, v. On
    the M2 hybrid ξ_w is 0.6421, 0.6365 and 0.6324 at δt, δt/2 and δt/4 (δr fixed).
  - **They are also unstable on finer lattices** (δt/δr fixed): at δr/2 the oscillations in the shell
    grow throughout the run (T 71–110 GeV at t = 20, ξ_w 0.681); at δr/4 the run is NaN by t = 13.
  - **With consistent fluxes** (τ, Z, p, v all of the half step) ξ_w is 0.6285–0.6292 for δt to δt/4.
    These are the fluxes of the α = 1 row, which differs in the predictor and keeps the end-of-step
    source correction. The two agree to 4·10⁻⁴ in ξ_w and 1·10⁻⁴ in v_max; their interior noise
    differs sixfold. "High order alone" below means this scheme.
  - **Other cases:** ξ_w is within 8·10⁻⁴ of the low-order step (M2 deflagration 0.4450 against
    0.4458, reference 0.4473); on the detonations and the M1 deflagration within 2·10⁻⁴.
  - **Cost:** 1.2 ms per step, against 12.4 for the low-order step with centred fluxes and 15.2 with
    FCT (M2 hybrid, 2000 steps, run one after another with two other runs on the machine).
* **Finer lattices, M2 hybrid** (δt/δr = 0.1, t = 20; low order on the finer lattices: C++ code):

  | lattice | scheme | ξ_w | v_max, 0.12 mean | v in the shell | v̄₋ at the back of the wall |
  |---|---|---|---|---|---|
  | δr | low order, centred fluxes | 0.6247 | 0.247 | 0.22–0.25 | 0.570 |
  | | FCT | 0.6228 | 0.262 | 0.24–0.27 | 0.631 |
  | | FCT, compressive edges | 0.6243 | 0.248 | 0.22–0.25 | 0.570 |
  | | high order alone | 0.6285 | 0.277 | 0.19–0.31 | 0.648 |
  | δr/2 | low order, centred fluxes | 0.6296 | 0.254 | 0.23–0.26 | 0.578 |
  | | FCT | 0.6326 | 0.263 | 0.23–0.27 | 0.594 |
  | | FCT, compressive edges | 0.6294 | 0.255 | 0.23–0.26 | 0.578 |
  | | high order alone | 0.6389 | 0.268 | 0.11–0.32 | 0.596 |
  | δr/4 | low order, centred fluxes | 0.6321 | 0.258 | 0.23–0.26 | 0.581 |
  | | FCT | 0.6341 | 0.262 | 0.23–0.27 | 0.587 |
  | | high order alone | 0.6414 | 0.267 | 0.07–0.35 | 0.588 |
  | δr/8 | low order (reference) | 0.6334 | 0.260 | 0.23–0.26 | 0.583 |

  v_max: maximum of the running mean of v over a fixed width of 0.12 GeV⁻¹. v in the shell: range of
  v at 0.02 < r − R_w < 0.30. v̄₋ = (ξ_w − v)/(1 − ξ_w v): flow speed in the wall frame where φ is
  0.99 of its broken-phase value (`summary.csv` also has 0.95). The broken-phase sound speed there is
  0.575–0.578 in every run (M2 potential; 1/√3 = 0.5774).
  - **FCT keeps the rarefaction at δr/2 and δr/4.** Against the first-order extrapolation of the
    low-order values (0.6346 for 10 < t < 20), its ξ_w is 0.0020 low at δr/2 and 0.0005 low at δr/4.
    The low-order step is 0.0050, 0.0025 and 0.0012 low at δr/2, δr/4 and δr/8, so FCT at δr/4 is
    closer than the low order at δr/8. Two FCT lattices give no convergence order. FCT's wall speed
    drifts within the window (δr/2: 0.6322 for 10 < t < 15, 0.6330 for 15 < t < 20; δr/4: 0.6340
    and 0.6342); the low order's changes by at most 2·10⁻⁴.
  - **In the shell** FCT at δr/4 has v_max = 0.262 (reference 0.260, extrapolated 0.262), but v
    oscillates about the reference profile. Between the front of the wall and the shock it has 11
    local extrema at δr/4 and 5 at δr/2, where the references have at most one, and it deviates from
    its 0.06-wide running mean by up to 0.013 and 0.019 (rms 0.006 and 0.011; references below
    3·10⁻⁴). The range of v over a fixed window (the table's column) does not show this; an earlier
    version of this section read it as no ringing.
  - **Cost** (`run.py`, 2000 steps each, run alone one after another): the low-order step takes 12.0, 23.3,
    45.5 and 90.5 ms per step at δr, δr/2, δr/4 and δr/8, FCT 14.9, 28.9 and 55.6 ms (1.23 times as
    much). To t = 20, FCT at δr/2 costs 0.32 of the low order at δr/4, and FCT at δr/4 0.31 of the
    low order at δr/8. FCT exists only in `run.py`; the C++ code ran the low order at δr/8 to t = 40
    (12 800 cells) in 8.6 minutes on 4 threads.
  - **Interior noise:** see "Interior noise with FCT" below.
  - **Compressive edges only** at δr/2 is the low-order step with a sharper shock (4.3 against 5.8
    cells).
  - **The high-order scheme alone** keeps the rarefaction from δr/2 on, but the shell rings, the
    range of v there widens with refinement, and ξ_w does not approach the reference over this
    range. The running mean of v does approach it.
  - **The low-order step converges at first order:** the successive differences of ξ_w are 0.0049,
    0.0025 and 0.0013.
* **Later times, M2 hybrid** (R = 32, so that the shock, at r ≈ 26 by t = 40, stays clear of the
  boundary; up to t = 20 these runs reproduce the R = 23 ones to 2·10⁻¹²):

  | lattice | scheme | ξ_w, 10 < t < 20 | 20 < t < 30 | 30 < t < 40 | v̄₋, t = 40 | v_max, t = 40 | rarefaction, t = 40 |
  |---|---|---|---|---|---|---|---|
  | δr/2 | low order, centred fluxes | 0.6296 | 0.6294 | 0.6292 | 0.572 | 0.263 | 0.044 |
  | | FCT | 0.6326 | 0.6331 | 0.6333 | 0.589 | 0.270 | 0.042 |
  | δr/4 | low order, centred fluxes | 0.6321 | 0.6321 | 0.6320 | 0.575 | 0.266 | 0.046 |
  | δr/8 | low order (reference) | 0.6334 | 0.6334 | 0.6334 | 0.577 | 0.268 | 0.047 |
  | | first-order extrapolation | 0.6346 | 0.6348 | 0.6349 | | 0.270 | |

  ξ_w: linear fit of R_w(t) over the window. v_max: 0.12-wide running mean. Rarefaction: smallest v
  at 0.1 < R_w − r < 0.5, positive with a rarefaction behind the wall and negative on the strong
  branch (FCT at δr: −0.029 at t = 20). Time histories: `experiments/fct_results/vbar_history.csv`.
  - **No branch switch:** FCT at δr/2 stays a hybrid to t = 40. After t = 10, v̄₋ changes by at most
    0.003 between snapshots (0.5 apart), and the rarefaction keeps widening as in the reference. At
    δr the jump came at t ≈ 8; a delay growing like 1/δr or 1/δr² would have put it at t ≈ 15 or 30.
  - **But v̄₋ stays about 0.01 above the reference** from t = 20 to 40 (0.594 to 0.589, against
    0.583 to 0.577; c_s = 0.576), on the supersonic side, where the low order is on the other. The
    gap does not close in time. At δr/4 it is 0.004 at t = 20.
  - **ξ_w:** FCT at δr/2 moves from between the low order at δr/4 and δr/8 (10 < t < 20) to within
    2·10⁻⁴ of the low order at δr/8 (30 < t < 40); the low-order values change by at most 4·10⁻⁴.
    Its v_max at t = 40 equals the extrapolated low-order value.
* **Interior noise with FCT:**
  - **Where it is:** the per-cell measure (rms of v minus its 6-cell mean in r < R_w/2) is 6.7·10⁻⁴
    at δr/2 and 3.5·10⁻⁴ at δr/4 at t = 20, 500 and 760 times the low order's on the same lattice,
    and it comes from the bubble centre. At r < 0.25 the largest |v| after t = 5, over every snapshot
    (1, 0.5 and 0.25 time units apart), is 0.030 (δr), 0.034 (δr/2, to t = 40; 0.027 to t = 20) and
    0.048 (δr/4), against below 10⁻⁴ for the low order on the finer lattices and below 10⁻³ for the
    high order alone. It neither shrinks with refinement nor decays in time.
  - **Elsewhere in the interior** (1 < r < R_w/2) FCT's v is the size of the low order's residual
    transient on the same lattice (rms 2.4·10⁻⁴ against 1.6·10⁻⁴ at δr/2, 1.3·10⁻⁴ against
    1.1·10⁻⁴ at δr/4, t = 20) and decays (1.0·10⁻⁴ against 0.4·10⁻⁴ at δr/2, t = 40). Its
    grid-scale part is still far above the low order's: at 1 < r < 3 the rms of v minus its 6-cell
    mean is 3·10⁻⁴ (δr/2) and 1·10⁻⁴ (δr/4) at t = 20, against 4·10⁻⁸ for the low order at δr/4.
  - **Which runs show it:** every run that adds antidiffusive fluxes to the low-order step, most of
    all with the limiter. At δr the largest |v| at the centre is 0.030 with FCT, 0.007 with α = 1
    (no limiter) and 0.003 with compressive edges only, against 0.0006 for the high order alone.
    Switching off the correction on the first ten edges (r < 0.2 at δr) leaves it unchanged. Its
    cause, and whether it is made at the centre or is noise from further out focused there, was not
    determined; the acoustic dissipation of the redesigned step (below) reduces it to about 10⁻³.
* **What goes wrong at δr = 0.02** (observations; the cause was not identified):
  - **The failing runs are strong deflagrations.** In the wall frame, the flow leaves the wall
    supersonically (v̄₋ = 0.63–0.65 against c_s = 0.578), whereas a hybrid's flow leaves it at c_s
    (Jouguet condition) and then has its rarefaction. In every other run v̄₋ is 0.57–0.60.
  - **The rarefaction does form.** Up to t = 7, FCT, α = 1 and the high-order scheme alone follow the
    reference (v̄₋ ≈ 0.60 at t = 6–7, against 0.594). Between the snapshots at t = 7 and 8 all three
    jump to the strong branch (0.63) and stay there. In the low-order step and the compressive
    variant v̄₋ keeps falling to a minimum of 0.55–0.57 at t = 8 and then returns to 0.575. There is
    no jump at δr/2 up to t = 40, nor at δr/4 up to t = 20. (Snapshots every time unit at δr; wall
    speed from a linear fit over t ± 1.1; `experiments/fct_results/vbar_history.csv`.)
  - **Revised reading:** the earlier one, that the fan collapses once the upwind diffusion is
    removed, holds only on this lattice.
  - **Not the textbook sonic-point failure:** in the lab frame no characteristic speed changes sign
    (v ≪ c_s), so this is not the transonic-rarefaction failure known from upwind schemes.
* **A redesigned FCT step** (`experiments/run_fct2.py` with the case keys `fct_acoustic = 1` and
  `fct_exp_pre = 0.02`; with neither set it reproduces `run_fct.py` bit for bit, every field over
  1500 steps of the M2 hybrid):
  - **Acoustic dissipation in the low-order step.** The low-order step damps only through its upwind
    dissipation, which is proportional to |v|; its pressure gradient is a centred source. So its
    solution, whose local extrema bound the corrected one, can carry grid-scale sound waves, and the
    limiter admits them. The redesigned low-order step adds on every edge the dissipation of a Rusanov
    flux for the largest signal speed λ = (|v| + c)/(1 + |v| c), with c = 1 as an upper bound for any
    equation of state, less the |v| it already has: g_e = ½ δt r²_{e+1} [max(λ_e, λ_{e+1}) −
    max(|v_e|, |v_{e+1}|)] (u_{e+1} − u_e) for u = τ, Z at t. FCT returns g_e with the antidiffusive
    flux, so with α = 1 the step is unchanged; the extra dissipation stays where the limiter cuts the
    correction.
  - **Expansion cap.** Before the limiter, the advective part of the antidiffusive flux on an edge
    across which the time-averaged v rises by Δv > 0 is multiplied by max(0, 1 − Δv/δ), δ = 0.02. A
    smooth expansion has Δv = O(δr), so the cap tends to 1 as δr → 0. In the M2 hybrid's wall v rises
    by about 0.02 per cell at δr: there the advective correction is switched off on the verification
    lattice and roughly halved at δr/2.
  - **How the two parts were found** (M2 hybrid at δr, t = 20; every row is in
    `experiments/fct_results/summary.csv`):

    | run | ξ_w | v_max | v̄₋ | rarefaction | centre | noise | extrema |
    |---|---|---|---|---|---|---|---|
    | low order, centred fluxes | 0.6247 | 0.247 | 0.570 | +0.026 | 4·10⁻⁴ | 1.7·10⁻⁵ | 0 |
    | FCT | 0.6228 | 0.262 | 0.631 | −0.029 | 0.030 | 1.2·10⁻³ | 3 |
    | FCT outside the wall only | 0.6243 | 0.249 | 0.566 | +0.022 | 0.007 | 3.6·10⁻⁴ | 3 |
    | FCT in the wall only | 0.6230 | 0.261 | 0.632 | −0.023 | 0.026 | 6.9·10⁻⁴ | 0 |
    | FCT + failsafe, 5 variants | 0.6223–0.6226 | 0.262 | 0.631–0.632 | −0.03 | 0.017–0.038 | (0.6–1.8)·10⁻³ | 3–4 |
    | FCT + cap, δ = 0.005–0.08 | 0.6245–0.6252 | 0.248–0.254 | 0.568–0.596 | 0.012–0.027 | 0.003–0.010 | (0.8–3.8)·10⁻⁴ | 1–3 |
    | FCT, wall: compressive edges only | 0.6241 | 0.249 | 0.566 | +0.023 | 0.008 | 2.8·10⁻⁴ | 3 |
    | acoustic dissipation, no cap | 0.6254 | 0.256 | 0.606 | +0.012 | 1.2·10⁻³ | 5.8·10⁻⁶ | 1 |
    | acoustic + cap 0.02 after the limiter | 0.6270 | 0.240 | 0.537 | +0.052 | 1.6·10⁻⁴ | 1.9·10⁻⁶ | — |
    | **acoustic + cap 0.02 before (redesign)** | 0.6253 | 0.250 | 0.569 | +0.023 | 1.1·10⁻³ | 2.3·10⁻⁵ | 0 |
    | acoustic + cap 0.04 before | 0.6251 | 0.252 | 0.582 | +0.018 | 1.3·10⁻³ | 1.4·10⁻⁵ | 1 |
    | acoustic + cap 0.08 before | 0.6248 | 0.255 | 0.595 | +0.011 | 7·10⁻⁴ | 6.1·10⁻⁶ | 1 |
    | reference (δr/8) | 0.6334 | 0.260 | 0.583 | +0.028 | 6·10⁻⁵ | 1.3·10⁻⁷ | 0 |

    ξ_w: fit over 10 < t < 20; v_max: 0.12-wide running mean; centre: largest |v| at r < 0.25 over the
    snapshots from t = 5; noise: rms of v minus its 6-cell mean in r < R_w/2; extrema: local extrema
    of v between the front of the wall (φ < 0.01 φ_b) and 0.03 before the shock (—: fewer than nine
    cells there). "Outside the wall": edges with φ < 0.01 φ_b or > 0.99 φ_b on both cells. Failsafe
    limiting (Kuzmin, Möller, Shadid, Shashkov, J. Comput. Phys. 229 (2010) 8766): the correction is
    switched off next to any cell whose corrected v and/or T leaves the range of the low-order values
    around it.
    - **The switch to the strong branch starts in the wall:** FCT outside the wall keeps the
      rarefaction, FCT in the wall alone loses it, and capping the correction on expanding edges keeps
      it for every δ tried. That the cap acts as an entropy condition, keeping the central correction
      from steepening the expansion at the back of the wall into a jump, is an interpretation; in the
      lab frame no characteristic speed changes sign there.
    - **The caps leave the noise**, and failsafe limiting neither keeps the rarefaction nor removes
      the noise. The acoustic dissipation alone brings the centre to 10⁻³ and the per-cell noise below
      the low order's, and keeps the rarefaction to t = 20, but only just (indicator 0.000 at t = 8,
      v̄₋ = 0.606 at t = 20).
    - **The cap must spare the returned acoustic dissipation:** applied after the limiter to the whole
      correction it leaves the profile more diffuse than the low-order one. Widening the bounds at
      smooth extrema (`fct_relax`) adds noise; c = 0.6 instead of 1 gives the same results.
  - **Results, M2 hybrid** (t = 20, δt/δr = 0.1; low order on the finer lattices: C++ code; columns as
    above):

    | lattice | scheme | ξ_w | v_max | v̄₋ | rarefaction | centre | extrema |
    |---|---|---|---|---|---|---|---|
    | δr | low order, centred fluxes | 0.6247 | 0.247 | 0.570 | +0.026 | 4·10⁻⁴ | 0 |
    | | FCT | 0.6228 | 0.262 | 0.631 | −0.029 | 0.030 | 3 |
    | | redesigned FCT | 0.6253 | 0.250 | 0.569 | +0.023 | 1.1·10⁻³ | 0 |
    | | redesigned, cap 0.04 | 0.6251 | 0.252 | 0.582 | +0.018 | 1.3·10⁻³ | 1 |
    | δr/2 | low order, centred fluxes | 0.6296 | 0.254 | 0.578 | +0.028 | 9·10⁻⁵ | 0 |
    | | FCT | 0.6326 | 0.263 | 0.594 | +0.024 | 0.027 | 5 |
    | | redesigned FCT | 0.6308 | 0.257 | 0.583 | +0.025 | 1.0·10⁻³ | 0 |
    | | redesigned, cap 0.04 | 0.6314 | 0.259 | 0.589 | +0.024 | 7·10⁻⁴ | 0 |
    | δr/4 | low order, centred fluxes | 0.6321 | 0.258 | 0.581 | +0.028 | 6·10⁻⁵ | 1 |
    | | FCT | 0.6341 | 0.262 | 0.587 | +0.027 | 0.048 | 11 |
    | | redesigned FCT | 0.6334 | 0.261 | 0.586 | +0.027 | 4·10⁻⁴ | 0 |
    | | redesigned, cap 0.04 | 0.6337 | 0.261 | 0.587 | +0.027 | 6·10⁻⁴ | 0 |
    | δr/8 | low order (reference) | 0.6334 | 0.260 | 0.583 | +0.028 | 6·10⁻⁵ | 0 |
    | | first-order extrapolation | 0.6346 | 0.262 | | | | |

    - **It keeps the hybrid on the verification lattice**, to t = 40 (R = 32): the rarefaction
      indicator is positive in every snapshot from t = 6 on (the reference's from t = 8, after values
      within 4·10⁻⁴ of zero), and ξ_w is 0.6253, 0.6248 and 0.6246 for 10–20, 20–30 and 30–40, a
      drift like the low order's on that lattice (0.6247, 0.6240, 0.6237). There its accuracy is the low order's, with FCT's
      sharper shock (4.3 cells against 5.6).
    - **On the finer lattices it keeps more of FCT's gain the finer the lattice**, as the cap fades:
      ξ_w is 0.6308 at δr/2 and 0.6334 at δr/4, against 0.6296 and 0.6321 for the low order and
      0.6326 and 0.6341 for FCT (40 % and 60 % of FCT's gain). At δr/4 it equals the low order's at
      δr/8, and v_max = 0.261 (reference 0.260, extrapolated 0.262, FCT 0.262). v̄₋ is within 0.003
      of the reference on both lattices; FCT's is 0.011 and 0.004 above it.
    - **The cap's threshold trades accuracy for margin:** with δ = 0.04, ξ_w is 0.6314 at δr/2 and
      0.6337 at δr/4 (60 % and 80 % of FCT's gain), but v̄₋ = 0.589 at δr/2, and on the verification
      lattice the rarefaction is weaker (0.018 against 0.023 at t = 20; reference 0.028), though it
      too lasts to t = 40.
    - **FCT's centre disturbance and shell oscillations are reduced, not removed.** The largest |v|
      at r < 0.25 after t = 5 is 1.1·10⁻³, 1.0·10⁻³ and 4·10⁻⁴ at δr, δr/2 and δr/4: 30–100 times
      below FCT's (0.030, 0.027, 0.048) but 3–11 times the low order's (4·10⁻⁴, 9·10⁻⁵, 6·10⁻⁵).
      These are single pulses crossing the centre; the median over the snapshots, (0.8–1.2)·10⁻⁴,
      does not fall with refinement, while the low order's does (2.5·10⁻⁴, 6·10⁻⁵, 2·10⁻⁵).
    - **The shell is terraced instead of oscillating.** Between the front of the wall and the shock v
      has no local extremum on any lattice (FCT: 3, 5, 11), but its slope alternates between about 0
      and −0.35 with a period of 7–12 cells (reference: −0.13 to −0.16), FCT's known staircase
      artefact. The deviation from the 0.06-wide running mean, up to 0.8·10⁻³, 1.5·10⁻³ and
      1.2·10⁻³ at δr, δr/2, δr/4, is about a tenth of FCT's (7.5·10⁻³, 0.019, 0.013) but 2, 6 and
      26 times the low order's (3.4·10⁻⁴, 2.5·10⁻⁴, 4.7·10⁻⁵), and it shrinks little from δr/2 to
      δr/4. Neither residual was investigated further.
    - **Later times at δr/2:** ξ_w stays at 0.6308 for 10–20, 20–30 and 30–40 (cap 0.04:
      0.6314–0.6316), while FCT's rises from 0.6326 to 0.6333. At t = 40, v̄₋ = 0.579 (reference
      0.577, FCT 0.589), v_max = 0.266 (reference 0.268, FCT 0.270), and the shell has no local
      extremum (FCT: 15).
    - **Other cases** (δr): ξ_w within 3·10⁻⁴ of the low order's; interior noise below the low order's
      (M2 deflagration 3·10⁻⁷ against 7·10⁻⁴; the δr/4 reference has 6·10⁻⁷).
    - **Cost:** that of FCT: 14.8, 28.6 and 55.7 ms per step at δr, δr/2 and δr/4 (FCT 15.2, 28.7,
      55.7; low order 12.1 at δr; M2 hybrid, 2000 steps each, run alone one after another). To t = 20
      at δr/4 it costs 0.31 of `run.py`'s low order at δr/8.
* **Scope:**
  - Tested: the polynomial cases at δr = 0.02; the M2 hybrid at δr/2 (FCT and the redesigned step to
    t = 40; FCT's compressive variant and the high order alone to t = 20) and at δr/4 (FCT, the
    redesigned step and the high order alone, to t = 20); the redesigned step to t = 40 at δr.
  - Tested on the conformal benchmark too (11 Dec 2026; C++ and CUDA port in `experiments/fct_port`):
    its hybrids at η = 2000 and 7000 GeV and its η = 0 hybrid, on lattices from 8 to 1/2 times its
    scan lattice (see Status).
  - Not tested: FCT and the redesigned step at δr/4 after t = 20; other polynomial hybrids. The cap's
    δ is an absolute rise of v per cell, chosen on this hybrid (Δv ≈ 0.02 per cell in its wall at δr).
    The benchmark's walls rise by 0.02–0.035 per cell on 4 times its scan lattice, and there the cap
    costs 75% of FCT's gain in ξ_w.
  - The δt/δr bound is a reading of the paper's light-cone description, not its limiter.
* **Status:** `run.py`, C++ and CUDA keep the low-order step. FCT and the redesign exist in
  `experiments/run_fct.py` and `run_fct2.py`, and for the C++ and CUDA codes as opt-in keys of an
  experimental build (`experiments/fct_port`). Standard FCT fails on the hybrid on the verification lattice and leaves a disturbance at the
  bubble centre (largest |v| 0.03–0.05) and oscillations in the shell on every lattice. The redesigned
  step (`run_fct2.py`) keeps the hybrid at δr = 0.02 (to t = 40) and reduces both by one to two orders
  of magnitude: centre pulses of about 10⁻³ and a terraced shell profile remain, above the low
  order's. On δr/2 and δr/4 it keeps part of FCT's gain in ξ_w and v_max; v̄₋ is at the reference
  value at δr/2 (FCT 0.011 above) and 0.003 above it at δr/4, like FCT's. At δr its accuracy is the
  low order's.
  - On the conformal benchmark (docs/code_summary.pdf, Sec. "The redesign on the conformal
    benchmark") FCT keeps the hybrids wherever the wall is 30 or more cells wide, and its wall speeds
    are then nearly independent of the lattice, but it overshoots behind the shock, oscillates in the
    rarefaction and the shell, and stopped in the η = 0 hybrid. The redesign has none of these
    defects but keeps only 25–87% of FCT's gain; without the cap it keeps all of it. Every variant
    leaves a disturbance at the bubble centre (largest |v| 0.02–0.07 at η = 2000 GeV, where refinement
    does not reduce it).

## Reproducing Fig. 5

```
python run_suite.py suites/fig5_scan.json --jobs 14   # 46 runs, about 21 min on 20 logical cores
python analyze.py runs/fig5_scan                      # summary.csv/json, fig5_reproduction.png
```
All finished runs agree with the paper within 0.011 except M2 at η/T_c = 0.01 (wall too thin for
δr = 0.02). The M2 hybrid window (η/T_c = 0.17–0.22) and both jumps across the velocity gap are
reproduced.

## Files

| file | purpose |
|---|---|
| `verify.py` | runs the verification set (`expected.json`) and compares with the expected values |
| `expected.json` | the set: cases, lattice settings, expected ξ_w and type, tolerance |
| `run_suite.py` | runs any suite file in parallel (`suites/*.json`), one process per case |
| `run_case.py` | runs one case directory (`case.json`) with the project's `run.py` |
| `analyze.py` | wall tracking, ξ_w fit, classification, Fig. 5 / Fig. 6-style plots |
| `models.py` | benchmark parameters, α, c_J, classification, enthalpy |
| `reference/fig5_digitized.csv` | the 128 points of the paper's Fig. 5, read from the arXiv PDF's vector graphics |
| `suites/fig5_scan.json` | η scan for M1 and M2 (reproduction of Fig. 5) |
| `build_extensions.py`, `_build_env.py` | compile the polynomial `Cpotential` (MSVC, or MinGW gcc as fallback) |

Results go to `runs/<suite>/<case>/`: `run.py`'s own `profiles_step_new<k>.npz` (every 500 steps),
its last `plots_new<k>.pdf`, `log.txt` and `run_info.json`.
