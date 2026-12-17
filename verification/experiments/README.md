# Experimental time-loop variants

Tests of fixes for the grid-scale noise (below) and of flux-corrected transport (last section).
None of these files is a supported driver.

## Fixes for the grid-scale noise (Nov 2026)

Each file is `run.py` (or `../../run_implicit.py`) with one change to the end-of-step source
correction `tau = tau_L - dt (G_H - G_L)/M` (likewise Z). They were run through the verification
launcher with `"driver": "<absolute path to the file>"`; results in docs/code_summary.pdf, Sec. 6.7.

Fix B was applied to `../../run.py` on 28 Nov 2026 (same code, with explanatory comments);
`run_original.py` is the `run.py` from before that change, byte for byte, to compare or revert.

| file | change |
|---|---|
| `run_original.py` | `run.py` before fix B (the version the variants below were made from) |
| `run_fixA.py` | correction switched off |
| `run_fixB.py` | high-order sources re-evaluated with the field at n+1/2 (as in run.py) but T, v, p and d_r p from the low-order solution averaged over n and n+1 |
| `run_fixC.py` | correction smoothed with a conservative 1-2-1 filter |
| `run_implicit_fixA.py` | run_implicit.py with the correction switched off |
| `run_implicit_fixB.py` | run_implicit.py with fix B |

Summary: fix B changes neither xi_w nor the profiles (<= 0.2% on the verification cases), costs
nothing extra and let every run that run.py could not finish complete, but leaves the noise as it is.
The noise disappears only with run_implicit_fixA.py (20-400x lower), which however shifts the hybrid
profile by ~10% and failed (NaN at t = 5) for the M2 detonation at eta/Tc = 0.09.

## Flux-corrected transport (11 Dec 2026)

`run.py` computes antidiffusive fluxes but never adds them: its limiter loop is `for m in range(0)`.
The first three drivers below switch flux correction on; the last runs the high-order scheme alone,
for comparison. They are selected with `"driver"` in a case, relative
to the project folder, e.g. `python verify.py --runs-dir runs/fct --set driver=verification/experiments/run_fct.py`.
Findings: `../README.md`, "Flux-corrected transport"; numbers and profiles: `fct_results/`.

| file | change |
|---|---|
| `run_fct_as_written.py` | `run.py` of 11 Dec 2026 with its own limiter loop run once (`range(1)`), printing every 500 steps where the limiter acts |
| `run_fct.py` | `run.py` plus a corrected FCT step after the low-order step, fix B and (optionally) the centred-flux correction: antidiffusive fluxes −δt (K_H F_H − K_L F_L) between central fluxes of the state averaged over t and t + δt and the low-order fluxes of the step, prelimited and limited by Zalesak's limiter (bounds: extrema of the low-order τ, Z over a cell and its two neighbours), one α per edge, conservative |
| `run_fct2.py` | `run_fct.py` plus the redesign of 11 Dec 2026 and the variants screened for it (keys below); with none of its extra keys set it gives `run_fct.py`'s results bit for bit. The redesigned step is `fct_acoustic` = 1 with `fct_exp_pre` = 0.02 |
| `fct_port/` | FCT and the redesign ported to the C++ and CUDA codes as opt-in keys (`fct`, `fct_acoustic`, `fct_exp_pre`) of an experimental build, to test them on the conformal benchmark; its `README.md` has the build, the checks and the run scripts. `cpp/` and `cuda/` are unchanged |
| `fct_admissible/` | the admissibility limiter (13 Dec 2026): why the redesign stopped on the g_BL = 0.3 point, the prototype in scratch builds of `human_redable` and its tests, and the checks of its adoption into `human_redable` as `fct_admissible` (default 0.5) |
| `implicit_source/` | the L-stable source step (13 Dec 2026): its design, toy models, the port into both programs of `human_redable` as the key `implicit_source` (opt-in at first, the default with `fct = 1` since 14 Dec 2026), and its tests on the g_BL = 0.3 point (the upwind step runs η = 7·10⁴ and 10⁵ with dt, the default scheme 3·10⁴, 7·10⁴ and 10⁵; the default scheme still stops in 5 of 9 runs at 1.5·10⁴–5·10⁴, without the corrected rate of `stop_stages/` that `implicit_source=1` brings since 14 Dec 2026); the checks of making it the default, runs of the shipped configurations with both source steps, and the checks of the scan scripts' switch to it (15 Dec 2026) |
| `stop_stages/` | what drives the default scheme's remaining stops with `implicit_source` (13–14 Dec 2026): a debug build of `field_fluid` with per-stage taps and restarts from the GPU runs' snapshots, stage budgets of five stops, and restarts with one change at a time (at 1.5·10⁴ and 2·10⁴ the low-order damping, whose rate leaves out the vacuum energy's change as the field moves, turns a spike node; at 5·10⁴ the explicit predictor fails first); then the corrected rate in scratch builds of both programs, where 20 of 20 GPU runs reached t = 0.1 (second version: 15 of 20), its installation as the key `sigma_vacuum` (14 Dec 2026), a check of the faster walls it gives at 10⁵ against runs with dt/2 (in its favour), and making it the default with `implicit_source=1` (the same day) |
| `code_review/` | the code review of `human_redable` of 15 Dec 2026: the reviewer's report, what was applied (`review.diff`: the formulas both programs use written once, in `src/step_formulas.hpp`, and the fluid step's keys as one structure; no result changes), later the same day findings 3-6 (`review_3to6.diff`: the GPU program takes the model's constants from the potentials of `src`, its time loop split into the kernels' headers and a class, the steps of the two `main()`s written once, `validate.py --current --long`; no result changes), the decisions left to the user, and the tests after each. The diffs in the other folders here apply to the sources of 14 Dec 2026, which `patch -R -p1 < code_review/review_3to6.diff` and then `patch -R -p1 < code_review/review.diff` give back |
| `fct_acoustic/` | the default fluid step with and without its acoustic dissipation (16 Dec 2026; GPU, the build of 15 Dec, `fct_acoustic=0` with every other key of the default): on the conformal benchmark the wall speeds are the same (ξ_w within 4·10⁻⁵), but without it v overshoots behind the shock by 0.027–0.039, as with plain FCT; its shell has local extrema at η = 7000 GeV and on the coarse lattice, but none at η = 1200 → 0 GeV, where the default's has 4, and its centre is worse at η = 7000 GeV and better on the coarse lattice; on the g_BL = 0.3 point it stops at η ≈ 10⁴ and 3·10⁴ GeV in 6 of 6 runs (η ± 0.1 %), where the default runs |
| `fct_acoustic/limiter_1216/` | the limiter of the `Cflux_corrected_transport.pyx` of 16 Dec 2026 in place of Zalesak's, one call per step after fix B (Python on M2, in the redesign of 11 Dec, with the compiled module; C++/CUDA, in today's default step, with a port in a test build, `port.diff`; results in `fct_acoustic/README.md`; called once it is the limiter of 27 Nov, and only M2 had repeated calls): on M2 it holds back 99.8 % of the antidiffusive flux and the run is the one without antidiffusion (ξ_w 0.6538 against Zalesak's 0.6253, reference 0.6334); on the conformal benchmark its factors are 0 or 1 and the runs oscillate (56–501 local extrema in the shell in three of four cases, |v| up to 0.41 at the centre; on the coarse lattice more than with no limiter); at g_BL = 0.3 it is nearly closed and all seven runs reach the end; the module reads memory it never wrote at nodes 0, 1 and N − 1 |
| `run_high_order.py` | `run.py` with the fluid advanced by its own high-order step alone (explicit midpoint rule, central fluxes): the full step its high-order block leaves commented out is switched on, as in the original `../../run_noFCT_HO.py` (which no longer runs with the current modules), and the low-order step, limiter loop and end-of-step corrections are removed. Case key `ho_flux`: `"code"` (default; fluxes (τⁿ + p^{n+½}) v^{n+½} as in `run.py`) or `"midpoint"` ((τ* + p*) v* of the half step) |

Case keys of `run_fct.py` (FCT is always on; `centred_fluxes` as for `run.py`):

| key | default | meaning |
|---|---|---|
| `fct_comp` | false | antidiffusion only on compressive edges (v falls outward) |
| `fct_sync` | false | one α per edge for τ and Z (the smaller of the two) |
| `fct_bound` | 1 | scale of the bounds; 0.1 = δt/δr allows the values interpolated a distance δt (light cone) away |
| `fct_alpha` | null | 0 or 1: no limiter, every flux multiplied by that value |
| `fct_ho` | "mid" | "predictor": high-order fluxes (τ* + p_H) v_H of the high-order half step |
| `fct_prelim` | true | prelimiting (drop fluxes pointing down the low-order gradient) |
| `fct_skip` | 0 | no correction on the first k edges |
| `fct_check` | false | check after every step that the corrected τ, Z stay within their bounds; prints the largest violation at the end |

Further case keys of `run_fct2.py` (all off by default):

| key | default | meaning |
|---|---|---|
| `fct_acoustic` | 0 | c > 0: the low-order step gets, on every edge, the dissipation of a Rusanov flux for the signal speed (\|v\| + c)/(1 + \|v\| c) minus the \|v\| it already has (on τ, Z at t); FCT returns it as antidiffusion. 1 = speed of light. Redesign: 1 |
| `fct_exp_pre` | 0 | expansion cap δ: before the limiter, the advective antidiffusive flux on an edge across which the time-averaged v rises by Δv > 0 is multiplied by max(0, 1 − Δv/δ). Redesign: 0.02 |
| `fct_exp` | 0 | the same cap applied to α after the limiter, i.e. to the whole correction including the returned acoustic dissipation |
| `fct_comp_region` | "" | no correction on expanding edges in these parts of the bubble: "sym", "wall", "broken" or "all", joined by "+" |
| `fct_region` | "all" | correction only on edges in these parts: "sym" (φ < 0.01 φ_b on both cells), "broken" (φ > 0.99 φ_b on both), "wall" (the rest), joined by "+"; φ_b = max φ |
| `fct_failsafe` | "" | failsafe limiting (Kuzmin et al. 2010) of "v", "T", "p" (joined by "+"): the edges of a cell whose corrected value leaves the range of the low-order values over the cell and its neighbours are multiplied by `fct_fs_factor` (default 0) for `fct_fs_iters` (default 3) passes, then set to 0, until no cell leaves it |
| `fct_relax` | 0 | bounds widened at smooth extrema by this multiple of the minmod of the second differences of the cell and its neighbours |
| `fct_admissible` | 0 | κ > 0: after the limiter, both fluxes of an edge are multiplied by one factor, so that q = τ − V_T(φ, 0) − \|Z\| of each of its two cells keeps at least κ times its value before the correction (the admissibility limiter of `human_redable`, whose default is 0.5; `fct_admissible/`). Prints the number of edge-steps cut. V_T(φ, 0) is that of the verification models M1, M2; the conformal `Cpotential.pyx` of the project folder would need V₀(φ) instead, since its V_T divides by T² |
| `fct_limiter` | 0 | 1: the limiter of 16 Dec 2026 (`limit_fluxes` of `fct_acoustic/limiter_1216/Cflux_corrected_transport_1216.pyx`, built by `fct_acoustic/scripts/build_limiter_1216.py`) in place of Zalesak's, with τ, Z at t after the low-order source, v at t and the low-order solution. The last log lines count, for every limiter, the edge-steps with f ≠ 0, α < 1 and α = 0, and the share of Σ\|f\| held back |
| `fct_limiter_passes` | 1 | with `fct_limiter` = 1: up to this many calls per step, each on what the earlier ones left (its `apply_fluxes`), until its `check()` finds no flux moved |

Summary (details in `../README.md`, "Flux-corrected transport"):
* **The limiter works as designed:** `fct_check` finds no bound violation in 10 000 steps for four
  variants, while with `fct_alpha` = 1 it reports violations within 500 steps.
* **On the verification lattice** (δr = 0.02), on the M2 hybrid it sharpens the shock from 5.6 to
  4.2 cells and restores the shell's peak velocity. But from t ≈ 8 on the hybrid becomes a strong
  deflagration: no rarefaction behind the wall (v < 0 there). The interior noise rises 70-fold, and
  no limited variant moves ξ_w towards the reference (0.6334; low order 0.6247, limited variants
  0.6226–0.6244).
* **Antidiffusion on compressive edges only** keeps the rarefaction and the sharper shock, but leaves
  the peak at the low-order value.
* **At δr/2 and δr/4** standard FCT keeps the rarefaction: ξ_w = 0.6326 and 0.6341 for 10 < t < 20,
  against 0.6296, 0.6321 and 0.6334 for the low order at δr/2, δr/4 and δr/8. At δr/2 it stays a
  hybrid to t = 40 (R = 32), with ξ_w within 2·10⁻⁴ of the low order at δr/8 for 30 < t < 40. In
  `run.py` FCT at δr/4 costs 0.31 of the low order at δr/8.
* **But FCT leaves a disturbance at the bubble centre** (largest |v| at r < 0.25 over the run: 0.030,
  0.034 and 0.048 at δr, δr/2 to t = 40 and δr/4, against below 10⁻⁴ for the low order on the finer
  lattices) and oscillations in the shell between wall and shock (3, 5 and 11 local extrema of v,
  up to 0.019 about its running mean). Neither shrinks with refinement nor decays in time; the
  centre dominates the per-cell interior noise (500 times the low order's at δr/2).
* **`run_high_order.py`:** `run.py`'s own high-order step is first order in time (mixed time levels)
  and unstable on finer lattices. With consistent fluxes it is the `fct_alpha` = 1 scheme: it rings
  in the shell, and from δr/2 on it overshoots ξ_w (0.6389, 0.6414).
* **The redesigned step** (`run_fct2.py`, `fct_acoustic` = 1, `fct_exp_pre` = 0.02) adds acoustic
  (Rusanov) dissipation to the low-order step, given back with the antidiffusive flux, and caps the
  advective correction on edges where v rises steeply. On the M2 hybrid it keeps the rarefaction on
  the verification lattice to t = 40 and reduces FCT's artefacts by one to two orders of magnitude:
  the centre has single pulses of at most 1.1·10⁻³ (3–11 times the low order's), and the shell has
  no local extremum on δr, δr/2 or δr/4 but is terraced (deviation up to 1.5·10⁻³, against FCT's
  0.019 and the low order's 3·10⁻⁴). It keeps 40 % (δr/2) and 60 % (δr/4) of FCT's gain in ξ_w,
  with v̄₋ within 0.003 of the reference. At δr it is as accurate as the
  low order; per step it costs the same as FCT.
* **On the conformal benchmark** (`fct_port/`, GPU; results in `fct_results/benchmark_g04_nZp80/`):
  every scheme keeps the hybrids from 4δr on, where the wall is 30 or more cells wide; FCT loses the
  rarefaction on 8δr (19-cell wall), as on M2 at δr. FCT overshoots behind the shock and oscillates
  in the rarefaction and the shell, and it stopped on a non-finite value in the η = 0 hybrid. The
  redesign has none of these, but its cap leaves only 25–87% of FCT's gain in ξ_w; without the cap
  (`fct_acoustic` = 1 alone) it keeps all of it from 4δr on, still without overshoot or local extrema
  but with about 4 times the low order's noise in the rarefaction. Every corrected step leaves
  a disturbance at the bubble centre (largest |v| 0.02–0.07 at η = 2000 GeV, where refinement does
  not reduce it).
  Details: docs/code_summary.pdf, Sec. "The redesign on the conformal benchmark".
* **Without the acoustic dissipation** (`fct_acoustic/`, 16 Dec 2026: the default step of
  `human_redable` with `fct_acoustic=0`, on the GPU): ξ_w on the conformal benchmark is the same
  (within 4·10⁻⁵), but v overshoots behind the shock by 0.027–0.039, as with plain FCT; the shell
  and the centre are worse in some cases and better in others. On the g_BL = 0.3 point (consistent
  EoS) all six runs at η ≈ 10⁴ and 3·10⁴ GeV stop, at t ≈ 0.011 and 0.016, where the default step
  runs all six to t = 0.1.
  Details: docs/code_summary.pdf, Sec. "Without the acoustic dissipation (16 December 2026)".
* **The limiter of 16 Dec 2026** (`fct_acoustic/limiter_1216/`, in place of Zalesak's, one call per
  step after fix B: on the GPU in today's default step, in Python in the redesign of 11 Dec; called
  once it is the limiter of 27 Nov): on the M2 hybrid it holds back 99.8 % of the antidiffusive flux, and the run is
  the one without antidiffusion (ξ_w 0.6538 on δr). On the conformal benchmark its factors are 0
  or 1 and the runs oscillate in the shell, the rarefaction and the centre, on the coarse lattice
  more than with no limiter at all. At g_BL = 0.3 it is nearly closed and all seven runs reach
  t = 0.1. Its ratio carries a factor of about 1/r² (δr where Zalesak's has the cell volume), and
  it reads memory it never wrote at nodes 0, 1 and N − 1.
  Details: docs/code_summary.pdf, Sec. "The limiter of 16 December 2026".

`run.py` keeps its low-order step.
