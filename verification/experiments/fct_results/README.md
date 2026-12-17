# Flux-corrected transport and high-order-only tests, 11 Dec 2026: results

Summary of the runs behind `../../README.md` ("Flux-corrected transport") and
docs/code_summary.pdf (Secs. "Flux-corrected transport" and "A redesigned FCT step"), including the
comparison with the high-order scheme alone, FCT on finer lattices and to t = 40, and the redesigned
FCT step (`../run_fct2.py`) with the variants screened for it. The run folders themselves (about
2 GB with the fine references) were not kept.

| file | content |
|---|---|
| `summary.csv` | one row per configuration and case: ξ_w (also on fixed windows), v_max, T_max/T_c, interior noise, sawtooth, front width, lattice-independent maxima, flow speed behind the wall and the rarefaction indicator (M2 hybrid), interior rms of v, the largest \|v\| at the bubble centre over the run, oscillation of v in the shell, L1 distances, cost, description and the case keys that reproduce the run |
| `final_profiles.npz` | final profiles (t = 20; t = 40 for the `_t40` runs): `<config>__<case>__r`, `__v`, `__T` (cell centres, cells 0..N−1), `__R_w`, `__t` |
| `vbar_history.csv` | M2 hybrid, every time unit (rows with fewer than three snapshots in t ± 1.1 left out): wall position and speed (linear fit of R_w(t) over t ± 1.1), v and T at the back of the wall (φ = 0.99 φ_b), the flow speed there in the wall frame v̄ = (ξ − v)/(1 − ξ v), the broken-phase sound speed, `v_min_fan`, and the interior measures `v_rms_interior`, `noise_rms` (as in `summary.csv`), `v_absmax_centre` (largest \|v\| at r < 0.25) and `v_rms_bulk` (rms of v at 1 < r < R_w/2); for `ref8`, `ref4`, `ref2`, `lo_c`, `comp`, `fct_c`, `alpha1`, `ho_mid`, the δr/2 and δr/4 runs, the `_t40` runs (`lo_c_t40` included), and `fct2`, `fct2_cap04`, `fct2_nocap`, `cap02` with their finer and longer runs. It shows the δr = 0.02 runs without upwind diffusion behind the wall jumping from v̄ ≈ 0.60 to 0.63 between t = 7 and 8, FCT at δr/2 staying on the hybrid branch to t = 40, and FCT's disturbance at the bubble centre |

Lattice of the verification set (δr = 0.02, δt = 0.002, R = 23, t = 20, 10 000 steps) unless the
row says otherwise. Configurations:

| config | what ran |
|---|---|
| `ref8`, `ref4`, `ref2` | fine references: C++ code with `centred_fluxes = 1`, δr and δt divided by 8 (M2 deflagration and hybrid), 4 (all cases) or 2 (M2 hybrid) |
| `lo`, `lo_c` | `run.py` without / with `centred_fluxes` (`../../runs/verify`, `../../runs/verify_centred_fluxes`) |
| `as_written` | `../run_fct_as_written.py`: `run.py`'s own limiter loop switched on (one pass), M2 deflagration |
| `fct_lo`, `fct_c` | `../run_fct.py` (Zalesak's limiter) on the default / centred low-order step |
| `sync`, `lightcone`, `skip10`, `predictor`, `noprelim`, `alpha1` | variants of `fct_c` (M2 hybrid; `alpha1` also M2 deflagration): one α for τ and Z; bounds scaled by δt/δr; no correction on the first 10 edges; high-order fluxes of the predictor state; no prelimiting; α = 1 (central fluxes, no limiter) |
| `alpha1_predictor` | α = 1 with the predictor-state fluxes (M2 deflagration) |
| `comp`, `comp_lc`, `comp_sync`, `comp_sync_lc` | `fct_c` with antidiffusion only on compressive edges (v falls outward), alone or with δt/δr bounds and/or one α |
| `ho`, `ho_mid` | `../run_high_order.py`: the fluid advanced by `run.py`'s high-order step alone (explicit midpoint rule, central fluxes, no low-order step or limiter); `ho` with `run.py`'s fluxes (τⁿ, Zⁿ with the half-step p, v), `ho_mid` with the fluxes of the half-step state (`ho_flux = "midpoint"`) |
| `ho_dt2`, `ho_dt4`, `ho_dr2`, `ho_dr4`, `ho_mid_dt2`, … | M2 hybrid only: `ho` and `ho_mid` with δt / 2 or δt / 4 on the same lattice, or with δr and δt / 2 or / 4 (the case keys give `dr`, `dt`). `ho_dr2` is marked unstable (its oscillations grow all run); `ho_dr4` went NaN at t = 13 and was stopped, so its row has the status only and it has no profile |
| `fct_c_dr2`, `comp_dr2` | M2 hybrid only: `fct_c` and `comp` with δr and δt / 2 |
| `fct_c_dr4` | M2 hybrid only: `fct_c` with δr and δt / 4 |
| `ref2_t40`, `ref4_t40`, `ref8_t40`, `fct_c_dr2_t40` | M2 hybrid only, R = 32 and t = 40 (the shock is at r ≈ 26 by then): the fine references and `fct_c_dr2`. Up to t = 20 they reproduce the R = 23 runs to 2·10⁻¹² |
| `fct2` | `../run_fct2.py`, the redesigned step (`fct_acoustic = 1`, `fct_exp_pre = 0.02`) on the centred low-order step, all five cases |
| `fct2_dr2`, `fct2_dr4`, `fct2_t40`, `fct2_dr2_t40` | M2 hybrid only: `fct2` with δr and δt / 2 or / 4, or with R = 32 to t = 40 (δr and δr/2) |
| `lo_c_t40` | M2 hybrid only: `lo_c` with R = 32 to t = 40 |
| `fct2_cap04`, `fct2_cap08` (and `_dr2`, `_dr4`, `_t40`, `_dr2_t40` of `fct2_cap04`) | `fct2` with the expansion cap at 0.04 or 0.08 |
| `fct2_c06`, `fct2_c06_dr2` | `fct2` with c = 0.6 in the acoustic dissipation |
| `fct2_nocap`, `fct2_relax`, `fct2_capall`, `fct2_c06_capall` | acoustic dissipation without the cap; `fct2` with bounds widened at smooth extrema; acoustic dissipation with the cap 0.02 applied to α after the limiter (whole correction), c = 1 or 0.6 |
| `cap005`, `cap01`, `cap02`, `cap04`, `cap08`, `cap02_sync`, `cap02_relax`, `cap02_dr2`, `cap04_dr2` | `fct_c` with the expansion cap at 0.005–0.08 (no acoustic dissipation), with one α, with widened bounds, or with δr and δt / 2 |
| `wallcomp`, `wallcomp_dr2` | `fct_c` without correction on expanding edges inside the wall (0.01 < φ/φ_b < 0.99) |
| `reg_sym`, `reg_broken`, `reg_wall`, `reg_sym_broken`, `reg_sym_wall`, `reg_wall_broken`, `reg_sym_broken_dr2` | `fct_c` with the correction only on edges in the listed parts of the bubble: symmetric phase (φ < 0.01 φ_b on both cells), broken phase (φ > 0.99 φ_b on both), wall (the rest) |
| `fs_v`, `fs_T`, `fs_vT`, `fs_vT_sync`, `fs_v_half` | `fct_c` with failsafe limiting (Kuzmin, Möller, Shadid, Shashkov, J. Comput. Phys. 229 (2010) 8766) of v, T or both (`_sync`: one α; `_half`: edge factor 0.5 for three passes before 0) |

Definitions (`../../analyze.py`, values of the final profile):
* ξ_w: slope of the wall position fitted on [t_max/2, t_max] (on [20, 40] for the `_t40` runs);
  `xi_w_10_20`, `xi_w_20_30`, `xi_w_30_40`: the same on fixed windows, blank where the run is
  shorter; compare runs on the same window only. v_max: maximum of the 6-cell running
  mean of v outside r < R_w/2; noise: rms of v minus that running mean in r < R_w/2; sawtooth:
  grid-scale amplitude in cells 1..19.
* front width: v just behind the outermost front ahead of the wall divided by the steepest descent
  of v there, in cells of the run's lattice (not defined for detonations).
* `v_max_w012`, `T_max_w012_over_Tc`: maxima, outside r < R_w/2, of the running means of v and T over a
  fixed width of 0.12 GeV⁻¹ (6 cells at δr = 0.02), so that runs on different lattices compare like
  for like; `v_max_raw`, `T_max_raw_over_Tc`: the raw maxima there.
* `vbar_back_095`, `vbar_back_099` (M2 hybrid): flow speed in the wall frame, (ξ_w − v)/(1 − ξ_w v),
  at the points behind the wall where φ is 0.95 and 0.99 of its broken-phase value;
  `cs_broken_back`: the broken-phase sound speed of M2 at the T of the second point, c_s² =
  (dp/dT)/(de/dT) along the minimum of the potential of `../../models.py` (0.575–0.578 in these runs;
  1/√3 = 0.5774). A hybrid's flow leaves the wall at c_s (Jouguet condition), so v̄ crosses c_s
  across the back of the wall; v̄ above c_s at both points means a strong deflagration.
* `v_min_fan` (M2 hybrid): smallest v at 0.1 < R_w − r < 0.5, positive with a rarefaction behind the
  wall and negative on the strong-deflagration branch.
* `v_rms_interior`: rms of v in r < R_w/2, where the exact solution is at rest (a fixed physical
  window, so comparable across lattices; it includes the residual transient of the nucleation).
* `centre_absmax`, `centre_absmax_median`: largest and median, over every snapshot from t = 5 (every 500
  steps), of the largest |v| at r < 0.25.
* `shell_ring_rms`, `shell_ring_max`, `shell_extrema`: oscillation of v in the shell of the final
  profile, between the front of the wall (first cell outside it with φ < 0.01 φ_b) and 0.03 GeV⁻¹
  before the shock (last cell with v above half of `v_max_w012`): rms and largest |v − (0.06-wide
  running mean of v)|, cells within the averaging width of either end left out, and the number of
  local extrema of v (blank for detonations and where fewer than nine cells remain).
* L1: Σ|v − v_ref| / Σ|v_ref| over r > R_w/2 at the same t, reference interpolated (ref8 where it
  exists, else ref4; `ref8_t40` for the `_t40` runs). The coarse runs nucleate earlier, so their walls and shocks are ahead of the
  reference at equal t; this offset dominates L1.
* ms per step: wall time of the run's time loop with 5–10 runs in parallel; compare only within a batch.
  Measured one after another instead (M2 hybrid, 2000 steps, two other runs on the machine):
  `run.py` 9.9 ms, with centred fluxes 12.4, FCT on the centred step 15.2, high order alone 1.2.
  Measured alone (M2 hybrid, 2000 steps each): with centred fluxes 12.0, 23.3, 45.5 and 90.5 ms at
  δr, δr/2, δr/4 and δr/8; FCT on the centred step 14.9, 28.9 and 55.6 ms at δr, δr/2 and δr/4. A
  second series (same conditions): centred fluxes 12.1 ms at δr; FCT 15.2, 28.7 and 55.7 ms and the
  redesigned step (`fct2`) 14.8, 28.6 and 55.7 ms at δr, δr/2 and δr/4. The second series'
  snapshots of `fct_c`, `fct2` and their δr/2 runs agree bit for bit with the runs in this summary.

To rerun a configuration, add its case keys to the cases of the verification set, e.g. from
`verification/`:

```
python verify.py --runs-dir runs/fct_comp --set driver=verification/experiments/run_fct.py --set centred_fluxes=true --set fct_comp=true
```

(values are read as JSON where they parse, otherwise as strings). The case keys of the redesign runs
are those of their own `case.json`. The three figures of the report are made by
`docs/make_fct_figure.py` from `final_profiles.npz`, `vbar_history.csv` and `summary.csv`.

## The conformal benchmark (`benchmark_g04_nZp80/`)

Low order, FCT and the redesign on the hybrids of the conformal benchmark
(`cuda/runs/benchmark_g04_nZp80`: M_BL = 10 TeV, g_BL = 0.4, n_Z′ = 80, consistent equation of state,
centred fluxes), run with the experimental GPU build of `../fct_port` (11 Dec 2026). Report:
docs/code_summary.pdf, Sec. "The redesign on the conformal benchmark". The snapshots (about 5.5 GB)
were not kept; `../fct_port/README.md` says how to rerun.

| file | content |
|---|---|
| `summary.csv` | one row per run (case, lattice, scheme): wall speed, rarefaction, shock, shell, bubble centre and cost, as defined in the docstring of `../fct_port/bench_metrics.py` |
| `histories.csv` | every snapshot of every run: t, R_w and v_w (bench.py's track), and the measures of that snapshot (centre, interior rms, rarefaction edge and extrema, shell oscillation and terracing, shock position) |
| `final_profiles.npz` | last snapshot of every run: `<case>__<lattice>__<scheme>__r`, `__v`, `__T` (in Tₙ), `__phi` (in v_t), up to 1.1 times the outermost \|v\| > 10⁻³ (float32), and `__t`, `__R_w` |

Cases (all from the critical bubble):
* `eta2000`: η = 2000 GeV, R = t_end = 0.15 GeV⁻¹ (a hybrid, ξ_w ≈ 0.716);
* `eta7000`: η = 7000 GeV, R = t_end = 0.15 GeV⁻¹ (the slowest hybrid of the scan, ξ_w = 0.585 on its
  lattice);
* `eta1200to0`: η = 1200 GeV, switched to 0 at t = 0.05 (`eta_schedule=0.05:0`), R = t_end = 0.2
  GeV⁻¹: the η = 0 hybrid of the benchmark's hysteresis runs.

Lattices: `xe`, `xq`, `xh`, `x1`, `x2` with dr = 8, 4, 2, 1 and 0.5 ·10⁻⁵ GeV⁻¹ (`x1` is the scan
lattice), dt = dr/10. Schemes: `lo` (low order), `fct` (`fct = 1`), `fct2` (the redesign: `fct = 1`,
`fct_acoustic = 1`, `fct_exp_pre = 0.02`), `fctac` (the redesign without the cap: `fct = 1`,
`fct_acoustic = 1`). A run that stopped on a non-finite value has `type = failed`; its measures are
those of its last snapshot, and ξ_w is fitted over the last 30% of the time it ran. `type =
deflagration` marks a run that lost the rarefaction (bench.py's classification: shock ahead, but
the mean v over 2% of R_w behind the wall is below 0.15 of the largest v inside; in the one such run,
FCT on `xe`, v < 0 there); its rarefaction measures are empty or −1.

In the `eta1200to0` rows the centre, `xi_edge` and rarefaction columns are not meaningful: the switch
to η = 0 sends a compression wave inwards, which focuses at the centre at t ≈ 0.11 (|v| up to 0.4
there, also with the low order).

ms per step: run alone on the GPU (GeForce RTX 3080 Ti Laptop), one run after another; the
`eta1200to0` runs have a larger box (R = 0.2) and are not comparable with the others.
