# Early growth of the bubbles: η = 0, 2000, 4000 GeV on denser lattices

Conformal B−L point M = 10 TeV, g_BL = 0.3, n_Z′ = 57, Tₙ = 1140 GeV, run with `field_fluid_cuda` on
29 November 2026. Equation of state consistent with V_T (`consistent_eos = 1`), as in the main part
of the η scan (`../eta_scan_nZp57`).

Every run was done with two fluid steps:

* `centred_fluxes/`: with `centred_fluxes = 1`, which time-centres the low-order fluxes (a Heun
  step). **The figures and tables use these runs, on the x8 lattice unless stated otherwise.**
* `original_scheme/`: with the fluid step of `run.py`. It has a sound-wave instability that spoils
  the plasma ahead of the bubble on x8 and the centre of the η = 0 bubble on every lattice (see
  *Numerical instability of the original fluid step*).

Both are upwind steps (`fct = 0`). Since 12 December 2026 `run_growth.py` runs the redesigned
flux-corrected transport by default, since 15 December 2026 with the L-stable source step: the
default of `field_fluid_cuda` since 14 December 2026 (`human_redable/README.md`, section Fluid step):

* `fct_redesign/`: `--scheme fct_redesign`, the keys `fct=1 centred_fluxes=1 fct_acoustic=1
  fct_exp_pre=0.02 fct_admissible=0.5 implicit_source=1 sigma_vacuum=1` (the admissibility limiter
  since 13 Dec 2026; the L-stable source step since 15 Dec 2026, the explicit source step of `run.py`
  before). Nothing has been run with it yet; the folder appears with the first run.
  `plot_growth.py` (default `--scheme fct_redesign`) writes its figures into `fct_redesign/`.
  `--scheme centred` or `original` gives the runs and figures of this folder, as before.

**Without the admissibility limiter (`fct_admissible=0`), the redesign stops at η = 2000 and 4000
GeV on x1** (test runs of 12 Dec 2026). τ becomes non-finite at t ≈ 0.006 GeV⁻¹, where the plasma
has cooled to 0.1–0.4 Tₙ; at η = 2000 in the inner foot of the wall.
- η = 0 runs to the end.
- On x2, η = 2000 ran here to t = 0.008, the only time tried. With the η-scan configuration (R = 0.1
  GeV⁻¹) it runs on x2 to t = 0.015. x8 was not tried.
- `--scheme centred` runs these cases.
- The cause at η = 2000 and the limiter that cures it, part of the default since 13 Dec 2026:
  `human_redable/README.md`, Fluid step. With it, η = 2000 and 4000 run to the end on x1, the
  limiter cutting 182 and 95 320 of the 3·10⁸ edge-steps (13 Dec 2026, with the explicit source
  step). x2 and x8 have not been run with the limiter. No run of this setup has used the L-stable
  source step, apart from a 10-step check that `run_growth.py` passes its keys
  (`verification/experiments/implicit_source/README.md`, The scan scripts).

## Setup

* **Start:** the critical bubble at rest (C++ bounce: S₃/T = 130.1, φ(0) = 0.504 v_t, radius
  ≈ 10⁻³ GeV⁻¹), with the plasma at rest at Tₙ.

  Nothing pushes the bubble: it starts to grow from the lattice's discretisation error. That seed
  is proportional to dr, so on a denser lattice growth starts later. For η = 2000 GeV, R_w reaches
  10⁻³ GeV⁻¹ at t = 4.5, 5.1 and 6.3 × 10⁻³ GeV⁻¹ on x1, x2 and x8. So compare lattices at equal wall
  radius, not at equal time.
* **Box and run length:** R = 0.06 GeV⁻¹, run to t = 0.05 GeV⁻¹. By then the wall is at
  r ≈ 0.039–0.047 GeV⁻¹, and v_w is within about 1% of its value at t = 0.1 in the η scan.
* **Snapshots:** every 2.5 × 10⁻⁴ GeV⁻¹.
* **Lattices** (dt/dr = 0.1 throughout, as in production):

| name | dr [GeV⁻¹] | N | GPU time per run |
|---|---|---|---|
| x1 (production) | 10⁻⁵ | 6 000 | 25 s |
| x2 | 5 × 10⁻⁶ | 12 000 | 67 s |
| x8 | 1.25 × 10⁻⁶ | 48 000 | 13 min |

The centred fluxes add about 1% to the GPU time per step on x1 and x2. On x8 the runs with the
original step were slower (1.91–2.14 against 1.89–1.91 ms per step), probably because the noisy
plasma makes the T, p, v solver work harder.

## How the bubbles grow (x8, centred fluxes)

| η [GeV] | v_w = 0.5 at t (R_w) | v_w = 0.9 at t (R_w) | v_w at t = 0.05 | γ_w at t = 0.05 | coldest plasma | strongest inflow |
|---|---|---|---|---|---|---|
| 0 | 0.0038 (0.0007) | 0.0056 (0.0020) | 0.9998 | ≈ 47 (runaway) | — (T ≥ Tₙ) | −0.011 at t = 0.006 |
| 2000 | 0.0063 (0.0010) | 0.0124 (0.0058) | 0.959 | 3.55 | 0.033 Tₙ at t = 0.010 | −0.91 at t = 0.010 |
| 4000 | 0.0081 (0.0011) | 0.0190 (0.0100) | 0.942 | 2.97 | 0.015 Tₙ at t = 0.014 | −0.95 at t = 0.016 |

All times and radii are in GeV⁻¹. v_w = dR_w/dt, with R_w the radius where φ = v_t/2.

* **η = 0:** the wall goes from v_w = 0.5 to 0.9 in 0.002 GeV⁻¹, and then runs away.
  - Its Lorentz factor grows in proportion to the radius: γ_w ≈ R_w/R_c, with R_c ≈ 10⁻³ GeV⁻¹ the
    critical radius. γ_w = 7.6, 19, 30, 39 and 47 at R_w = 0.0065, 0.0165, 0.0265, 0.0365 and 0.046.
  - The wall Lorentz-contracts. It falls below 8 lattice spacings at t ≈ 0.014 on x1 and t ≈ 0.047
    on x2, so γ_w at late times needs x8.
  - The plasma hardly reacts: there is a heated shell behind the wall (T ≈ 1.24 Tₙ, v ≤ 0.22), and
    the interior stays at rest at T ≈ 1.06 Tₙ.
  - Without friction the field rings about v_t just behind the wall (the wiggles of φ in
    `growth_early.png`).
* **η = 2000 GeV:** the wall is slower to get going and then creeps towards its final speed: 0.93 at
  t = 0.017, 0.95 at t = 0.029, 0.959 at t = 0.05, still rising.

  While it is slow (t ≈ 0.005–0.009), the plasma inside the bubble is heated and pushed outward at
  up to v ≈ 0.92. The centre empties and cools to 0.03 Tₙ. At t ≈ 0.009–0.010 the plasma falls back
  in (v down to −0.91), and the interior settles at T ≈ 0.84 Tₙ with a slow inflow that dies out
  (v = −0.05 at t = 0.05).

  From t ≈ 0.012 the profile has the detonation shape: no flow ahead of the wall, and a heated shell
  behind it (T up to 2.3 Tₙ at t = 0.05) with a rarefaction behind that.
* **η = 4000 GeV:** the same sequence, slower and stronger. The centre stays cold (down to 0.015 Tₙ)
  until t ≈ 0.016, then collapses with an inflow of v ≈ −0.95. A thin shock runs just ahead of the
  wall, within three wall widths; in the t = 0.1 run of the η scan this point is a hybrid.
* **Approach to the self-similar profile:** in ξ = r/t the profiles still move outward at t = 0.05,
  because the delayed start still matters there. For example, R_w/t = 0.83 for η = 2000 against a
  wall speed of 0.96. They approach the t = 0.1 profile of the η scan (`growth_selfsimilar.png`,
  dashed; that run used the original fluid step, hence the grid-scale noise inside its η = 0 bubble).

## Lattice comparison (centred fluxes)

**Wall speed at equal radius** (from `centred_fluxes/x*/eta_*/track.json`):

| η [GeV] | v_w at R_w = 0.002 (x1 / x2 / x8) | at R_w = 0.01 | at R_w = 0.038 |
|---|---|---|---|
| 0 | 0.9026 / 0.9023 / 0.9019 | 0.9958 / 0.9962 / 0.9963 | — / 0.9997 / 0.9997 |
| 2000 | 0.7492 / 0.7489 / 0.7486 | 0.9332 / 0.9315 / 0.9292 | 0.9620 / 0.9610 / 0.9585 |
| 4000 | 0.7142 / 0.7142 / 0.7136 | 0.9043 / 0.9025 / 0.9001 | 0.9424 / 0.9426 / 0.9413 |

—: the wall is narrower than 8 lattice spacings there.

The wall speed agrees between x1 and x2 to 0.002. On x8 it is lower by up to 0.004 (η = 2000 at
R_w = 0.01–0.04, η = 4000 at R_w = 0.01). This is not caused by the instability, as was suspected
before the fix: the centred fluxes change these speeds by at most 2 × 10⁻⁴. Like the heated shell
(below), the wall speed is not yet converged in dr.

**Fluid extremes:**
- The central cooling converges: the coldest point for η = 2000 is 0.043 / 0.033 / 0.033 Tₙ on
  x1 / x2 / x8.
- The sharpest features still sharpen with resolution: the strongest inflow is −0.80 / −0.85 / −0.91,
  and the peak temperature of the shell at t = 0.05 is 2.14 / 2.21 / 2.30 Tₙ.

## Numerical instability of the original fluid step

With the fluid step of `run.py`, a grid-scale oscillation of the fluid velocity and momentum
(period ≈ 4 cells) grows wherever the plasma stays at rest:

* **Ahead of the bubble on x8**, where the field is in its exponential tail (φ ≈ 10⁻⁶–10⁻³ v_t):
  from t ≈ 0.0022 GeV⁻¹ on, with the same amplitude for all three η, so independently of the
  friction. It saturates at |v| ≈ 0.01–0.03 and ΔT/T ≈ 2%, spreads outward at about c_s and
  persists until the wall overtakes it, at t ≈ 0.031 / 0.039 / 0.046 for η = 0 / 2000 / 4000.
  On the 4× lattice (dr = 2.5 × 10⁻⁶, short test) it reaches 2.4 × 10⁻² by t = 0.009. On x2 there is
  only a weak episode (≤ 2 × 10⁻³ for η = 4000 at t ≈ 0.019–0.026, ten times weaker for η = 2000),
  and on x1 none.
* **At the centre of the η = 0 bubble, on every lattice**, where the plasma stays at rest inside the
  runaway wall: late in the run the centre cools (to 0.96 / 0.985 / 0.62 Tₙ on x1 / x2 / x8 by
  t = 0.05) and flows inward (v down to −0.07 / −0.07 / −0.36).
* **Time step on x8 (short tests):** halving dt (dt/dr = 0.05) delays the instability and doubling it
  (0.2) speeds it up; neither removes it.

### Cause

The fluid solution is the low-order update of the FCT scheme: the anti-diffusive high-order part is
switched off, as in `run.py`. It advances τ and Z with one forward-Euler step:

- the energy flux (τ+P)v goes through the low-order advection matrix, whose upwind diffusion is
  proportional to |v|;
- the pressure gradient ∂_rP enters as a source.

The end-of-step correction ("fix B") replaces the sources, ∂_rP included, with time-centred ones,
but leaves the fluxes alone. For a sound wave in plasma at rest (v ≈ 0, so no diffusion) this pairs
a forward-Euler update of τ with a trapezoidal update of Z. Per step, |λ|² = 1 + (c_s·dt·κ)²/2,
where κ = sin(k·dr)/dr is the eigenvalue of the central difference. The fastest mode is 4 cells long
(κ = 1/dr):

  σ = c_s²·dt/(4·dr²) = c_s²·(dt/dr)/(4·dr)

So at fixed dt/dr the growth rate rises as 1/dr. The growth stops once the upwind diffusion of the
flow it drives catches up, at |v| ~ c_s²·(dt/dr)/4 ≈ 0.01–0.03 on any lattice.

**Test:** plasma at rest at Tₙ (η = 0; symmetric phase, so c_s² = 1/3) with a small smooth field bump (50 GeV, width
2 × 10⁻⁴ GeV⁻¹) and no bubble, CPU. In the clean exponential phase:

| lattice | measured σ | c_s²·dt/(4·dr²) |
|---|---|---|
| x1 | ≈ 825 GeV | 833 GeV |
| x2 | ≈ 1640 GeV | 1667 GeV |
| x4 | ≈ 3000 GeV | 3333 GeV |
| x8 | ≈ 6100 GeV (still emerging at the end of the test) | 6667 GeV |

So the production lattice has the instability as well (the oscillation reaches |v| ≈ 0.04 by
t = 0.024 GeV⁻¹ in this test). Ahead of the wall, bubble runs on it escape because the wall sweeps up
the plasma at rest within ~10⁻³ GeV⁻¹, about one e-folding time there; inside a runaway bubble the
plasma stays at rest long enough. The grid-scale noise inside the bubbles of the verification set
(`verification/`, `docs/code_summary.pdf`) is the same instability. `run.py` uses the same scheme,
so it has the same instability unless `centred_fluxes = True` in `parameters.py` (below).

### Fix: `centred_fluxes = 1`

In `cpp/src`, `cuda/src` and `run.py` (`centred_fluxes = True` in `parameters.py`) since
29 November 2026, off by default (`cpp/README.md`, *Sound-wave instability of the fluid step*). The
end-of-step correction then also replaces the low-order fluxes
with fluxes in which τ + P, Z and the advection matrix are averaged over t and t + dt. This makes the
whole fluid update a Heun step, with remaining growth σ = c_s⁴·dt³/(8·dr⁴): an e-folding time of
0.09 GeV⁻¹ on x8 and 0.7 GeV⁻¹ on x1. With the switch off, the binaries are bit-identical to the
earlier ones.

* **Ahead of the wall on x8:** the grid-scale oscillation peaks at 8 × 10⁻⁷ / 9 × 10⁻⁶ / 2.4 × 10⁻⁵
  for η = 0 / 2000 / 4000 (around t ≈ 0.006–0.011, as on x1 and x2, and then decays) instead of
  1.2–1.3 × 10⁻² from t ≈ 0.0022 (`growth_numerics.png`, left and middle).
* **Centre of the η = 0 bubble:** T stays ≥ Tₙ on every lattice, and the only inflow is a weak one
  (v ≈ −0.01) at t ≈ 0.005 while the bubble forms.
* **Wall and fluid extremes:** at equal radius the wall speed changes by at most 4 × 10⁻⁴ on x1 and
  x2 and 2 × 10⁻⁴ on x8 (it is slightly higher with the fix). The fluid extremes of η = 2000 and 4000
  move by about 1% or less, e.g. the coldest point for η = 2000 from 0.0426 / 0.0330 / 0.0320 to
  0.0431 / 0.0333 / 0.0327 Tₙ and the shell peak from 2.151 / 2.218 / 2.303 to 2.140 / 2.208 / 2.299
  Tₙ (x1 / x2 / x8). The exception is the coldest point for η = 4000 on x1 and x2, 0.0159 / 0.0147 →
  0.0172 / 0.0163 Tₙ.
* **Seeded plasma** (the test above on the GPU, x1 / x2 / x4 / x8): the grid-scale amplitude decays
  16- to 43-fold during the test, instead of growing from 10⁻⁹–10⁻⁸ to 10⁻².
* **Verification set** (`cpp/validation/noise_centred_fluxes.py`): the noise inside the bubble is
  20–700 times lower at t = 20, and ξ_w changes by at most 2 × 10⁻⁴.
* It does not rescue the two runs of the η scan that fail at the wall (η = 70 000 and 100 000;
  `../eta_scan_nZp57/README.md`).

## Figures

| file | contents |
|---|---|
| `growth_spacetime.png/.pdf` | v and T/Tₙ over (r, t) for the first 0.02 GeV⁻¹, wall trajectory and light cone |
| `growth_spacetime_full.png/.pdf` | the same for the whole run |
| `growth_early.png/.pdf` | φ/v_t, v and T/Tₙ against r every 0.002 GeV⁻¹ up to t = 0.02 |
| `growth_selfsimilar.png/.pdf` | v and T/Tₙ against ξ = r/t at t = 0.01–0.05 with the t = 0.1 profile of the η scan |
| `growth_wall.png/.pdf` | R_w(t), v_w(t), γ_w v_w against R_w and the wall width, on x8 / x2 / x1 |
| `growth_eta_comparison.png/.pdf` | as `../eta_scan_nZp57/eta_scan_consistent.png` for these three runs: ξ_w against η (x8; x2 and x1; the η scan at t = 0.1) and the final v and T/Tₙ against ξ at t = 0.05, one column per η |
| `growth_numerics.png/.pdf` | grid-scale oscillation ahead of the wall with the original step and with centred fluxes, and the coldest point, on x8 / x2 / x1 |

All but `growth_numerics` show the runs with centred fluxes, on x8 where one lattice is shown
(`plot_growth.py --scheme centred`). `--main x2` or `--scheme original` makes the same figures for
another lattice or for the original step (with a suffix in the file name). `--scheme fct_redesign`,
the default since 12 December 2026, writes them for the redesigned flux-corrected transport into
`fct_redesign/`; it does not make `growth_numerics`, which compares the two upwind steps.

**Sound speed and c_J in the figures.** The sound speed c_s² = dp/de depends on the model, the phase
and T. It is computed from the code's own equation of state (`../eta_scan_nZp57/eos_reference.py`,
consistent EoS):
- **Symmetric phase:** exactly 1/√3. All species are massless there; the Z′ gets its mass from φ.
- **Broken phase:** 0.577 up to 0.8 Tₙ, 0.575 at Tₙ, and 0.554 at 2.3 Tₙ (the hot shell behind the
  wall), because the 10 TeV Z′ is not fully decoupled.

The dashed lines show the broken phase's c_s at Tₙ, 0.575; the rarefaction behind the wall ends at
this speed. The dotted lines show c_J = 0.9830, from the ν model with that c_s; the bag formula,
which assumes c_s² = 1/3, gives 0.9832.

The η = 4000 GeV run is classified as a hybrid from the flow in the symmetric phase just ahead of the
wall: v up to 0.73 where φ < 0.01 v_t, against 0.01 for η = 2000 GeV. `run_growth.py`'s automatic
type (`result.json`) looks further ahead, misses this thin shock, and says detonation.

## Files

| file | contents |
|---|---|
| `conformal_BL_nZp57_dense.cfg` | model and x2 lattice (`run_growth.py` sets dr, dt and the keys of the fluid step explicitly) |
| `run_growth.py` | runs the GPU code (`--scheme fct_redesign`, the default since 12 Dec 2026, `centred` or `original`) and turns its snapshots into the files below |
| `plot_growth.py` | the figures (`--scheme` as above) |
| `<scheme>/<lattice>/eta_<η>/track.json` | per snapshot: R_w, v_w = −φ̇/∂_rφ at R_w, wall width, φ(0), fluid extremes, grid-scale oscillation |
| `<scheme>/<lattice>/eta_<η>/spacetime.npz` | φ/v_t, v, T/Tₙ on 2000 radial bins at every snapshot (float32) |
| `<scheme>/<lattice>/eta_<η>/profiles.npz` | φ/v_t, v, T/Tₙ at full resolution every 2.5 × 10⁻³ GeV⁻¹ (float32) |
| `<scheme>/<lattice>/eta_<η>/result.json`, `run_info.json`, `log.txt` | summary (as in the η scan), run information, log |
| `last_steps_x8.h5` | full state at the last three time steps of the three x8 runs with centred fluxes (see *Last three time steps* below) |
| `export_last_steps.py` | writes it from snapshots of runs with `last_snapshots = 3` |
| `residual_scales.py`, `residuals_wall_scale.png/.pdf`, `residuals_wave_scale.png/.pdf`, `residual_scales.json` | residuals normalised to the wall and wave widths (see *Residuals on the scales of the wall and of the waves*) |

### Last three time steps (`last_steps_x8.h5`)

The full state of the three x8 runs with centred fluxes after steps 399 998, 399 999 and 400 000,
i.e. t = 0.05 − 2dt, 0.05 − dt and 0.05 GeV⁻¹ (dt = 1.25 × 10⁻⁷ GeV⁻¹). It holds 9 tables of
48 001 radial nodes (22 MB, HDF5, gzip).

- **Made by** repeating the runs of `centred_fluxes/x8` with `psteps=400000 last_snapshots=3`
  (30 November 2026). The GPU code is deterministic: the last step equals the earlier run's profile
  in `profiles.npz`.
- **Layout:** one group per run and step, `/eta_00000/step_399998`, …, `/eta_04000/step_400000`.
  Each group is one table: equal-length datasets for the columns, in the order given by its
  attribute `columns`, each dataset with attributes `units` and `description`. Group attributes:
  `step`, `t_per_GeV` (= step·dt), `R_w_per_GeV` (radius where φ = v_t/2) and
  `wall_width_per_GeV` (φ from 3v_t/4 to v_t/4). Root attributes: model, lattice, scheme, units,
  Tₙ, v_t, dr, dt.
- **Columns:**

| column | units | |
|---|---|---|
| r | GeV⁻¹ | node radius, r_j = j·dr |
| phi | GeV | scalar field |
| phidot | GeV² | ∂_tφ at the time of the step |
| psi | GeV² | ∂_rφ (the code's finite-element derivative of φ at t − dt/2) |
| v | 1 | fluid velocity |
| T | GeV | temperature |
| P | GeV⁴ | pressure, p = −V_T(φ, T) |
| tau | GeV⁴ | τ = wγ² − p, evolved |
| Z | GeV⁴ | Z = wγ²v, evolved |
| e | GeV⁴ | energy density in the fluid frame, w − p (derived) |
| w | GeV⁴ | enthalpy density, (τ + p)/γ² (derived) |
| gamma | 1 | Lorentz factor, 1/√(1 − v²) (derived) |

- **Checks:** Z agrees with (τ + p)v to 10⁻¹⁶. At the η = 2000 wall, −φ̇/ψ = 0.959, the wall
  speed. Node N (r = R) is never evolved by the code.

```python
import h5py, numpy as np
with h5py.File("cuda/runs/growth_dense_nZp57/last_steps_x8.h5") as f:
    g = f["eta_02000/step_400000"]
    table = np.column_stack([g[c][:] for c in g.attrs["columns"]])   # 48001 x 12
```
Mathematica: `Import["last_steps_x8.h5", {"Datasets", "/eta_02000/step_400000/T"}]`.

### Residuals on the scales of the wall and of the waves

`residual_scales.py` evaluates the residuals of the field equation (1) and the fluid equations (2) and
(3) at the middle of the three steps in `last_steps_x8.h5`. It uses the definitions of
`residual_check.py`, which made `residuals_eq1-3.png`, in three versions: continuum, minus the
modelled leading error, and discrete (the code's stencils). It reproduces that script's table in the
wall window, using V′ from the code's own `Cpotential`.

Each residual is normalised to a length L as ε = |R|·Lᵏ/Δq:
- Eq. (1): k = 2, Δq = v_t.
- Eqs. (2), (3): k = 1, Δq = change of τ or Z across the structure.

ε is the relative error over a structure of width L; a scheme of order p gives ε ~ (dr/L)ᵖ, drawn as
dashed lines.

| figure | L |
|---|---|
| `residuals_wall_scale.png/.pdf` | wall width L_w |
| `residuals_wave_scale.png/.pdf` | rarefaction wave behind the wall (tail to R_w), and the shock wave ahead of it (R_w to the front); fluid equations only, wall shaded |

Scales at t = 0.05 (`residual_scales.json`):

| η [GeV] | L_w | rarefaction L_rf | velocity front (half of max v, from R_w) | shock wave outside the wall L_sh |
|---|---|---|---|---|
| 0 | 19 dr | 818 L_w = 15 311 dr | 0.57 L_w at φ = 0.26 v_t: no front, v falls off with the wall profile | none |
| 2000 | 115 dr | 96 L_w = 11 095 dr | 1.09 L_w = 126 dr at φ = 0.062 v_t, inside the wall; 90→10 % over 38 dr | none (v ≤ 0.012 where φ < 0.01 v_t) |
| 4000 | 146 dr | 60 L_w = 8 761 dr | 1.76 L_w = 258 dr at φ = 0.008 v_t, at the edge of the wall; 90→10 % over 14 dr | 1.77 L_w = 259 dr; the front proper (in φ < 0.01 v_t) over 5 dr |

η = 2000 and 4000 both have a sharp velocity front ahead of the wall centre, at the residual peaks
of `residuals_wall_scale.png` (x ≈ 1.1 and 1.77). For η = 2000 it lies inside the wall's tail. For
η = 4000 it lies just at the edge of the wall, so almost all of its "shock wave" is in the wall's outer
tail.

**Self-similar reference.** It comes from the collaborator's hybrid (α = 4.99, v_w = 0.97233). The
CSV holds only the rarefaction, from c_s = 0.5748 to the wall; the shock wave is read from the curve
in the PDF, calibrated on the wall jump and γ_ξ = 1. That gives Δξ_sh = 0.00127 (front at
ξ = 0.97360). At the bubble sizes here, Δr = Δξ R_w/ξ_w ≈ 5·10⁻⁵ GeV⁻¹ = 0.3–0.4 L_w ≈ 40–50 dr.
These numbers hold for v_w = 0.972 only. The runs are at 0.959 (η = 2000) and 0.942 (η = 4000) at
t = 0.05, and the width of the shock wave grows quickly as v_w drops below c_J. Self-similar
profiles at those speeds, including the shock part, would be needed for a direct comparison.

**Results** (largest ε):
- **Wall scale, Eq. (1):** ≤ 4·10⁻³ for all three runs. For η = 0, (dr/L_w)² = 2.9·10⁻³, and the
  modelled leading error explains 99 %.
- **Wall scale, Eqs. (2) and (3), η = 2000 and 4000:** largest at the velocity front, 0.10 and
  0.24–0.28, against dr/L_w = 0.009 and 0.007. This is mostly the first-order upwind diffusion:
  without it 0.01–0.05. The discrete level is ≤ 6·10⁻⁴. In the body of the wall it is
  0.004–0.02.
- **Wall scale, η = 0:** Eq. (3) reaches 0.10 in the body of the thin wall, at (r − R_w)/L_w ≈ −2…0
  (dr/L_w = 0.05). The upwind term does not explain it (`residual_check.py` gives a correlation of
  0.24), and its origin is not identified. Its discrete level is 1.6·10⁻³; Eq. (2) is ≤ 1.1·10⁻³.
- **Rarefaction:** in the middle 80 % of the wave, ≤ 3·10⁻⁴ (about 3 dr/L_rf), again mostly upwind
  diffusion. Within a few wall widths of the wall the field terms dominate, and normalising to L_rf
  is meaningless there (shaded).
- **Shock wave (η = 4000):** 1–2 inside the wall; about 6 at the front, that is about 12 % of
  Δq/(front thickness), as expected for a shock captured over 5 cells (1 without the upwind term,
  10⁻² discrete); 2·10⁻⁵ ahead of it.

**What limits the shock wave is the run time, not dr.** At t = 0.05 the velocity fronts lie within
1–2 wall widths of the wall centre. L_w is a physical width (115–146 dr), so the compressed region is
not yet separated from the wall. A self-similar shock wave grows ∝ t while the wall width stays about
constant. For v_w = 0.972 only, this means it exceeds one wall width after t ≈ L_w ξ_w/Δξ ≈ 0.1 GeV⁻¹,
and is well separated after t ~ 1 GeV⁻¹ (then 127 dr on the production lattice). The rows
"ξ_w < c_J, no shock" of the η scan at t = 0.1 are the same effect: there the shock wave of v_w ≈ 0.97 is
about one wall width.

`<scheme>` is `centred_fluxes`, `original_scheme` or, for new runs, `fct_redesign`. `last_steps_x8.h5`,
`export_last_steps.py` and `residual_scales.py` belong to the runs with centred fluxes; the residuals
model the upwind step's leading error and do not apply to the redesign. On the thin, contracting η = 0 wall the
level-set speed −φ̇/∂_rφ overshoots 1 by up to 0.2%; the figures therefore use dR_w/dt. For η = 2000
and 4000 the two agree to 10⁻⁵.

The snapshots went to a scratch folder and are deleted. The data here take about 100 MB, half of it
x8.

The runs and figures here (without `--scheme` the same commands run the redesign into `fct_redesign/`):

```powershell
python cuda\runs\growth_dense_nZp57\run_growth.py --scheme centred --lattice x1 x2 x8 --etas 0 2000 4000 --work C:\scratch\growth
python cuda\runs\growth_dense_nZp57\run_growth.py --scheme original --lattice x1 x2 x8 --work C:\scratch\growth
python cuda\runs\growth_dense_nZp57\plot_growth.py --scheme centred
```
