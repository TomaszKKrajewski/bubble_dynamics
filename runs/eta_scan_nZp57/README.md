# η scan of the conformal B−L point M = 10 TeV, g_BL = 0.3, n_Z′ = 57

Friction scan of the conformal B−L model with `field_fluid_cuda` (GPU), 28 November 2026.

Every result here was made with the upwind step of `run.py`. Since 12 December 2026 the scripts run
the redesigned flux-corrected transport by default, since 15 December 2026 with the L-stable source
step (the explicit source step of `run.py` before), and write into `fct_redesign/` (*Fluid step of
new runs*, below).

* Model: `conformal_BL_nZp57.cfg` — as `cpp/configs/conformal_BL.cfg` (production lattice: R = 0.1 GeV⁻¹,
  dr = 10⁻⁵ GeV⁻¹, dt = 10⁻⁶ GeV⁻¹, N = 10 000, 100 000 steps, t_end = 0.1 GeV⁻¹) with the friction η
  given in GeV. When the scan was run, that config and `parameters.py` used n_Z′ = 3 (in `parameters.py`
  a second assignment overrode `nZp = 57`); both have used 57 since 28 November 2026.
* Nucleation temperature Tₙ = 1140 GeV (`parameters.py`): the critical bubble there has S₃/T = 130.1
  (n_Z′ = 3: 567.1). Broken minimum v_t = 16 666 GeV.
* `consistent/`: with `consistent_eos = 1`, the equation of state consistent with V_T.
  - **Symmetric phase:** c_s² = 1/3 exactly, since every species is massless there.
  - **Broken phase:** c_s² = 0.330 at Tₙ and 0.307 at 2.3 Tₙ (c_s = 0.575 and 0.554), because the
    10 TeV Z′ is not fully Boltzmann-suppressed.
  - α_θ = 4.958; c_J = 0.9830 from the ν model with the broken phase's c_s, 0.9832 from the bag
    formula.
* `asis/`: with the default equation of state of `Cpotential.pyx` (e = 52p in the symmetric phase;
  c_s = 0.139 there and 0.113 in the broken phase), for comparison.
* See `docs/eos_consistency.pdf`; in `run.py` the same switch is `consistent_eos = True` in
  `parameters.py`.
* The sound speeds, α and c_J come from the code's own equation of state (`eos_reference.py`, which
  writes `eos_reference_<eos>.json`). The figures use them: the dashed line is c_s of the broken phase
  at Tₙ.

## Results (consistent EoS)

ξ_w: slope of the wall position R_w(t) (φ = v_t/2) over the last 30% of the run. Type: from the
final fluid profile (shock ahead of the wall / rarefaction behind it); runaway if the wall still
accelerates strongly (or the fit gives ξ_w ≥ 0.999).

| η [GeV] | type | ξ_w | γ_w | max v | T/Tₙ range | note |
|---|---|---|---|---|---|---|
| 0 | runaway | ≈ 1 | — | 0.31 | 0.98 – 1.26 | wall width 5 dr |
| 100 – 700 | detonation | 0.998 – 0.989 | 17 – 6.7 | 0.82 – 0.88 | ≈ 0.8 – 2.1 | wall < 8 dr (lattice-limited) |
| 1000 | detonation | 0.983 (≈ c_J) | 5.5 | 0.89 | 0.80 – 2.18 | |
| 1500 – 3000 | detonation | 0.974 – 0.956 | 4.4 – 3.4 | 0.91 – 0.92 | ≈ 0.8 – 2.3 | ξ_w < c_J, no shock |
| 4000 – 50 000 | hybrid | 0.949 – 0.893 | 3.2 – 2.2 | 0.89 – 0.92 | ≈ 0.5 – 2.2 | thin shock shell, v ≈ 0.7 – 0.88 ahead of the wall |
| 70 000, 100 000 | failed | — | — | — | — | non-finite value at the wall, t ≈ 0.02 |

No deflagrations. All walls still accelerate slightly at t_end (γ_w v_w grows by ~7% per e-fold of
t). In the hybrids the region ξ < c_s carries an inflow (v down to −0.2) left over from a violent
rarefaction at the centre at t ≈ 0.01 – 0.05 GeV⁻¹; it decays and is not part of the self-similar
profile. The two failed runs stop while the bubble has hardly grown (R ≈ 0.001 GeV⁻¹, field inside
still below v_t): just inside the wall the plasma has cooled to ≈ 0.45 Tₙ and flows at |v| ≈ 0.7.
Full table: `consistent/summary.csv`.

All runs used the original fluid step of `run.py` (`centred_fluxes = 0`; the key was added on
29 November 2026). Its sound-wave instability (`cpp/README.md`) barely matters on this lattice: in
`../growth_dense_nZp57` the wall speeds at equal radius change by at most 4·10⁻⁴ with
`centred_fluxes = 1`. But the plasma below Tₙ at the centre of the η = 0 bubble is probably this
artifact: there it disappears with the fix. The two failed runs fail with the fix as well, at the
same place (a non-finite value at the wall of the still small bubble): η = 70 000 in step 20 146
instead of 20 046, η = 100 000 in step 24 495 instead of 24 439 (C++ code, 29 November 2026).

With the default (inconsistent) EoS every run with η ≥ 100 GeV is a detonation (ξ_w from 0.998 to
0.448 at η = 10⁵ GeV), since c_s = 0.14 is below every wall velocity; `asis/summary.csv`.

## Fluid step of new runs (`fct_redesign/`, 12 December 2026)

`field_fluid_cuda` has defaulted to the redesigned flux-corrected transport since 12 December 2026, and
since 14 December 2026 to the redesign with the L-stable source step (`human_redable/README.md`,
section Fluid step). `scan_eta.py` and `plot_scan.py` take `--scheme`. Their default is the program's
default, with the L-stable source step since 15 December 2026 (the explicit source step before):

| `--scheme` | fluid step (keys passed to `field_fluid_cuda`) | results and figures |
|---|---|---|
| `fct_redesign` (default) | redesigned flux-corrected transport with the expansion cap and the admissibility limiter (since 13 Dec 2026), with the L-stable source step (since 15 Dec 2026): `fct=1 centred_fluxes=1 fct_acoustic=1 fct_exp_pre=0.02 fct_admissible=0.5 implicit_source=1 sigma_vacuum=1` | `fct_redesign/<eos>/`, `fct_redesign/eta_scan_<eos>.png/.pdf` |
| `upwind` | upwind step of `run.py` (`fct=0 centred_fluxes=0`), the step of every result above | this folder, as before |

The keys are passed explicitly, so a later change of the program's defaults does not change what a
folder holds. The `result.json` of a new run also records its scheme. Nothing has been rerun with the
redesign yet; `fct_redesign/` appears with the first such run.

`scan_eta.py`'s own run function ran the switched scheme at η = 100 050 and 1.5·10⁴ GeV (consistent
EoS, GPU, 15 Dec 2026), into a scratch folder, not into `fct_redesign/`. Both runs reached t = 0.1 as
hybrids, with ξ_w = 0.87561 and 0.90074. All 100 snapshots of each are bit-identical to those of the
program's test runs of 14 Dec 2026 with the same step at the same η
(`verification/experiments/implicit_source/README.md`, The scan scripts).

**With the redesign and the explicit source step (`--scheme fct_redesign` until 15 Dec 2026), the
consistent-EoS runs stop at every η tried from 1.5·10⁴ GeV up** (test runs of 12–14 Dec 2026, with
the program's default then or `implicit_source=0`; none of them is in `fct_redesign/`). With the
L-stable source step and `sigma_vacuum=1`, the scheme's step since then, every run tried there
reached t = 0.1 (the bullets on `implicit_source=1` and on η = 100 050 below).
- The redesign without the admissibility limiter, the default of 12 Dec 2026, stopped for every η
  tried from 2000 GeV up (2000, 3000, 7000, 10⁴, 3·10⁴). τ became non-finite at t ≈ 0.006–0.011
  GeV⁻¹, where the plasma had cooled to 0.1–0.4 Tₙ; at η = 2000 in the inner foot of the wall
  (r ≈ 1.5·10⁻³ GeV⁻¹). There Zalesak's limiter, which bounds τ (it contains the vacuum energy) and
  Z separately, let the plasma's thermal energy at one cold node drain away.
- The admissibility limiter, in the default since 13 Dec 2026 (`human_redable/README.md`, Fluid
  step), cures that. η = 2000, 3000, 7000 and 10⁴ run to t = 0.1, with ξ_w = 0.9635, 0.9550, 0.9262
  and 0.9133 against 0.9661, 0.9562, 0.9333 and 0.9228 for the upwind step.
- η = 1.5·10⁴, 2·10⁴ and 3·10⁴ still stop, at t ≈ 0.011–0.012 GeV⁻¹, at a cold trough (0.3–0.4 Tₙ)
  inside the wall. The upwind step (`--scheme upwind`) runs them, and stops at η = 7·10⁴ and 10⁵
  (table above).
- Both kinds of stop are the stability limit of the explicit step that adds the field's source to the
  fluid (`verification/experiments/fct_admissible/README.md`, The stop at large η).
  - The friction makes the source stiff, and the step diverges once λdt < −2, for the most negative
    eigenvalue λ of the source's Jacobian.
  - |λ| grows as the plasma inside the wall cools. The redesign's trough is colder there, so it
    reaches the limit at a smaller η.
  - The upwind step at η = 5·10⁴ comes within 1 % of the limit (λdt = −1.98).
- With a smaller dt the upwind step passes it. η = 7·10⁴ and 10⁵ with `dt=5e-7`, and 10⁵ with
  `dt=2.5e-7`, run to t = 0.1 as hybrids.
  - ξ_w = 0.88996 at 7·10⁴ and 0.88684 at 10⁵; at 10⁵ dt/2 and dt/4 agree to 10⁻⁵.
  - At 5·10⁴, dt/2 moves ξ_w from 0.89281 (table) to 0.89318, far more than dt/2 to dt/4 moves it at
    10⁵: the table's 5·10⁴ entry is sensitive to dt at the 4·10⁻⁴ level. That run comes within 1 % of
    the limit, but that is not the cause. With the L-stable source step (below), which damps the stiff
    mode strongly, dt gives 0.89280. So it is the time-step error, which grows towards smaller η.
  - These runs are not in `consistent/`: they are scratch runs of 13 Dec 2026, with their metrics in
    `verification/experiments/fct_admissible/logs/stop_upwind_dt.txt`.
  - A smaller dt does not help the redesign: its trough cools with dt.
- **`implicit_source=1`**, the L-stable source step (in both programs since 13 Dec 2026, their
  default with `fct = 1` since 14 Dec 2026, and passed by `--scheme fct_redesign` since 15 Dec 2026;
  `verification/experiments/implicit_source/README.md`), removes this limit (GPU, dt = 1e-6, t = 0.1):
  - The upwind step runs 7·10⁴ and 10⁵ with dt = 1e-6 (0.88976, 0.88676). At 3·10⁴ and 5·10⁴ it gives
    the table's values (0.89885, 0.89280). With `sigma_vacuum=1`, which `implicit_source=1` brings since
    14 Dec 2026, these four change by at most 3·10⁻⁸
    (`verification/experiments/stop_stages/README.md`, The default).
  - Without the corrected rate below (as on 13 Dec 2026; now `implicit_source=1 sigma_vacuum=0`) the
    redesign runs 3·10⁴, 7·10⁴ and 10⁵ (ξ_w = 0.8862, 0.8786, 0.8750, hybrids), also at
    η ± 0.1 %. At 10⁵ runs with dt/2 give 0.8776–0.8785
    (`verification/experiments/stop_stages/README.md`, The wall speed at 10⁵).
  - At 1.5·10⁴, 2·10⁴ and 5·10⁴ it still stops in 5 of 9 runs (η and η ± 0.1 %), at t ≈ 0.02
    (`verification/experiments/stop_stages/README.md`): the low-order step's damping turns a velocity
    spike behind the wall (1.5·10⁴, 2·10⁴; its rate leaves out the vacuum energy's change as the field
    moves), or the explicit predictor fails at the coldest node of the wall (5·10⁴).
  - With that rate corrected (scratch builds; in both programs since 14 Dec 2026 as the key
    `sigma_vacuum`, on by default with `implicit_source=1`), these 9 runs and the 9 at 3·10⁴–10⁵ all
    reached t = 0.1. ξ_w was the same to 6·10⁻⁵ up to 5·10⁴ and within ±3·10⁻⁴ at 7·10⁴. At 10⁵ it was
    0.0011–0.0017 higher (median and mean of 8 new runs each, p = 0.02; 0.8752–0.8768 in its 11 runs,
    mean 0.8761), and closer to runs with dt/2, where the two agree: with dt = 1e-6 the second version
    lies 0.0029–0.0037 below them, the corrected rate 0.0018–0.0019
    (`verification/experiments/stop_stages/README.md`, Full runs and The wall speed at 10⁵).
  - These are scratch runs, not in the results folders. `--scheme fct_redesign` passes
    `implicit_source=1 sigma_vacuum=1` since 15 Dec 2026.
- With the explicit source step η = 100 050 (14 Dec 2026, `implicit_source=0`) stops later than the
  runs above, at t ≈ 0.022, at the bubble centre (r = 2.4·10⁻⁴ GeV⁻¹), where the plasma cools from 759
  to 315 GeV before the wall moves. With `implicit_source=1` the same run goes on to t = 0.1. Not
  traced (`verification/experiments/implicit_source/README.md`, The default).
- A failed run can take long, because the GPU computes on to the end of the next snapshot segment:
  up to about 2 minutes with the default `--psteps 1000`. The steps before the stop run at the normal
  speed.
- Without the limiter, η = 100–1500 GeV ran to t = 0.015, and η = 1500 also to t = 0.1.
- `--eos asis` was tried only at η = 2000, for 8000 steps, without the limiter, and ran.

## Files

| file | contents |
|---|---|
| `eta_scan_consistent.png/.pdf`, `eta_scan_asis.png/.pdf` | final v(ξ) and T(ξ)/Tₙ of every run, grouped by type, colour = η; ξ_w(η) |
| `<eos>/summary.json`, `summary.csv` | one row per run |
| `<eos>/eta_<η>/final.npz` | final snapshot (keys as `profiles_step_new<k>.npz`) |
| `<eos>/eta_<η>/track.json` | wall position, width and fluid extremes at every 1000th step |
| `<eos>/eta_<η>/result.json`, `run_info.json`, `log.txt` | analysis, run summary, log |
| `scan_eta.py` | runs the scan and the analysis, and holds the fluid steps (`SCHEMES`) and their folders; `plot_scan.py`: the figures |
| `fct_redesign/` | the same files and folders for the redesigned flux-corrected transport (not yet run) |
| `eos_reference.py`, `eos_reference_<eos>.json` | sound speed of each phase against T, α_θ and c_J at Tₙ from the code's equation of state (`field_fluid --dump-functions`) |

Snapshots (every 1000 steps) are written to a scratch folder and deleted after the analysis; only
the final one is kept. One run takes 60 – 75 s (default EoS ~135 s) on the RTX 3080 Ti Laptop GPU;
two runs at once are no faster than one after the other.

The results above (without `--scheme upwind` the same commands run the redesign into `fct_redesign/`):

```powershell
python cuda\runs\eta_scan_nZp57\scan_eta.py --scheme upwind --eos consistent --work C:\scratch\eta_scan --etas 0 100 1000 10000
python cuda\runs\eta_scan_nZp57\scan_eta.py --scheme upwind --eos consistent --analyse-only
python cuda\runs\eta_scan_nZp57\plot_scan.py --scheme upwind
```
