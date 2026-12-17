# What drives the remaining stops with `implicit_source` (13–14 Dec 2026)

The default fluid step (the FCT redesign with the admissibility limiter) with `implicit_source=1` as
installed on 13 Dec 2026 still stops in 5 of 9 runs at η = 1.5·10⁴, 2·10⁴ and 5·10⁴ GeV on the
g_BL = 0.3, n_Z' = 57 point with `consistent_eos=1` (`../implicit_source/README.md`, The ensemble). This
folder traces five of them, stage by stage, with an instrumented copy of `field_fluid`, and tests the
suspects by restarting from the same state with one change at a time. Then it runs the fix found there, a
corrected damping rate, in scratch builds of both programs from t = 0 on the GPU (Full runs with the
corrected rate). Since 14 Dec 2026 both programs have it as the key `sigma_vacuum` (Installation). Then
it checks the faster walls the key gave at 10⁵ against runs with dt/2 (The wall speed at 10⁵). After that
check, the same day, the key was made to follow `implicit_source`: `implicit_source=1` now brings
`sigma_vacuum=1` (The default). Later that day `implicit_source` itself became the default with the
flux-corrected transport (`../implicit_source/README.md`, The default). In this folder "the default
step" and "the default scheme" are the flux-corrected transport with the admissibility limiter, and
its runs without `implicit_source` are those of the explicit source step: with the programs since
then, `implicit_source=0`.

## Result

- **14 985, 15 015 and 19 980 GeV (the spike stops).** The step that ends each run is the low-order
  step (3.), at a node of a one-node velocity spike behind the wall's midpoint. It takes the node's Z
  from 0.94 (τ + P) through zero to −0.08 … −0.18, and the largest part of that is its damping term,
  the stage-3 term of `implicit_source`: −0.63 … −0.72 (τ + P). Fix B, the centred fluxes and FCT read
  that state; the step leaves the node or a neighbour without a plasma state, and non-finite values
  follow 1–2 steps later.
  - **The damping's rate σ_lo leaves out the field's move.** As the field moves, the vacuum energy
    V₀(φ) in τ changes by most of the pressure gradient's part of the rate, with the opposite sign.
    σ_lo has the pressure gradient but not V₀'s change, so at the spike node it is +0.86 … +1.40
    (as a Z increment along b, over τ + P) instead of −0.56 … +0.10.
  - **The test:** with V₀'s change added to σ_lo (`FF_SIGMA_FIELD=1`), the three restarts ran their
    300 steps, where the unchanged runs and 12 controls stop after 50–53. The damping at the spike node
    is then at most 0.10 (τ + P), not 0.60–0.67, and the low-order step never turns a node's velocity.
    Continued on the CPU, all three reached t = 0.1, with ξ_w = 0.90075, 0.90070 and 0.89373 against
    0.90074 (1.5·10⁴) and 0.89368 (2·10⁴) for runs that reached it without the switch.
  - **Spikes remain, but their runaway goes with the rate:** over the same 49 steps in which the
    followed spike's height A(v) rises by +0.097, +0.094 and +0.088 unchanged (+0.102, +0.078, +0.086
    in the last 10), it changes by −0.006, −0.019 and −0.027 with the corrected rate (last 10: +0.010,
    −0.024, −0.021). Spikes of A(v) ≈ 0.1 appear in every variant tried; the restarts start with
    A(v) = 0.02–0.04.
  - **The FCT stage takes part:** without it (`fct=0`, centred fluxes), with the unchanged rate, the
    three restarts ran too, the low-order v staying ≥ 0.46 in the direction of the flow.
- **49 950 and 50 000 GeV (the cold-node stops).** The first state to leave the plasma states is the
  predictor's half state (1.), at the coldest node of the wall. There z_pred = λdt/2 hovers at −8 … −10
  and falls to −12 … −16 in the last 10 steps.
  - With the third version's predictor (`../implicit_source/predictor.diff`) the restarts ran their 300
    steps.
  - The restarts without the FCT stage's acoustic dissipation (`fct_acoustic=0`, or `fct=0`) ran too.
    There z_pred relaxes from −9 to −5 … −6 within 50 steps; why the dissipation keeps the node stiff
    was not traced.
  - **In restarts from the second version's states, the corrected rate alone makes these stops come
    sooner:** after 13 and 16 steps, against 47–56 for the unchanged runs and their controls. With the
    third version's predictor as well, all five restarts ran.
  - **In full runs with the corrected rate, from t = 0, the three runs at 5·10⁴ reached t = 0.1.** They
    leave the second version's trajectory at step 14 000. At step 20 000, 300 steps before the
    restarts' starting points, they differ from it by 0.1–0.2 in v, T and Z (relative). Restarted from
    their own states at step 20 000, every stage kept a plasma state across the wall for 600 steps,
    with z_pred ≥ −4.5 and T ≥ 0.39 Tn.
- **The corrected rate, tested in full runs, installed, and on by default with `implicit_source=1`:**
  with it (key `sigma_vacuum`, here in scratch builds of both programs), 20 of 20 GPU runs reached t = 0.1, against
  15 of 20 for the second version at the same η. That includes 9 of 9 at 1.5·10⁴, 2·10⁴ and 5·10⁴,
  against 4 of 9.
  - **Wall speeds:** ξ_w agrees to 10⁻⁵ up to 3·10⁴, and to 6·10⁻⁵ at 50 050, the one η of 5·10⁴ where
    both versions reached the end. At 7·10⁴ it is within ±3·10⁻⁴, and the means of three runs differ
    by 4·10⁻⁵.
  - **At 10⁵ the walls are faster, and closer to runs with dt/2** (The wall speed at 10⁵). In the 8
    runs per version added for the check, ξ_w is higher with the key by 0.0017 in the mean and 0.0011
    in the median (exact rank test p = 0.02). With dt/2 the two versions agree, to 2·10⁻⁴. With dt
    the second version lies 0.0029–0.0037 below the dt/2 runs (median to mean), the corrected rate
    0.0018–0.0019. The upwind step, which is not chaotic, keeps its ξ_w with the key, to 3·10⁻⁸ at
    7·10⁴ and 10⁵.
  - **Limits:** each η is a single run of a chaotic scheme, and the programs stop only at non-finite
    values, so plasma states were not monitored in these runs.
  - The rate is closer to the stiff mode's whole rate over the step, which the stage-3 term's design
    assumes (the toy models' EoS has no V₀(φ), so there the two agree).
  - **Installed** on 14 Dec 2026 in both programs as `sigma_vacuum` (default 0, needs
    `implicit_source=1`). With the key off they are bit-identical to the programs before; with it on,
    to the scratch builds of these runs (Installation). After the check at 10⁵ it was made to follow
    `implicit_source`; `sigma_vacuum=0` gives the second version (The default).

## Method

**The debug build** (`stage_debug.diff`, on `human_redable/src` as installed on 13 Dec 2026): built with
`build.ps1` in a scratch folder. Environment variables:
- `FF_RESTART=DIR`, `FF_STEP0=K`: start from a snapshot's arrays (`.npy`, from
  `scripts/restart_npy.py`) taken after step K; messages and snapshots count from K.
- `FF_DBG_FROM=K`, `FF_DBG_J0`, `FF_DBG_J1`, `FF_DBG_FILE`: from step K on, write each stage's
  increments and states at nodes J0–J1 to a CSV, one row per step and node (112 columns: the state at
  t, the predictor, the field step, each part of stages 3–6, the antidiffusive fluxes along their
  limiting, the state after each stage, and the gradients of T and v in τ and Z at two points).
- `FF_PREDICTOR=1`: the third version's predictor term.
- `FF_SIGMA_FIELD=1`: σ_lo minus c_τ (V₀(φ(t + dt)) − V₀(φ(t)))/dt; under `FF_PREDICTOR` also the
  predictor's rate minus c_τ (V₀(φ(t + dt/2)) − V₀(φ(t)))/(dt/2), with the predictor's
  φ(t + dt/2) = φ + φ̇ dt/2. Stage 4 takes back what stage 3 adds with the same σ_lo, so R(z) is unchanged. The
  rest of the field move's effect on the mode, through the force's and the thermal functions' own
  dependence on φ, is left out (the thermal part was zero at the spike nodes: heavy species are
  Boltzmann-suppressed at 0.2 Tₙ).

**Checks** (`scripts/debug_checks.sh`, `logs/debug_checks.txt`): with all switches off, at η = 1.5·10⁴,
2000 steps, the debug build is bit-identical to the installed `field_fluid` at steps 1000 and 2000
with taps off and on, and a restart from the installed program's snapshot 1000 is bit-identical at 2000.

**The restarts reproduce the GPU's stops** (`scripts/restart_runs.sh`, `logs/restart_runs.txt`): from
the first of the last 300 per-step snapshots of the GPU runs (`../implicit_source/scripts/trace_ens.sh`,
`trace_v2.sh`), the CPU stops at the same node ± 2 and step ± 5:

| η | GPU stop | CPU stop |
|---|---|---|
| 14 985 | τ[789] in step 18 387 | τ[788] in 18 387 |
| 15 015 | τ[791] in 18 434 | τ[791] in 18 434 |
| 19 980 | τ[962] in 21 651 | τ[961] in 21 652 |
| 49 950 | τ[388] in 20 348 | τ[386] in 20 353 |
| 50 000 | τ[389] in 20 369 | τ[388] in 20 366 |

**The stage budget** (`scripts/stage_dumps.sh` writes the taps of these restarts at the stop node ± 12;
`scripts/stage_budget.py`; `logs/budget_<η>.txt`):
- Each step's change of τ and Z at a node is split into its parts: per stage 3–6, the fluxes, the
  field's force, the friction, the pressure gradient, the stage-3 damping, the stage-4 correction, the
  centred correction, the acoustic dissipation, and the limited antidiffusive fluxes.
- Inside the wall the force, the pressure gradient and V₀'s change as the field moves are each about
  0.3 (τ + P) per step and cancel. So each part's move of (τ, Z) is turned into a change of v along the
  path from the plasma of t at the new field to the state at t + dt, with the mean of the gradients at
  both ends (trapezoidal).
- A part's anomaly at node j is its change there less the mean at j ± 1; the anomalies sum to the
  change of the spike's height A(v) = v_j − (v_{j−1} + v_{j+1})/2.
- The budget closes to ≤ 8·10⁻⁵ per step against changes of A(v) up to 4·10⁻² (≤ 3·10⁻⁵ for the
  restarts of `logs/budget_matched.txt`).

**One change at a time** (`scripts/variants.sh`, `scripts/controls.sh`, `scripts/variants_summary.py`;
`logs/variants_runs.txt`, `logs/controls_runs.txt`, `logs/variants_summary.txt`):
- Restarts from the GPU snapshot 50 steps before the unchanged CPU restart leaves the plasma states,
  300 steps each (600 at dt/2), taps at the stop node ± 12.
- **Controls:** the unchanged restart and four with η (1 ± 10⁻⁹) and η (1 ± 10⁻¹²).
- **A run counts as "ran"** if it has no non-finite value in its 300 steps and every node of the
  window is a plasma at every step (q = τ − V₀ − |Z| > 0, T > 0, |v| < 1). The programs stop at
  non-finite values only: at 50 000 with dt/2 a node had T < 0 for 164 steps without a stop.

## The spike stops

**The step that ends the run** (`logs/budget_<η>.txt`, the failing step):

| η | step, node | v | z | Z/(τ+P): t → low-order | stage-3 parts of Z/(τ+P): damping, force, friction, pressure |
|---|---|---|---|---|---|
| 14 985 | 18 386, 788 | 0.944 | −2.13 | 0.944 → −0.084 | −0.704, −0.288, −0.327, +0.291 |
| 15 015 | 18 433, 792 | 0.935 | −2.06 | 0.935 → −0.081 | −0.717, −0.311, −0.304, +0.312 |
| 19 980 | 21 651, 962 | 0.944 | −3.15 | 0.944 → −0.178 | −0.632, −0.270, −0.498, +0.272 |

- At 14 985 the low-order v of node 788 is −0.0001. Fix B, which averages the start and the low-order
  state and takes the pressure gradient from it, then gives nodes 787 and 789 q = 11.9 and −36.8
  (τ + P).
- At 15 015 the low-order state is still a plasma (v = −0.91), and the centred fluxes take it out.
- In each of the 23 stops inside the window with the key on, the low-order step turned a node's
  velocity against the flow (min v₃ sgn v ≤ 0). In each run that ran, it stayed ≥ 0.27. (The 23: the
  unchanged runs and their 12 controls, the third version's predictor, `fct=0 centred_fluxes=0` at
  14 985, `fct_acoustic=0` at 14 985 and 15 015, `fct_exp_pre=0` at 15 015 and 19 980.)

**The damping's rate** (`logs/budget_<η>.txt`, the low-order damping): the damping is (P − 1) times
σ_lo along b, P = −1/z. Over the last 16 steps at the spike node, as Z increments along b over τ + P:

| η | σ_lo | its pressure-gradient part | V₀'s change, left out | σ_lo with it |
|---|---|---|---|---|
| 14 985 | +0.99 … +1.37 | +1.25 … +2.05 | −0.99 … −1.73 | −0.40 … +0.10 |
| 15 015 | +1.04 … +1.40 | +1.46 … +2.10 | −1.14 … −1.77 | −0.38 … +0.04 |
| 19 980 | +0.86 … +1.12 | +1.20 … +1.78 | −0.94 … −1.49 | −0.56 … +0.05 |

**The causal tests** (stop: steps after the restart; "out": the first state that is no plasma):

| change | 14 985 | 15 015 | 19 980 |
|---|---|---|---|
| none | 51, low-order | 52, centred | 51, low-order |
| 4 controls, η (1 ± 10⁻⁹), (1 ± 10⁻¹²) | 51–53 | 51–53 | 50 |
| σ_lo with V₀'s change | ran | ran | ran |
| third version's predictor | 51 | 51 | 50 |
| both | ran | ran | ran |
| `implicit_source=0` | 114, fix B | 154, low-order | 11, at node 974, outside |
| `fct=0` (centred fluxes) | ran | ran | ran |
| `fct=0 centred_fluxes=0` | 137, low-order | ran | ran |
| `fct_admissible=0` | 7, outside | 6, outside | 23, outside |
| `fct_exp_pre=0` | ran | 50, low-order | 26, low-order |
| `fct_acoustic=0` | 177, low-order | 127, low-order | ran |
| dt/2 | ran | ran | ran |

- **With the corrected rate** the damping at the spike node is at most 0.080, 0.086 and 0.097 (τ + P),
  against 0.67, 0.64 and 0.60 unchanged. The low-order v of the window stays ≥ 0.66 in the direction
  of the flow.
- **The spike's height** A(v), the largest over the window, is at most 0.047, 0.047, 0.075 in the
  first 50 steps with the corrected rate (unchanged: 0.117, 0.100, 0.097 at the stop), and 0.034,
  0.029, 0.032 without the FCT stage.
- **The fixed window** (the stop node ± 12) is left by the wall within the 300 steps, a node every
  10–20 steps. The largest A(v) over the 300 steps, 0.06–0.19 over the variants, need not be at the
  wall: with the corrected rate it is at nodes 778, 782 and 957, at 14 985 and 15 015 two to three
  nodes from the window's inner edge.
- **Consistent with the first version's test** without the stage-3 term, which ran 1.5·10⁴ and 2·10⁴
  to the end (single runs; `../implicit_source/README.md`, Versions).
- **Not separating:**
  - `fct_admissible=0` stops sooner elsewhere in the wall, as without the limiter
    (`../fct_admissible/README.md`).
  - Without the key the restarts have the explicit source step, whose own limit is λdt = −2.
  - At dt/2 z halves, to about −0.7 at the spike node, where the damping is mostly off (z < −1 in
    22–28 % of the half steps, against 78–100 % of the steps with dt), so dt/2 does not separate the
    damping from dt.
- **The budget** (unchanged runs, last 10 steps before the failing one; anomalies of v summed):
  - The fluxes sum to +0.26, +0.16 and +0.28: the centred correction +0.21, +0.12, +0.20, the limited
    antidiffusive fluxes +0.26, +0.14, +0.22, the low-order fluxes −0.23, −0.11, −0.15.
  - The friction group sums to −0.16, −0.07 and −0.17. It is a small difference of the stage-3 damping
    with stage 4's correction (−1.45, −0.71, −1.70) and the friction of stages 3 and 4 (+1.28, +0.64,
    +1.53), which fix B evaluates at the mid state that the damping moved.
  - Over the same 49 steps with the corrected rate (`logs/budget_matched.txt`; the followed node ends
    at 788, 791 and 959, against 788, 792 and 962) the groups reverse: friction +0.51, +0.32, +0.01,
    fluxes −0.51, −0.34, −0.03. So the unchanged runs' signs are the response to the damping, not an
    attribution of the spike.

## The cold-node stops

From `logs/variants_summary.txt`:
- **49 950:** in the unchanged run and its four controls the predictor's half state is the first
  out, after 46–47 steps. The predictor's v turns against the flow (min v_p sgn v = −0.57 … −1.81),
  and the runs stop after 47–52 steps.
- **50 000:** in all five, a node leaves the plasma states after 50 steps, the predictor's half state
  first. Three of them then stop (after 50, 53 and 56 steps). In the other two it is node 389, with
  T < 0 for one step, and the window is a plasma again from the next step. So the event is
  reproducible; whether the run stops after it is not. The two are not healthy either: their
  predictor's half state goes on leaving the plasma states (q down to −4.65 and −3.31 (τ + P)), with
  A(v) up to 0.46 and 0.51.
- **The coldest node** is at 0.30–0.33 Tₙ in the first 50 steps of every variant but dt/2 (0.26–0.29).
  In the runs that stop, its z_pred hovers at −8 … −10 for 35–45 steps and falls to −12 … −16 within
  the last 10.

| change | 49 950 | 50 000 |
|---|---|---|
| none | 47, predictor | ran on after a node out at 50, predictor |
| 4 controls | 47–52, predictor | 3 stop at 50–56, predictor |
| σ_lo with V₀'s change | 13, predictor | 16, predictor |
| third version's predictor | ran | ran |
| both | ran | ran |
| `implicit_source=0` | 2, fix B | 2, fix B |
| `fct=0` (centred fluxes) | ran | ran |
| `fct=0 centred_fluxes=0` | ran | ran |
| `fct_admissible=0` | 10, predictor | 8, predictor |
| `fct_exp_pre=0` | 215, outside | 217, outside |
| `fct_acoustic=0` | ran | ran |
| dt/2 | 15, predictor | ran on after a node out at 136.5, predictor |

- With the third version's predictor, q of the half state stays ≥ 0.14 (τ + P), with z_pred at −8 …
  −10 for 90 steps.
- Without the acoustic dissipation or the FCT stage, z_pred relaxes from −9 to −5 … −6 within 50
  steps (`logs/variants_summary.txt`, last tables). With the cap off (`fct_exp_pre=0`) it stays at −8 …
  −13 for 160–180 steps, and the runs stop after 215–217 steps just outside the window. Later in the
  300 steps the wall leaves the window and z_pred there rises in every run.
- Without the key the explicit source step fails at once at these z (λdt ≈ −17 … −20).

## Continued runs

The three corrected-rate restarts, continued to t = 0.1 with taps off (`scripts/continue_sigma.sh`,
`logs/continue_sigma.txt`). Each folder gets the GPU run's snapshots up to the restart, so
`../implicit_source/scripts/analyse.py` reads the whole run (`logs/continue_sigma_analysis.txt`):

| η | reaches t = 0.1 | ξ_w | type | v_max | the second version's runs that reached the end |
|---|---|---|---|---|---|
| 14 985 | yes | 0.90075 | hybrid | 0.8854 | 1.5·10⁴: 0.90074 |
| 15 015 | yes | 0.90070 | hybrid | 0.8854 | 1.5·10⁴: 0.90074 |
| 19 980 | yes | 0.89373 | hybrid | 0.8818 | 2·10⁴: 0.89368; 20 020: 0.89366 |

- These runs are the second version's up to 50 steps before each stop, and switch on the corrected
  rate there (on the CPU). They are no full runs with it.
- Between 1.5·10⁴ and 2·10⁴, ξ_w falls by 1.4·10⁻⁶ per GeV. After that slope the three differ from
  the runs without the switch by 1–2·10⁻⁵, the spread of η ± 0.1 % at 2·10⁴–3·10⁴.
- So no other stop followed in these runs: after the corrected rate took them past the step that ends
  the unchanged ones, they ran the remaining 78 000–82 000 steps.
- Their last snapshot is at t = 0.0993–0.0996 (every 1000 steps from the restart), so the window of
  the ξ_w fit ends slightly before the reference runs'. They are three single runs.

## Full runs with the corrected rate

**The port** (`sigma_vacuum.diff`, on `human_redable/src` and `human_redable/cuda` as installed on 13 Dec
2026): the key `sigma_vacuum` (needs `implicit_source=1`; default 0 until The default, below) puts the
debug build's line in stage 3 of both programs: σ_lo minus c_τ (V₀(φ(t + dt)) − V₀(φ(t)))/dt. Stage 4
takes back the same σ_lo. The predictor is the second version's, explicit. Built as scratch programs in
`ff_lstable\vac` for the runs below; installed on 14 Dec 2026 (Installation).

**Checks** (`scripts/vacuum_checks.sh` → `logs/vacuum_checks.txt`):
- Key off, both programs are bit-identical to those installed on 13 Dec 2026 (`validate.py`, the 7
  cases without `cpp/`'s model preset, `implicit_source=1`; the GPU program with `backend=gpu`).
- Key on, upwind step (`fct=0 centred_fluxes=0`) at η = 10⁵ to step 30 000, which is not chaotic:
  - The CPU program is bit-identical to the debug build with `FF_SIGMA_FIELD=1` at all 30 snapshots.
  - Positive control: the key changes the run from step 23 000 on (the first snapshot that differs from
    the second version's run), by 10⁻³ (relative) at step 30 000, alike on the CPU and the GPU. So the
    window from step 23 000 tests the key.
  - The GPU program differs from the CPU program by as much as the second version's two programs did:
    the two differences agree to 0.2 % at every snapshot (in v from 3·10⁻¹¹ at step 1000 to 1.5·10⁻⁵
    at step 30 000). From step 24 000 on, the CPU–GPU difference is at most 3 % of the key's own effect
    (`scripts/vacuum_check_ratio.py` → `logs/vacuum_check_ratio.txt`). At step 23 000, where the key has
    just begun to act, it is 49 %.
- Key on, η = 1000 (the default step, 100 000 steps): the GPU run is bit-identical to the second
  version's at all 100 snapshots. No node reaches z < −1 there, so the key has nothing to change.

**The runs** (`scripts/vacuum_runs.sh` → `logs/vacuum_runs.txt`, `scripts/vacuum_summary.py` →
`logs/vacuum_summary.txt`): the scratch GPU program with `sigma_vacuum=1`, at the η of the second
version's runs (`../implicit_source/scripts/runs_v2.sh`, `ensemble.sh`, `ensemble2.sh`), with their
configuration: the default fluid step, `consistent_eos=1`, `implicit_source=1`, 100 000 steps (t = 0.1).
One run each, one at a time.

| η | second version: end | ξ_w | corrected rate: end | ξ_w | Δξ_w |
|---|---|---|---|---|---|
| 14 985 | stop at step 18 387 | | t = 0.1 | 0.90077 | |
| 15 000 | t = 0.1 | 0.90074 | t = 0.1 | 0.90074 | 0 |
| 15 015 | stop at step 18 434 | | t = 0.1 | 0.90071 | |
| 19 980 | stop at step 21 651 | | t = 0.1 | 0.89371 | |
| 20 000 | t = 0.1 | 0.89368 | t = 0.1 | 0.89369 | +0.00001 |
| 20 020 | t = 0.1 | 0.89366 | t = 0.1 | 0.89366 | 0 |
| 49 950 | stop at step 20 348 | | t = 0.1 | 0.88048 | |
| 50 000 | stop at step 20 369 | | t = 0.1 | 0.88042 | |
| 50 050 | t = 0.1 | 0.88034 | t = 0.1 | 0.88040 | +0.00006 |
| 29 970 | t = 0.1 | 0.88624 | t = 0.1 | 0.88624 | 0 |
| 30 000 | t = 0.1 | 0.88623 | t = 0.1 | 0.88623 | −0.00001 |
| 30 030 | t = 0.1 | 0.88622 | t = 0.1 | 0.88622 | 0 |
| 69 930 | t = 0.1 | 0.87811 | t = 0.1 | 0.87826 | +0.00015 |
| 70 000 | t = 0.1 | 0.87858 | t = 0.1 | 0.87826 | −0.00032 |
| 70 070 | t = 0.1 | 0.87814 | t = 0.1 | 0.87843 | +0.00028 |
| 99 900 | t = 0.1 | 0.87412 | t = 0.1 | 0.87631 | +0.00219 |
| 100 000 | t = 0.1 | 0.87503 | t = 0.1 | 0.87579 | +0.00076 |
| 100 100 | t = 0.1 | 0.87538 | t = 0.1 | 0.87644 | +0.00106 |
| 1 000 | t = 0.1 | 0.97834 | t = 0.1 | 0.97834 | 0 (bit-identical) |
| 10 000 | t = 0.1 | 0.91327 | t = 0.1 | 0.91327 | 0 |

- **New trajectories:** each corrected run leaves its second-version twin at the first snapshot where
  the key acts (`scripts/vacuum_vs_v2.sh` → `logs/vacuum_vs_v2.txt`). That is step 9000 at 10⁴ and
  1.5·10⁴, 10 000 at 2·10⁴, 11 000 at 3·10⁴, 14 000 at 5·10⁴, 17 000 at 7·10⁴ and 22 000 at 10⁵. At
  49 950 the two runs differ by 0.1–0.2 in v, T and Z at step 20 000, about 350 steps before the
  second version stops.
- **Where only the corrected run reached the end,** ξ_w fits the η slope:
  - 0.90077 and 0.90071 at 14 985 and 15 015, against 0.90074 at 15 000.
  - 0.89371 at 19 980. The CPU continuations of the restarts (Continued runs) gave 0.90075, 0.90070
    and 0.89373.
  - At 5·10⁴: 0.88040–0.88048. Other runs there: the second version at 50 050, 0.88034; the first
    version at 5·10⁴, 0.88046; the second version with dt/2 (`tot_fct_imp_50000_dt2`), 0.88075.
- **At 10⁵:** 0.87579–0.87644, against 0.87412–0.87538 for the second version; the means differ by
  +0.0013. With no difference between the two, all three corrected runs would lie above all three of
  the second version's 1 time in 20. The first version's single run there gave 0.87740. Checked with
  more runs and with dt/2 in The wall speed at 10⁵.
- **The key's own effect on the wall speed**, measured without the scheme's chaos: the upwind step with
  the key, to t = 0.1 at 7·10⁴ and 10⁵ (`scripts/vacuum_upwind.sh` → `logs/vacuum_upwind.txt`;
  `scripts/vacuum_upwind_analysis.py` → `logs/vacuum_upwind_analysis.txt`).
  - ξ_w changes by −4·10⁻⁹ and −3·10⁻⁸ (0.88976 and 0.88676), although the profiles differ by up to
    6·10⁻⁴ and 10⁻² in v at the end.
  - The upwind runs with dt/2 give 0.88996 and 0.88684.
  - So the key leaves the upwind step's wall speed as it was. For FCT this is indirect evidence only.
- **λdt** (the most negative over the snapshots, every 1000 steps; corrected rate against the second
  version):
  - 1.5·10⁴: −2.6, at step 13 000, against −2.1 … −2.5 at step 12 000.
  - 2·10⁴: −4.3 … −4.4 against −3.2 … −3.3.
  - 3·10⁴: −8.3 … −11.2 against −7.1 … −9.1, both at step 16 000.
  - 5·10⁴: −8.0 … −8.9 at step 19 000, against −14.8 at 50 050 and −16 … −17 in the stopping runs,
    at step 20 000.
  - 7·10⁴: −6.8 … −8.6 against −8.8 … −9.1.
  - 10⁵: −5.7 … −5.8 against −6.1 … −10.5.
  - So the corrected runs are stiffer at 1.5·10⁴–2·10⁴, mixed at 3·10⁴, and less stiff from 5·10⁴ up.
- **The same extremes in both versions** (`logs/vacuum_summary.txt`, second table), in the runs that
  reached t = 0.1 at η ≥ 1.5·10⁴:
  - The largest |v| over the snapshots, 0.98–0.998, is at 0.95–0.99 R_w, just behind the wall.
  - The smallest T, 0.006–0.07 Tn, is at the centre (r ≤ 0.01 R_w).
  - In the last snapshot of the corrected runs at 49 950 and 50 000, |v| = 0.95 near the centre
    (r ≤ 0.1 R_w), as in the second version's run at 70 000.
- **Plasma states are not monitored by the programs**, which stop only at non-finite values. CPU
  restarts (`FF_SIGMA_FIELD=1`) from the three 5·10⁴ runs' snapshots at step 20 000
  (`scripts/vacuum_plasma.sh`, `scripts/vacuum_plasma.py` → `logs/vacuum_plasma.txt`) covered 600 steps
  and nodes 300–400, around the wall at node 357:
  - every stage kept a plasma state at every step and node, with the smallest q 0.019–0.029 (τ + P).
    It is at the fastest nodes (|v| = 0.95–0.96, T ≈ 0.5 Tn); the coldest node had q = 0.14–0.17.
  - T ≥ 0.39 Tn, and the most negative z_pred and z were −4.2 … −4.5 and −8.4 … −9.0. The second
    version's cold node had 0.33 Tn and z_pred −8 … −16.
  - The wall moved from node 357 to 398 in the 600 steps, so the window ran from 0.84 R_w at the start
    (0.75 R_w at the end) to just ahead of the wall. The window's most negative z is as low as these
    runs' stiffest snapshot (λdt −8.0 … −8.9 at step 19 000).
  - A CPU restart follows the GPU run only to rounding, which these steps amplify: this samples the
    scheme's states there, not the GPU run itself.

## Installation

On 14 Dec 2026 `sigma_vacuum.diff` was applied to `human_redable/src` and `human_redable/cuda` (the
sources then equalled the scratch builds'; since The default they differ by one line), and both programs
were built with `build.ps1` and `build_cuda.ps1`, without warnings. The programs before are kept in
`ff_lstable\bin_before_sigma_vacuum`. Checks (`scripts/install_checks.sh` → `logs/install_checks.txt`),
all identical:

- `validate.py` with `fct=0`: `field_fluid` against `cpp/`, and `field_fluid_cuda` against `cuda/` with
  `backend=gpu` and with `backend=cpu` (9 cases each).
- Key off, against the programs before: the default step, and the default step with
  `implicit_source=1`; both programs, the GPU one with `backend=gpu` (the 7 cases without `cpp/`'s
  model preset).
- Key on (`implicit_source=1 sigma_vacuum=1`), against the scratch builds: the same 7 cases, both
  programs.
- Key on where it acts (Checks and New trajectories, above), against the scratch builds' runs, at every
  snapshot: the upwind step at η = 10⁵ to step 30 000 on the CPU and on the GPU (30 snapshots each), and
  the default step at η = 1.5·10⁴ to t = 0.1 on the GPU (100 snapshots).

Also (`scripts/install_extra_checks.sh` → `logs/install_extra_checks.txt`): with `sigma_vacuum=1` but not
`implicit_source=1`, both programs stop with exit code 2 and "sigma_vacuum needs implicit_source = 1".
`stage_debug.diff` and `../implicit_source/predictor.diff` no longer apply to the sources; after
`patch -R -p1 < sigma_vacuum.diff` they do, and `../implicit_source/src.diff` and `cuda.diff` reverse.
Since The default, `sigma_vacuum_default.diff` has to be reversed first, and since `implicit_source`
became the default, `../implicit_source/implicit_source_default.diff` before it
(`../implicit_source/logs/default_checks.txt`).

## The wall speed at 10⁵

**The question** (14 Dec 2026): with the corrected rate, the three runs at 10⁵ had ξ_w 0.0008–0.0022
higher than the second version's three (Full runs, above). Is that the chaotic scheme's scatter or the
key, and which is closer to the speed with a smaller dt?

**The runs** (`scripts/check_1e5_runs.sh` → `logs/check_1e5_runs.txt`, wall metrics in
`logs/check_1e5_analysis.txt`): the installed `field_fluid_cuda`, the default fluid step,
`consistent_eos=1`, `implicit_source=1`, in two arms with the same η: `sigma_vacuum=0` (the second
version) and `sigma_vacuum=1` (the corrected rate). One run at a time.
- dt = 1e-6, 100 000 steps: 8 new η within ±0.25 % of 10⁵ (99 750 … 100 250), next to the three each
  that raised the question.
- dt/2 = 5·10⁻⁷, 200 000 steps: 5 η (99 800 … 100 200), with a snapshot every 2000 steps, so ξ_w is
  fitted over the same times as with dt.
- Between 7·10⁴ and 10⁵ ξ_w falls by 0.7–1.3·10⁻⁷ per GeV (the two versions' means), so ±250 GeV
  moves it by at most 3·10⁻⁵.

**The rule**, fixed in `scripts/check_1e5.py` before the runs and applied to the new runs alone:
- chance: the new runs with dt show no shift (exact two-sided Mann–Whitney test, p ≥ 0.05);
- in favour of the corrected rate: they show it, and the corrected arm's mean lies closer than the
  second version's to both arms' dt/2 means;
- against: they show it, and the second version's mean lies closer to both;
- unresolved: anything else.

**Results** (`scripts/check_1e5.py` → `logs/check_1e5.txt`; ξ_w is the slope of R_w over t ≥ 0.07;
the statistics are over the runs that reached t = 0.1):

| arm | dt | runs (stops) | ξ_w mean | median | sd |
|---|---|---|---|---|---|
| second version | 1e-6, new runs | 8 (0) | 0.87435 | 0.87500 | 0.00215 |
| corrected rate | 1e-6, new runs | 8 (0) | 0.87609 | 0.87610 | 0.00050 |
| second version | 1e-6, all | 11 (0) | 0.87448 | 0.87503 | 0.00183 |
| corrected rate | 1e-6, all | 11 (0) | 0.87611 | 0.87614 | 0.00045 |
| second version | 5e-7 | 5 (1) | 0.87803 | 0.87800 | 0.00038 |
| corrected rate | 5e-7 | 5 (0) | 0.87784 | 0.87792 | 0.00032 |

- **The rule gives "in favour of the corrected rate."** With dt the new runs show the shift:
  +0.0017 ± 0.0008 in the mean, +0.0011 in the median (p = 0.021; all 11 runs each: +0.0016 ± 0.0006,
  p = 0.002). With dt/2 the arms agree: −0.0002 ± 0.0002 (p = 0.73). With dt the second version's
  mean lies 0.0035–0.0037 below the dt/2 means (its median 0.0029–0.0030 below theirs), the corrected
  rate's 0.0018–0.0019 (its median alike). Whether dt/2 is converged was not tested (no runs with
  dt/4).
- **The mean gap rests partly on two runs:** without the second version's two slowest new runs, the
  two arms' ranges overlap (0.8746–0.8766 against 0.8752–0.8768).
- **Scatter:** with dt the second version's ξ_w scatters four times as much (sd 0.0022 against
  0.0005). Its two slowest new runs (0.8725 and 0.8699) had slow walls over the first half of the fit
  window (0.8649 and 0.8631) and were still among its slowest over the second half (0.8763 and
  0.8750).
- **The fit window:** the walls still accelerate at t = 0.1, as all walls of the η scan do
  (`cuda/runs/eta_scan_nZp57/README.md`). With dt the gap between the arms shrinks from +0.0032 over the
  window's first half (t = 0.07–0.085; p = 0.03) to +0.0009 over its second half (p = 0.050) and over
  its last 10 % (p = 0.16); for all 11 runs each, p = 0.002, 0.007 and 0.13. With dt/2 the arms agree
  in each part (|Δ| ≤ 0.00025, p ≥ 0.19). These p-values were added after the results.
- **Stiffness does not predict it:** ξ_w does not follow a run's most negative λdt over its snapshots,
  in either arm (Spearman ρ = +0.19, p = 0.57, second version; ρ = −0.22, p = 0.52, corrected rate; dt,
  11 runs each).
- **One stop with dt/2:** the second version at 100 100 stopped at step 173 578 (t = 0.087), at node
  5225, about 27 nodes behind the wall (its position extrapolated from the last snapshot, t = 0.086).
  Up to then its wall was as fast as the others: 0.8765 over its last 30 %, against 0.8756–0.8769 for
  the nine other dt/2 runs over the same window, so the stop did not take a slow run out of that mean.
  Not traced.
- **Over all runs so far** (Full runs and these), the corrected rate reached t = 0.1 in 33 of 33, the
  second version in 27 of 33.

## The default

On 14 Dec 2026, after the check at 10⁵, the key was made to follow `implicit_source`, as `centred_fluxes`
follows `fct` (`sigma_vacuum_default.diff`): `human_redable/src/run.cpp`, which both programs read, takes
`sigma_vacuum` as 1 with `implicit_source=1` and as 0 without, unless it is given. `sigma_vacuum=0` gives
the second version; `sigma_vacuum=1` without `implicit_source=1` is still refused; `implicit_source`
itself stayed off by default, until later that day (`../implicit_source/README.md`, The default).
`field_fluid`'s usage text now lists the key. Both programs were rebuilt with `build.ps1` and
`build_cuda.ps1`, without warnings; the programs before are kept in
`ff_lstable\bin_before_sigma_vacuum_default`. Both builds are of 14 Dec 2026, so a run's date does not
tell which version it used; its `run_info.json` does (`sigma_vacuum` under `time_loop`).

Checks (`scripts/default_checks.sh` → `logs/default_checks.txt`), all passed:

- `validate.py` with `fct=0`: `field_fluid` against `cpp/`, and `field_fluid_cuda` against `cuda/` with
  `backend=gpu` and with `backend=cpu` (9 cases each).
- The value used, from `run_info.json` and the log's fluid-step line (both programs, 10 steps on the
  production configuration): 0 without keys; 1 with `implicit_source=1`; 0 with
  `implicit_source=1 sigma_vacuum=0`; 0 with `sigma_vacuum=0` alone; with `sigma_vacuum=1` alone exit
  code 2 and "sigma_vacuum needs implicit_source = 1".
- Against the programs before (the 7 cases without `cpp/`'s model preset; both programs, the GPU one
  with `backend=gpu`): without keys against without keys; `implicit_source=1` against
  `implicit_source=1 sigma_vacuum=1`; `implicit_source=1 sigma_vacuum=0` against `implicit_source=1`.
  These short cases need not reach λdt < −1, where the key acts; so also:
- Where the key acts, against runs on disk, at every snapshot: `implicit_source=1` alone against the
  upwind step at η = 10⁵ to step 30 000 with `sigma_vacuum=1`, on the CPU and on the GPU (30 snapshots
  each; Installation), and against `c5_dt1_vac_100050`, the default step to t = 0.1 on the GPU (100
  snapshots; The wall speed at 10⁵); `implicit_source=1 sigma_vacuum=0` against `c5_dt1_v2_100050`.
  Since only the default changed, the corrected rate's runs above (33 of 33 reached t = 0.1) are what
  `implicit_source=1` gives now.
- The patch chain (`scripts/install_extra_checks.sh`, run again): `sigma_vacuum.diff` no longer
  reverses on the sources as they are; after `patch -R -p1 < sigma_vacuum_default.diff` it does, and
  after both, `stage_debug.diff` and `../implicit_source/predictor.diff` apply and
  `../implicit_source/src.diff` and `cuda.diff` reverse.

**The upwind step** under the new default at 3·10⁴ and 5·10⁴ (`scripts/default_upwind.sh` →
`logs/default_upwind.txt`; the key acts there, so this is not an identity check): ξ_w is 0.89885 and
0.89280, −8·10⁻⁹ and −2·10⁻⁸ from the second version's runs, the η scan's entries. With 7·10⁴ and 10⁵
(Full runs), the four upwind entries move by at most 3·10⁻⁸.

**Cost** (`scripts/default_timing.sh` → `logs/default_timing.txt`; the installed programs, η = 1000, the
default step, no snapshots, three runs of each arm, alternating, as
`../implicit_source/scripts/timing.sh`): on the GPU 0.563 ms per step without `implicit_source`, 0.611 ms
with `implicit_source=1 sigma_vacuum=0` (+8.6 %) and 0.619 ms with `implicit_source=1` (+10.0 %), so the
key adds 1.4 % (in the 16 alternating runs of The wall speed at 10⁵, with snapshots: 1.1 %). On the CPU
(8 threads) 3.97, 4.49 (+13 %) and 4.68 ms (+18 %): the key adds about 4 %, from −1 % to +9 % between
pairs of runs. It evaluates V₀ twice more per node and step. Only ratios from the same day compare: on 13
Dec the GPU took 1.245 ms per step without `implicit_source` in the same configuration
(`../implicit_source/logs/timing.txt`).

**Scripts** that ran the installed programs with `implicit_source=1` and no `sigma_vacuum` pass
`sigma_vacuum=0` since, so that they would run the step they ran then:
`../implicit_source/scripts/clip_runs.sh` and `install_checks.sh`, and here `install_checks.sh` and
`debug_checks.sh`. `vacuum_checks.sh` compared the scratch builds with the programs installed on 13 Dec;
its reference now points at `ff_lstable\bin_before_sigma_vacuum`, where those are kept. These scripts
were not run again; that `implicit_source=1 sigma_vacuum=0` gives the step of 13 Dec is the check above.
Since `implicit_source` became the default (`../implicit_source/README.md`, The default), these scripts
here pass `implicit_source=0` where they ran the programs without it: `default_checks.sh` in its table
of values and its two `validate.py` runs without keys, and `install_checks.sh` in its runs with the key
off and without `implicit_source=1`. They were not run again either. `install_extra_checks.sh` now
reverses `../implicit_source/implicit_source_default.diff` before the other diffs, and tries the guard
as `implicit_source=0 sigma_vacuum=1`; it was run again (`../implicit_source/logs/default_checks.txt`).

## Open

- The corrected rate, on by default with `implicit_source = 1` since 14 Dec 2026, was tested on this one
  model point and lattice only.
- Whether ξ_w at 10⁵ is converged in dt at dt/2: runs with dt/4 would tell. With dt = 1e-6 both
  versions lie below the dt/2 runs, the corrected rate by 0.0018–0.0019.
- The second version's stop with dt/2 at η = 100 100 (t = 0.087, behind the wall): not traced.
- Why the second version has slow stretches early in the fit window at 10⁵ (two of its 8 new runs,
  t = 0.07–0.085): not traced.
- The explicit predictor: in restarts from the second version's cold node it still fails first with
  the corrected rate. Such a node was not seen in the full runs, at their snapshots (every 1000 steps)
  and in the three 600-step restarts at step 20 000; nothing in the step prevents it.
- Why the acoustic dissipation keeps the cold node stiff.
- The rate along c would also need the thermal functions' change with φ where heavy species are not
  Boltzmann-suppressed; at these spike nodes it was zero.

## Files

- `stage_debug.diff`: the debug build, against `human_redable/src` of 13 Dec 2026. On the sources since
  14 Dec 2026 it applies after `patch -R -p1 < ../implicit_source/implicit_source_default.diff`,
  `patch -R -p1 < sigma_vacuum_default.diff` and `patch -R -p1 < sigma_vacuum.diff` (The default;
  `../implicit_source/README.md`, The default). On the sources since the code review of 15 Dec 2026,
  `patch -R -p1 < ../code_review/review.diff` comes first, and before it, since findings 3-6 of that
  review, `patch -R -p1 < ../code_review/review_3to6.diff` (`../code_review/logs/install_extra_checks.txt`).
- `scripts/restart_npy.py`: a snapshot's arrays as `.npy` files for `FF_RESTART`.
- `scripts/debug_checks.sh` → `logs/debug_checks.txt`; `scripts/restart_runs.sh` →
  `logs/restart_runs.txt`; `scripts/stage_dumps.sh` → `logs/stage_dumps.txt` (taps of the restarts);
  `scripts/stage_budget.py` → `logs/budget_<η>.txt`, and for the restarts of `variants.sh`
  `logs/budget_matched.txt` (`python stage_budget.py TAPS.csv [window starts] [--to LAST]`).
- `scripts/variants.sh` → `logs/variants_runs.txt`; `scripts/controls.sh` → `logs/controls_runs.txt`;
  `scripts/variants_summary.py` → `logs/variants_summary.txt`.
- `scripts/continue_sigma.sh` → `logs/continue_sigma.txt`; `../implicit_source/scripts/analyse.py` →
  `logs/continue_sigma_analysis.txt`.
- `sigma_vacuum.diff`: the corrected rate as the key `sigma_vacuum`, against `human_redable/src` and
  `human_redable/cuda` of 13 Dec 2026 (applied there on 14 Dec 2026); the scratch builds are in
  `ff_lstable\vac`.
- `scripts/vacuum_checks.sh` → `logs/vacuum_checks.txt`, with `scripts/compare_snapshots.py`
  (`python compare_snapshots.py DIR_A DIR_B`); `scripts/vacuum_check_ratio.py` →
  `logs/vacuum_check_ratio.txt`.
- `scripts/vacuum_runs.sh` → `logs/vacuum_runs.txt`; `scripts/vacuum_summary.py` →
  `logs/vacuum_summary.txt`; `scripts/vacuum_vs_v2.sh` → `logs/vacuum_vs_v2.txt`.
- `scripts/vacuum_upwind.sh` → `logs/vacuum_upwind.txt`; `scripts/vacuum_upwind_analysis.py` →
  `logs/vacuum_upwind_analysis.txt`.
- `scripts/vacuum_plasma.sh` → `logs/vacuum_plasma_runs.txt`; `scripts/vacuum_plasma.py` →
  `logs/vacuum_plasma.txt`.
- `scripts/check_1e5_runs.sh` → `logs/check_1e5_runs.txt`, `logs/check_1e5_analysis.txt`;
  `scripts/check_1e5.py` → `logs/check_1e5.txt`: the wall speed at 10⁵.
- `scripts/install_checks.sh` → `logs/install_checks.txt`: the installed programs;
  `scripts/install_extra_checks.sh` → `logs/install_extra_checks.txt`: the key's guard, and the older
  diffs (run again, with the patch chain since The default, in `logs/default_checks.txt`, and since
  `implicit_source` became the default, in `../implicit_source/logs/default_checks.txt`).
- `sigma_vacuum_default.diff`: `sigma_vacuum` follows `implicit_source` (14 Dec 2026), against
  `human_redable/src` with `sigma_vacuum.diff`.
- `scripts/default_checks.sh` → `logs/default_checks.txt`, `scripts/default_timing.sh` →
  `logs/default_timing.txt`, `scripts/default_upwind.sh` (with `scripts/default_upwind_analysis.py`) →
  `logs/default_upwind.txt`: the default.
- The taps, restart states and runs are in the scratch folder `%LOCALAPPDATA%\Temp\ff_lstable\stages`
  and `ff_lstable\runs`, not kept.
