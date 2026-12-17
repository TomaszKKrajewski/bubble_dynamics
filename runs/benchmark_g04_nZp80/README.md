# Second benchmark: conformal B−L, M = 10 TeV, g_BL = 0.4, n_Z′ = 80

Friction scan with `field_fluid_cuda` (GPU), 5 December 2026. The benchmark was chosen by the
collaborators for its wider shock wave in local thermal equilibrium (LTE). Their values:
Tₙ = 2175.6672211380155 GeV, α_n = 0.446, LTE wall speed v_eq = 0.7408 (a hybrid).

The scan and hysteresis results here were made with the upwind step with centred fluxes. Since
12 December 2026 the scripts run the redesigned flux-corrected transport by default, since 15 December
2026 with the L-stable source step (the explicit source step of `run.py` before), and write into
`fct_redesign/` (*Fluid step of new runs*, below).

The two questions:

* Does the LTE hybrid appear in the simulation without friction (η = 0)?
* Is there a gap in the wall speeds v_w(η)?

Answers:

* **From the critical bubble, no hybrid at η = 0.** The wall accelerates through v_eq before a shock
  wave can form ahead of it and ends as a detonation with γ_w ≈ 11–15, a value set by the lattice.
* **But the hybrid exists at η = 0 and persists.** A hybrid made at η = 1200 GeV and switched to
  η = 0 stays a hybrid to the end of the run. Its v_w is 0.764 at t = 0.2 and still falls slowly;
  extrapolated, v_w ≈ 0.763 (*Hysteresis*, below). This is the LTE wall of this code. It is ≈ 0.022
  faster than the collaborators' v_eq = 0.7408.
  - On finer lattices it is faster still: 0.7677 at t = 0.2 on x2, and v_w ≈ 0.771 in the limit,
    ≈ 0.030 faster than v_eq (*Finer lattices and flux-corrected transport*, below).
* **Yes, a gap.** On the scan lattice (x1) no run from the critical bubble ends with
  0.7386 < v_w < 0.9173. The jump is between η = 1030 GeV (detonation, 0.917) and η = 1040 GeV
  (hybrid, 0.7386), and the gap contains c_J = 0.872–0.887.
* **And hysteresis: the two branches overlap.** With η changed during the run, detonations exist up
  to η ≈ 1225–1250 GeV (v_w down to 0.880) and hybrids down to η = 0 (v_w up to 0.764). Which
  branch a wall is on depends on its history. The scan's jump at η ≈ 1035 GeV marks where the start
  from the critical bubble switches branch, not where a branch ends. The gap in v_w remains, between
  the fastest hybrid (0.764) and the slowest detonation (0.880).
* **It is the only gap for η ≤ 10⁴ GeV (v_w ≥ 0.53).** The detonations (η ≤ 1030) and the hybrids
  that run into deflagrations (η = 1040 … 10⁴) each fall smoothly with η.
* **Above 10⁴ GeV the speeds keep falling:** 0.388 at η = 3·10⁴, and 0.299 at 10⁵ (still rising at
  the end). Nothing there looks like a second jump, but with two points it is not excluded.
* **The finer lattice keeps the picture.** With dr and dt halved, η = 1000 is still a detonation
  (0.9231 against 0.9218 on x1) and η = 1050 still a hybrid (0.7409 against 0.7384). Both edges move
  up by 0.001–0.003. On x2 the jump is bracketed only by η = 1000 and 1050 GeV.
* **Scope.** The scan rows are the end states, at t = 0.15 GeV⁻¹, of runs that start from the
  critical bubble. The runs with η changed during the run are in *Hysteresis*.

![v_w(η)](vw_vs_eta_x1_t015.png)

## Setup

* **`conformal_BL_g04_nZp80.cfg`:**
  - model `conformal_BL`, gBL = 0.4, nZp = 80, MBL = 10⁴ GeV, numBosonDof = 28, numFermionDof = 90;
  - `consistent_eos = 1` (the equation of state consistent with V_T) and `centred_fluxes = 1` (the
    fluid step without the sound-wave instability; `cpp/README.md`).
* **Scan lattice (`x1`):**
  - dr = 10⁻⁵ GeV⁻¹, dt = 10⁻⁶ GeV⁻¹, R = 0.15 GeV⁻¹ (N = 15 000), t_end = 0.15 GeV⁻¹
    (150 000 steps), ≈ 2 min per run;
  - the box holds every front (no run reaches the boundary).
* **Resolution checks (`x2`):** dr = 5·10⁻⁶ GeV⁻¹ and dt = 5·10⁻⁷ GeV⁻¹ (`x2_t015`: R = t_end = 0.15,
  `x2_t010`: R = t_end = 0.1 GeV⁻¹).
* **Critical bubble at Tₙ (this code's bounce):**
  - S₃/T = 129.46; broken minimum v_t = 12 428.37 GeV; φ(0) = 0.93 v_t;
  - R_c ≈ 6.7·10⁻⁴ GeV⁻¹; mass in the symmetric phase m = 4494 GeV (1/m = 22 dr).
* **Equation of state at Tₙ, from the code's own EoS (constants in `bench.py`):**
  - α_θ = 0.4495 (collaborators: 0.446);
  - T_c = 1.4327 Tₙ = 3117 GeV;
  - c_s = 1/√3 in the symmetric phase;
  - c_s along the broken minimum: 0.5586, 0.5497, 0.5440 and 0.5379 at T/Tₙ = 0.8, 1, 1.2 and 1.44
    (0.5506 at Tₙ with φ fixed at v_t);
  - c_J = 0.887 (bag formula) and 0.872 (ν model with the broken-phase c_s).

## The collaborators' LTE profile (`lte_profile/`)

* **`0.74076.csv`, the rarefaction behind the wall:**
  - ξ runs from 0.5808 to ξ_w = 0.74076, and v from 0 to 0.2808 just behind the wall;
  - w is normalised to 1 just behind the wall, T to its value at the centre.
* **`0.74076_bis.csv`, the shock wave:**
  - ξ runs from ξ_w (v = 0.5934, w/wₙ = 4.249) to the shock front ξ_sh = 0.7711 (v = 0.5082,
    w/wₙ = 3.577); the shock wave is Δξ = 0.0303 wide;
  - ahead of the wall T = (w/wₙ)^{1/4} Tₙ = 1.4357 Tₙ, 0.2% above T_c of this code's potential.
* **Consistency checks:**
  - shock front: v₁v₂ = 0.7711 × 0.4323 = 1/3, and the jump in w (3.578) follows from energy and
    momentum conservation;
  - Jouguet condition at the wall: the velocity behind the wall in the wall frame,
    μ(ξ_w, 0.2808) = 0.5808, equals the ξ where the rarefaction starts.
* **The broken-phase sound speed of this profile is c_b = 0.5808, above 1/√3 = 0.5774.** This code's
  broken phase has c_s ≤ 0.559 for every T ≤ 1.44 Tₙ. The LTE calculation must use a different
  equation of state in the broken phase.
* **The simulated hybrids follow this code's c_s,b, not 0.5808:**
  - In the hybrids with η = 1200–3000, the inner edge of the rarefaction (the first point with
    v > 10⁻³) moves at dr/dt = 0.554. This is a fit over t = 0.075–0.15, from `profiles.npz`.
  - The plasma inside is at 0.99–1.00 Tₙ, where this code's c_s,b = 0.550. An edge moving at
    0.5808 is clearly excluded.
  - Near the jump (η = 1040, 1050) leftovers of the overshoot move inside, and the edge cannot be
    traced.
  - The velocity just behind the wall cannot decide this. In the wall frame, μ(ξ_w, v) rises from
    0.54 to 0.59 within 60–150 cells behind R_w, so the result depends on where the wall is taken
    to end.

## Results (`x1_t015`)

How the columns are measured:

* **v_w(end):** dR_w/dt at the end, where R_w is the radius at φ = v_t/2.
* **drift:** change of v_w over the last 20% of the run.
* **T ahead, v ahead:** maxima where φ < 0.01 v_t ahead of the wall.
* **ξ_front:** the outermost point with |v| > 10⁻³, divided by t.
* **width:** distance between φ = 0.75 v_t and φ = 0.25 v_t.

| η [GeV] | type | v_w(end) | drift | T ahead / Tₙ | v ahead | ξ_front | width [dr] |
|---|---|---|---|---|---|---|---|
| 0 | detonation | 0.9959 | +9·10⁻⁵ | 1.000 | 10⁻⁴ | — | 4.3 |
| 10, 30 | detonation | 0.9956, 0.9951 | +7·10⁻⁵ | 1.000 | 10⁻⁴ | — | 4.3 |
| 100, 300 | detonation | 0.9933, 0.9870 | +1·10⁻⁴ | 1.000 | 10⁻⁴ | — | 4.5, 5.4 |
| 500, 700 | detonation | 0.9767, 0.9592 | +3, 4·10⁻⁴ | 1.000 | 2·10⁻⁴ | — | 7.4, 10.3 |
| 1000 | detonation | 0.9218 | +6·10⁻⁴ | 1.000 | 2·10⁻⁴ | — | 14.5 |
| 1010, 1020, 1030 | detonation | 0.9203, 0.9188, 0.9173 | +6·10⁻⁴ | 1.000 | 2·10⁻⁴ | — | 14.6 – 14.9 |
| 1040 | hybrid | 0.7386 | +4·10⁻⁵ | 1.421 | 0.575 | 0.764 | 22.7 |
| 1050 | hybrid | 0.7384 | +1·10⁻⁵ | 1.421 | 0.575 | 0.758 | 22.7 |
| 1100, 1150, 1200 | hybrid | 0.7371, 0.7358, 0.7346 | +3 – 5·10⁻⁵ | 1.419 – 1.416 | 0.573 – 0.571 | 0.755 – 0.752 | 22.7 – 22.8 |
| 1400 – 3000 | hybrid | 0.7293 – 0.6862 | +1 – 6·10⁻⁴ | 1.409 – 1.359 | 0.566 – 0.531 | 0.746 – 0.705 | 23.0 – 24.5 |
| 4000, 5000 | hybrid | 0.6591, 0.6329 | +8·10⁻⁴, +1.0·10⁻³ | 1.330, 1.305 | 0.509, 0.490 | 0.682, 0.662 | 25.5, 26.5 |
| 7000 | hybrid | 0.5858 | +1.3·10⁻³ | 1.264 | 0.456 | 0.627 | 28.2 |
| 8500 | deflagration (marginal) | 0.5556 | +1.5·10⁻³ | 1.240 | 0.436 | 0.606 | 29.3 |
| 10 000 | deflagration | 0.5298 | +1.7·10⁻³ | 1.221 | 0.419 | 0.589 | 30.3 |
| 30 000 | deflagration | 0.3878 | +3.4·10⁻³ | 1.133 | 0.333 | 0.499 | 35.4 |
| 100 000 | deflagration, still accelerating | 0.2991 | +2.0·10⁻² | 1.088 | 0.269 | 0.308 | 35.8 |

Every row is in `x1_t015/summary.json`. The hybrid rows 1400 – 3000 are at η = 1400, 1600, 1800,
2000, 2200, 2500, 2800 and 3000 GeV.

* **η = 3·10⁴ and 10⁵ crashed in the first scan.** They were rerun after the fix of the potential
  (*Crash at tiny φ*, below). The fix does not change the other rows.
* **At η = 10⁵ the wall is far from steady:** v_w = 0.24 at t = 0.10 and 0.30 at 0.15. Its ξ_front
  = r_front/t (0.308) averages over the slow start and lags behind the present front.

### η = 0: no hybrid

* **The wall passes v_eq = 0.7408 at t ≈ 0.003 GeV⁻¹** (v_w = 0.72 at t = 0.0025, 0.83 at 0.005,
  0.98 at 0.01), long before any compression ahead of it can build up.
* **The plasma ahead of the wall hardly moves:**
  - where φ < 0.01 v_t: v ≤ 0.003 and T ≤ 1.002 Tₙ at every time (`early_eta0_x1.npz`, t ≤ 0.02);
  - where φ < 0.1 v_t: v ≤ 0.02 and T ≤ 1.012 Tₙ up to t = 0.005, v ≤ 0.006 from t = 0.01 on;
  - the outflow of up to v ≈ 0.25 sits inside and behind the wall;
  - the LTE hybrid needs v = 0.59 and T = 1.44 Tₙ just ahead of the wall.
* **End state: a detonation with the plasma ahead at rest.**
  - at t = 0.1: v_w = 0.9957 on x1 (γ_w = 10.8, wall 4.3 dr) and 0.9978 on x2 (γ_w = 15.0, wall
    6.1 fine cells = 3.05 dr);
  - x1 at t = 0.15: v_w = 0.9959 (γ_w = 11).
* **The terminal γ_w is set by the lattice.** γ_w grows when the grid is refined and still grows
  slowly at t_end, so without friction the wall is a runaway, or an ultrarelativistic detonation.
  Either way it is not the hybrid.

### The gap

* **Detonations up to η = 1030 GeV:**
  - v_w falls smoothly, from 0.996 (η = 0) through 0.977 (500) and 0.959 (700) to 0.917
    (η = 1030), every value above c_J;
  - near the jump it drops by 1.5·10⁻³ per 10 GeV.
* **Hybrids from η = 1040 to 7000 GeV:**
  - v_w falls from 0.7386 to 0.586;
  - the plasma ahead is heated to 1.42 – 1.26 Tₙ, with a shock front at ξ = 0.764 – 0.627;
  - behind the wall there is a rarefaction whose inner edge moves at the broken-phase sound speed
    (0.554 against c_s,b = 0.550); near the jump (η = 1040, 1050) leftovers of the overshoot still
    move further in.
* **Into the deflagrations, no second jump:**
  - v_w = 0.586 (η = 7000), 0.556 (8500), 0.530 (10⁴), 0.388 (3·10⁴) and 0.299 (10⁵): the curve
    passes both sound speeds smoothly;
  - at η = 8500 v_w is just above c_s,b ≈ 0.545, so a rarefaction could be at most ≈ 0.01 wide in
    ξ. The classifier calls it a deflagration; the label is marginal;
  - the slow walls still accelerate at t_end: drift 1.5·10⁻³ (8500), 1.7·10⁻³ (10⁴) and 3.4·10⁻³
    (3·10⁴);
  - at 10⁵ v_w is still rising fast (0.24 at t = 0.10, 0.30 at 0.15), so its terminal speed is
    higher than 0.299.
* **No x1 run ends with 0.7386 < v_w < 0.9173** (x2: see the resolution check). The interval
  contains c_J (0.872 in the ν model, 0.887 from the bag formula).
* **The hybrids near the jump overshoot first:**
  - η = 1040: the wall reaches 0.831 at t = 0.020, then slows to 0.7386 once the plasma ahead heats
    up (T ahead > 1.05 Tₙ from t = 0.033);
  - η = 1050: 0.806 at t = 0.0125;
  - η = 1100, 1150 and 1200: 0.777, 0.762 and 0.751 at t ≈ 0.01;
  - at η = 1030 v_w grows monotonically to 0.917.
  - Which branch a run ends on is decided in the first ≈ 0.02 GeV⁻¹: whether the wall gets far
    enough above v_eq before the compression ahead of it builds up.
* **The end of the hybrid branch and the LTE point:**
  - from the critical bubble the last hybrid is at η = 1040, with v_w = 0.7386 and T ahead =
    1.421 Tₙ; the LTE hybrid has 0.7408 and 1.436 Tₙ;
  - the hybrids' v_w rises as η falls and as the lattice is refined (x2 at η = 1050: 0.7409). So
    in this code the η → 0 end of the hybrid branch would most likely lie above 0.7408. Together
    with c_b (above), this points to a different broken-phase equation of state in the LTE
    calculation;
  - runs from the critical bubble leave the branch at η ≈ 1035 GeV, so its η → 0 end cannot be
    reached this way. Lowering η during the run reaches it: v_w ≈ 0.763 at η = 0 (0.764 at
    t = 0.2; *Hysteresis*). It lies above 0.7408, as expected above.

### Resolution check (`x2_t015`, `x2_t010`)

dr and dt halved (dt/dr = 0.1 as on x1). The table compares x1 and x2.

| η [GeV] | t | x1 | x2 | wall width x1 → x2 (in x1 cells) |
|---|---|---|---|---|
| 0 | 0.1 | detonation, 0.9957 (γ_w = 10.8) | detonation, 0.9978 (γ_w = 15.0) | 4.3 → 3.05 |
| 1000 | 0.15 | detonation, 0.9218 | detonation, 0.9231 | 14.5 → 14.4 |
| 1050 | 0.15 | hybrid, 0.7384, T ahead 1.421 Tₙ | hybrid, 0.7409, T ahead 1.424 Tₙ | 22.7 → 22.5 |

* **Both edges of the gap keep their type** and move up by 0.0013 (detonation) and 0.0025 (hybrid).
  On x2 the fastest hybrid is at 0.7409 or above and the slowest detonation at 0.9231 or below; the
  jump is bracketed by η = 1000 and 1050 GeV.
* **The detonation and hybrid walls are resolved:** their physical width is the same on both
  lattices.
* **At η = 0 the wall is not resolved:** it gets thinner with the grid and γ_w grows (see above).

### Crash at tiny φ (η = 3·10⁴ and 10⁵ GeV; fixed)

**What happened.** In the first scan both runs stopped with "non-finite value at node 8286", in
steps 139 190 and 139 188 (t = 0.139). Node 8286 is far ahead of the slow walls (R_w ≈ 0.04 and 0.02
GeV⁻¹).

**Cause: NaN in the T-derivatives of V_T at tiny φ > 0.**

* **The φ > 0 branch breaks down.** It multiplies powers of M²_Z′ by the high-temperature expansions
  of J_b2 and J_b3, which diverge as z = M²_Z′/T² → 0. Once M²_Z′ or z underflows, this gives
  0·∞ = NaN. At Tₙ:
  - d³V_T/dT³ is NaN for z ≲ 1.1·10⁻²⁰⁶ (φ ≲ 3·10⁻¹⁰⁰ GeV). It only enters Halley's correction,
    which the solver then skips.
  - d²V_T/dT² and d²V_T/dφdT are NaN once z underflows to 0 (φ ≲ 4.3·10⁻¹⁵⁹ GeV). There the plasma
    solver returns T = NaN as soon as the state leaves equilibrium (C++ test: 10⁻¹³ away).
* **Where it bit.** With strong friction the field ahead of the wall stays the tail of the initial
  bubble (≈ e^{−mr}/r). From node 8287 (r = 0.0829 GeV⁻¹) out to the boundary, φ > 0 but z = 0. The
  plasma there was exactly in equilibrium, so the solver stopped at once and never used the NaN.
* **When.** The front of the sound wave launched by the bubble moves at ≈ c_s.
  - At t = 0.1375 it was at node 8189, 98 nodes short of node 8287. At 0.058 nodes per step it gets
    there at step ≈ 139 200, when both runs stopped.
  - The reported node 8286 is consistent with this: within one step the fluxes carry a NaN T at
    node 8287 into τ at node 8286, and the check reports a non-finite τ before a non-finite T. The
    program does not print which field failed, so this last step is inferred from the kernel order.
* **Why the other runs did not fail.** For η ≤ 10⁴ the field tail spreads outward. The first node
  with z = 0 is then at 11 081 (η = 10⁴), at 11 593 (8500), or beyond the box (η ≤ 3000). The sound
  front never reaches it before t = 0.15.

**Fix (5 December 2026).**

* Where: `cpp/src/potential.cpp`, `cuda/src/device_physics.cuh` and `Cpotential.pyx`, for both
  equations of state.
* The T-derivatives take the φ = 0 expressions for z ≤ 10⁻¹⁰⁰.
* The J_b2 and J_b3 terms this drops are smaller than the result by a factor z^{1/2} or less
  (≤ 10⁻⁵⁰).

**Checks:**

* **The potential:**
  - grid φ = 0 … 10⁵ GeV at 4–5 temperatures, both equations of state, in C++ (this benchmark) and in
    Cython (`parameters.py`: g = 0.3, n_Z′ = 57);
  - every value that was finite before is bit-identical, including 10⁻²⁰⁶ < z ≤ 10⁻¹⁰⁰, where the new
    branch is already taken;
  - only the former NaNs changed, and all of them are finite now.
* **The plasma solver at node 8287's φ (z = 0),** 10⁻¹³ and 10⁻¹⁰ away from equilibrium: T = NaN
  before, finite now.
* **Runs that do not change:**
  - the other stored runs need no rerun. At t_end the outermost node the plasma disturbance has
    reached is still 908 (η = 10⁴) to 4128 nodes short of the range 0 < z < 10⁻²⁰⁶. There the state
    is exactly the initial equilibrium, so the old and the new code do the same;
  - the closest case, η = 10⁴, was rerun on the GPU (150 000 steps): its final state is bit-identical
    to the old run;
  - a short CPU run of the rebuilt C++ program (4000 steps) is bit-identical too. It only checks the
    build: its φ never gets below z = 10⁻⁷⁷.
* **η = 3·10⁴ and 10⁵ now run to t = 0.15** (0.6 ms per step).
* **These two runs differ from the old ones at the rounding level** up to the old crash:
  - once the sound wave enters 0 < z < 10⁻²⁰⁶ (at t = 0.1375 this range starts at node 6293, resp.
    5283), the new code applies Halley's correction, which the old one skipped because of the NaN;
  - in an isolated test this moves the rounded T by one or two ulp in about 11% of solver calls
    (≤ 4·10⁻¹⁶ relative);
  - up to t = 0.1375, the wall radius differs by at most one ulp (1.9·10⁻¹⁶ relative), and T and v
    ahead of the wall by ≤ 2·10⁻¹⁵.

## Hysteresis: η changed during the run (`hysteresis/`)

The scan starts every run from the critical bubble. These runs first make the wall a detonation (or
a hybrid) and then change η. The question: does the jump of the scan at η ≈ 1035 GeV end a branch,
or does it only separate the starts that lead to each branch? (6 December 2026.)

![hysteresis](hysteresis_vw.png)

Top: v_w against η. Middle: v_w(t) and the largest T ahead of the wall after the jumps. Bottom:
v(ξ) at the end, with the collaborators' LTE profile.

### Setup

* **The option.** `eta_schedule = t1:η1, t2:η2, …` changes η at given times, in field_fluid and
  field_fluid_cuda (new, 5 December 2026). Without it the results do not change. Checks:
  `cpp/README.md`, *Friction changed during the run*.
* **Lattice x1:** dr = 10⁻⁵, dt = 10⁻⁶ GeV⁻¹; R = t_max = 0.2 GeV⁻¹ for the jumps and 0.25 for the
  ramps. No front reaches the boundary.
* **Up, from a detonation:** η = 1000 GeV from the critical bubble (a detonation, v_w = 0.916 at
  t = 0.05), then η₁ from t = 0.05 on.
* **Down, from a hybrid:** η = 1200 GeV from the critical bubble (a hybrid, v_w = 0.734 and
  T ahead = 1.40 Tₙ at t = 0.05), then η₁ from t = 0.05 on.
* **Ramps:** η changed in stairs every 10⁻³ GeV⁻¹ from t = 0.05:
  - 1000 → 1500 GeV, 2.5 GeV per stair, until t = 0.25;
  - the same ramp stopped at 1225 GeV (t = 0.14) or at 1250 GeV (t = 0.15), with η then held to
    t = 0.25;
  - 1200 → 0 GeV, 6 GeV per stair, until t = 0.25.
* **Control: 1000 → 1030 GeV,** where both η give detonations from the critical bubble. Within
  0.01 GeV⁻¹ the wall joins the track of the scan's η = 1030 run: v_w = 0.91596 against 0.91594 at
  t = 0.1, and 0.9173 against 0.9173 at t = 0.15.

### Results

Each cell gives v_w at t = 0.15 and at the end (t = 0.2); for hybrids also the largest T ahead of
the wall at the end.

| η₁ [GeV] | start: detonation at η = 1000 | start: hybrid at η = 1200 | from the critical bubble (x1_t015, t = 0.15) |
|---|---|---|---|
| 0 | | hybrid 0.7645, 0.7641; 1.457 Tₙ | detonation 0.9959 |
| 300 | | hybrid 0.7573, 0.7570; 1.447 Tₙ | detonation 0.9870 |
| 700 | | hybrid 0.7474, 0.7472; 1.434 Tₙ | detonation 0.9592 |
| 1000 | (start) | hybrid 0.7397, 0.7397; 1.424 Tₙ | detonation 0.9218 |
| 1030 | detonation 0.9173, 0.9180 | | detonation 0.9173 |
| 1040 | detonation 0.9158, 0.9165 | | hybrid 0.7386 |
| 1100 | detonation 0.9061, 0.9068 | | hybrid 0.7371 |
| 1200 | detonation 0.8868, 0.8877 | (start) | hybrid 0.7346 |
| 1250 | hybrid 0.7311, 0.7323; 1.416 Tₙ | | |
| 1300 | hybrid 0.7306, 0.7314; 1.415 Tₙ | | |
| 1400 | hybrid 0.7282, 0.7289; 1.411 Tₙ | | hybrid 0.7293 |
| 1600 | hybrid 0.7230, 0.7237; 1.405 Tₙ | | hybrid 0.7241 |
| 2000 | hybrid 0.7123, 0.7132; 1.392 Tₙ | | hybrid 0.7134 |

Every run is in `hysteresis/summary.json`. The files of each run are those of the scan; its
track.json also gives η at every snapshot.

### Findings

* **Two branches at the same η.** For 0 ≤ η ≤ 1225 GeV a wall can be a detonation or a hybrid. A
  run stays on the branch it is on when η changes, unless that branch ends at the new η.
* **The detonation branch ends between η = 1225 and 1250 GeV, at v_w ≈ 0.88.**
  - The up ramp follows the branch: v_w = 0.911 at η = 1050, 0.904 at 1100, 0.887 at 1200 and
    0.874 at 1250.
  - At η = 1200 and 1225 the detonation is steady. After the jump to 1200 it settles at 0.881
    (t ≈ 0.06) and then rises slowly to 0.888 at t = 0.2. Held at 1225, it stays at 0.880–0.882 for
    0.11 GeV⁻¹. Like the runs from the critical bubble, these walls speed up slowly as their radius
    grows.
  - At η = 1250 the detonation is not steady. After the jump it slows from 0.882 to 0.853 within
    0.02 GeV⁻¹ and collapses at t ≈ 0.075. Held at 1250 after the ramp, it slows from 0.874
    (t = 0.15) to 0.850 (t = 0.185) and collapses at t ≈ 0.19.
  - The continuous ramp outruns this slow decay. It stays on the branch down to v_w = 0.853 at
    η = 1282 and collapses at η ≈ 1290–1300.
  - The slowest steady detonation (0.880) lies between the two estimates of c_J: 0.872 (ν model)
    and 0.887 (bag formula).
* **Past the end, a detonation decays into the hybrid of the same η.**
  - The wall slows below the hybrid speed, to 0.64–0.67. A shock forms ahead of it: T ahead jumps
    from 1.00 to 1.39–1.45 Tₙ within ≈ 0.005 GeV⁻¹.
  - The wall then approaches the scan's hybrid from below. At t = 0.15 it is 1.1·10⁻³ slower
    (η = 1400, 1600, 2000).
* **The hybrid branch reaches η = 0.**
  - Every jump down and the down ramp stay hybrids. At t = 0.2, v_w rises as η falls: 0.7397
    (η = 1000), 0.7472 (700), 0.7570 (300) and 0.7641 (0).
  - These speeds still fall slowly, the more so the larger the step down from 1200 GeV. At η = 0,
    dv_w/dt = −0.027 at t = 0.1 and −0.0065 at t = 0.19. Fits over t ≥ 0.08 to v_∞ + A/t and to
    v_∞ + B·e^(−t/τ) both match (rms 3·10⁻⁵) and give v_∞ = 0.7627 and 0.7639. At η = 300 they
    give 0.7560–0.7568; at η = 1000 the speed is 0.7396 within 1·10⁻⁴.
  - The down ramp passes the same η about 1·10⁻³ faster (0.7581 at η = 300, 0.7649 when it reaches
    η = 0 at t = 0.25). After a step down the speed first rises within ≈ 0.01 GeV⁻¹ and then falls
    slowly (middle right of the figure). The ramp does not wait for the slow part, so it does not
    check the end value independently.
  - The plasma ahead of these walls is heated to about T_c = 1.4327 Tₙ. At the end, T ahead is
    1.424 Tₙ at η = 1000, 1.434 at 700 (above T_c from t ≈ 0.16), and 1.447 at 300 and 1.457 at 0
    (both above T_c from t ≈ 0.06). The collaborators' LTE profile has 1.436 Tₙ, also just
    above T_c.
  - **η = 0 is the LTE wall of this code,** with v_w ≈ 0.763 (0.7641 at t = 0.2). Ahead of the
    wall the largest v is 0.601 and the largest T is 1.457 Tₙ; the shock front moves at
    ≈ 0.78–0.79. The wall is 22 dr wide (γ_w = 1.55) and resolved, unlike the η = 0 runaway from the
    critical bubble (4.3 dr, γ_w ≈ 11).
  - **Against the collaborators' LTE hybrid** (v_w = 0.7408; just ahead v = 0.593 and
    T = 1.436 Tₙ; front at 0.771):
    - this wall is ≈ 0.022 faster, and the plasma ahead of it slightly faster and hotter;
    - the rarefaction behind it starts at ξ ≈ 0.55 (this code's c_s,b), not at 0.58 (bottom right
      of the figure).
* **So the jump of the scan is a property of the start.**
  - From the critical bubble, the wall reaches the detonation for η ≤ 1030 and the hybrid for
    η ≥ 1040.
  - Both branches extend across that point: the detonations to 1225–1250 GeV, the hybrids to η = 0.
  - The gap in v_w (0.764–0.880) lies between the fastest hybrid (at η = 0) and the slowest
    detonation (at the end of its branch).
* **Lattice: x1 only.** On x2 the hybrid at η = 1050 was 0.0025 faster and the detonation at η = 1000
  0.0013 faster (*Resolution check*). The η = 0 hybrid and the end of the detonation branch can
  move by similar amounts. (Later check: the η = 0 hybrid is 0.0035 faster on x2 and about 0.007
  faster in the limit; *Finer lattices and flux-corrected transport*, below.)
* **Time: up to t = 0.25 GeV⁻¹.** The end of the detonation branch is found for walls up to
  R_w ≈ 0.22 GeV⁻¹. These detonations speed up slowly as they grow, so later it may move to a
  slightly larger η.

## Finer lattices and flux-corrected transport (11 December 2026)

Runs made to test flux-corrected transport (FCT) and its redesign on this benchmark
(docs/code_summary.pdf, Sec. "The redesign on the conformal benchmark"; results and figure data in
`verification/experiments/fct_results/benchmark_g04_nZp80/`). They used the experimental GPU build
of `verification/experiments/fct_port`. With its FCT keys off that build reproduces `cuda/bin` bit
for bit, so its low-order runs are this scan's scheme. Same config (consistent EoS, centred fluxes),
dt = dr/10, from the critical bubble.

* **η = 2000 GeV**, R = t_end = 0.15 GeV⁻¹, ξ_w (slope of R_w over the last 30%):

  | dr [GeV⁻¹] | 4·10⁻⁵ | 2·10⁻⁵ | 10⁻⁵ (x1) | 5·10⁻⁶ (x2) |
  |---|---|---|---|---|
  | low order (the scan's scheme) | 0.7058 | 0.7104 | 0.7132 | 0.7147 |
  | FCT (`fct = 1`) | 0.7160 | 0.7161 | 0.7162 | 0.7162 |

  The x1 run reproduces the scan's (ξ_w = 0.71316, v_w = 0.7134 at t = 0.15). The low order gains 4.6, 2.7
  and 1.5·10⁻³ per halving of dr, so its limit is 0.7162 (first order) to 0.7165 (with the observed
  ratio 1.8), where FCT is on every lattice. On x1 the low order is 0.003 slow.
* **η = 7000 GeV** (the slowest hybrid of the scan), R = t_end = 0.15 GeV⁻¹, ξ_w as above:

  | dr [GeV⁻¹] | 4·10⁻⁵ | 2·10⁻⁵ | 10⁻⁵ (x1) | 5·10⁻⁶ (x2) |
  |---|---|---|---|---|
  | low order (the scan's scheme) | 0.5925 | 0.5877 | 0.5849 | 0.5834 |
  | FCT (`fct = 1`) | 0.5798 | 0.5813 | 0.5817 | – |
  | FCT with acoustic dissipation (`fct = 1`, `fct_acoustic = 1`) | 0.5798 | 0.5813 | 0.5817 | 0.5818 |

  The x1 run reproduces the scan's (ξ_w = 0.58489). Here the low order is too **fast** and
  converges from above: it loses 4.8, 2.8 and 1.5·10⁻³ per halving of dr, so its limit is 0.5819
  (first order) to 0.5816 (observed ratio 1.9). FCT approaches the same value from below and
  converges faster (0.5818 on x2 with acoustic dissipation, which gives FCT's ξ_w to 3·10⁻⁵ on the
  other lattices). On x1 the low order is 0.003 fast. Every run still accelerates (by 1.3·10⁻³ over
  its last 20%), so these are speeds at t = 0.15, not terminal ones.
* **The η = 0 hybrid** (η = 1200 GeV, 0 from t = 0.05; R = t_end = 0.2 GeV⁻¹; as in *Hysteresis*):

  | dr [GeV⁻¹] | 2·10⁻⁵ | 10⁻⁵ (x1) | 5·10⁻⁶ (x2) |
  |---|---|---|---|
  | low order: ξ_w over 0.14 < t < 0.2 | 0.7586 | 0.7643 | 0.7678 |
  | low order: v_w at t = 0.2 | 0.7584 | 0.7641 | 0.7677 |
  | low order: v_∞ (fits to v_∞ + A/t and v_∞ + B·e^(−t/τ), t ≥ 0.08) | 0.7568, 0.7581 | 0.7627, 0.7639 | 0.7664, 0.7675 |
  | low order: v_w at t = 0.11 | 0.7596 | 0.7651 | 0.7686 |
  | FCT: v_w at t = 0.11 | 0.7731 | 0.7729 | 0.7727 |
  | FCT with acoustic dissipation: v_w at t = 0.11 | 0.7732 | 0.7729 | 0.7727 |
  | FCT with acoustic dissipation: ξ_w over 0.14 < t < 0.2 | 0.7727 | 0.7721 | 0.7720 |
  | FCT with acoustic dissipation: v_∞ (the same fits) | 0.7716, 0.7725 | 0.7708, 0.7718 | 0.7707, 0.7717 |
  | low order: T ahead of the wall at t = 0.2 [Tₙ] | 1.448 | 1.457 | 1.463 |

  - The x1 run reproduces the hysteresis run (0.7641 at t = 0.2; v_∞ 0.7627 and 0.7639).
  - The low order converges slowly towards FCT's lattice-independent speed: its deficit at
    t = 0.11 (0.0135, 0.0078, 0.0041) falls by 1.7–1.9 per halving.
  - FCT with acoustic dissipation (`fct = 1`, `fct_acoustic = 1`) moves as FCT does up to t = 0.11
    but runs to the end, and approaches from above. So the continuum ξ_w over 0.14 < t < 0.2 lies
    between 0.768 and 0.772 (the low order extrapolates to 0.771 at first order), about 0.007
    above x1, and v_∞ ≈ 0.771 (the low order's fits extrapolate to 0.770–0.771 at first order).
  - **So the LTE wall of this code is v_w ≈ 0.771, ≈ 0.030 faster than the collaborators' 0.7408**
    (x1 alone gave 0.763).
  - FCT stops on x1 and x2 at t = 0.113, when the compression wave launched inwards by the switch
    to η = 0 focuses at the bubble centre (there T reaches 1.3–2.9 Tₙ, also in the low-order runs).
    Its speeds are therefore compared at t = 0.11.
* **So the scan lattice flattens v_w(η):** on x1 the fast hybrids are too slow (by 0.003 at
  η = 2000 and about 0.007 at η = 0) and the slowest one too fast (by 0.003 at η = 7000); the error
  falls at about first order in dr. The other scan points were not rerun; the edges of the gap may
  move by similar amounts. The resolution check above found 0.0013–0.0025 from x1 to x2 at η = 1000
  and 1050.

## Fluid step of new runs (`fct_redesign/`, 12 December 2026)

`field_fluid_cuda` has defaulted to the redesigned flux-corrected transport since 12 December 2026, and
since 14 December 2026 to the redesign with the L-stable source step (`human_redable/README.md`,
section Fluid step). `scan.py`, `hysteresis.py`, `plot_scan.py` and `plot_hysteresis.py` take
`--scheme`. Their default is the program's default, with the L-stable source step since 15 December
2026 (the explicit source step before):

| `--scheme` | fluid step (keys passed to `field_fluid_cuda`) | results and figures |
|---|---|---|
| `fct_redesign` (default) | redesigned flux-corrected transport with the expansion cap and the admissibility limiter (since 13 Dec 2026), with the L-stable source step (since 15 Dec 2026): `fct=1 centred_fluxes=1 fct_acoustic=1 fct_exp_pre=0.02 fct_admissible=0.5 implicit_source=1 sigma_vacuum=1` | `fct_redesign/`, laid out as this folder: `fct_redesign/<tag>/`, `fct_redesign/hysteresis/`, the figures |
| `upwind_centred` | upwind step with centred fluxes (`fct=0 centred_fluxes=1`), the step of the scan and hysteresis results above | this folder, as before |

- The keys are passed explicitly, so a later change of the program's defaults does not change what
  a folder holds. The `result.json` of a new run also records its scheme.
- Nothing has been rerun with the redesign yet. `fct_redesign/` appears with the first such run.
- The admissibility limiter keeps the redesign from leaving a node without a plasma state, which
  stopped it on the g_BL = 0.3 point (`human_redable/README.md`, Fluid step). On this benchmark it
  did not act at η = 2000 and 7000 GeV (no edge cut on x1, to t = 0.15 GeV⁻¹; 13 Dec 2026, with the
  explicit source step), so there the redesign's earlier results stand.
- At η = 2000 GeV the L-stable source step changes ξ_w by 8·10⁻¹⁰. Run as `scan.py --tag x1_t015`
  runs it (x1, to t = 0.15 GeV⁻¹; 15 Dec 2026, into a scratch folder), `fct_redesign` gives a hybrid
  with ξ_w = 0.7153898 with either source step, as did the redesign's run of 11 Dec 2026. Other η,
  the hysteresis runs and finer lattices have not been run with it
  (`verification/experiments/implicit_source/README.md`, The scan scripts).
- The η = 0 panel of `plot_scan.py` needs `early_eta0_x1.npz`, from a pilot run, in the scheme's
  folder. Without it the panel says so.

## Files

| file | contents |
|---|---|
| `conformal_BL_g04_nZp80.cfg` | model and lattice (the scan overrides R, t_max, psteps, dr, dt) |
| `bench.py` | constants (Tₙ, v_t, T_c, α, c_J, c_s), the fluid steps (`SCHEMES`) and their folders, running one case, analysis of the snapshots |
| `scan.py` | runs a list of η (snapshots in a scratch folder, deleted after the analysis); `--scheme` |
| `plot_scan.py` | the figure `vw_vs_eta_<tag>.png/.pdf`; `--scheme` |
| `hysteresis.py` | runs with η changed during the run (`eta_schedule`): `jump`, `ramp`; `refresh` recomputes the derived fields of result.json; `--scheme` |
| `plot_hysteresis.py` | the figure `hysteresis_vw.png/.pdf`; `--scheme` |
| `fct_redesign/` | the same files and folders for the redesigned flux-corrected transport (not yet run) |
| `docs/histeresis.tex`, `.pdf` | write-up of the hysteresis test; its figures and tables come from `docs/make_hysteresis_figures.py` |
| `hysteresis/<name>/` | one folder per run, files as in the scan folders; `up_<η0>_to_<η1>` and `down_…` (jump at t = 0.05), `ramp_<η0>_to_<η1>`; `hysteresis/summary.json` |
| `lte_profile/` | the collaborators' LTE profile (`0.74076.csv`, `0.74076_bis.csv`) |
| `early_eta0_x1.npz` | η = 0, x1: r, φ/v_t, v, T/Tₙ at t = 0.0025 … 0.02 and R_w (from a t = 0.25 pilot run, R = 0.25) |
| `x1_t015/`, `x2_t015/`, `x2_t010/` | one folder per η plus `summary.json` |
| `…/eta_<η>/result.json` | summary: v_w, ξ_w (fit over the last 30%), drift, type, T and v ahead, front |
| `…/eta_<η>/track.json` | per snapshot (every 2.5·10⁻³ GeV⁻¹): R_w, width, v_w, extremes, T ahead, front |
| `…/eta_<η>/final.npz` | the last snapshot (r, φ, φ̇, ψ, v, T, P, τ, Z) |
| `…/eta_<η>/profiles.npz` | φ/v_t, v, T/Tₙ every 10th snapshot (float32) |
| `…/eta_<η>/run_info.json`, `log.txt` | settings, timing and status of the run |

Reproduce the results above (from the project folder; one GPU run at a time). Without
`--scheme upwind_centred` the same commands run the redesigned flux-corrected transport and write into
`fct_redesign/`.

```
python cuda/runs/benchmark_g04_nZp80/scan.py --scheme upwind_centred --tag x1_t015 --etas 0 10 30 100 300 500 700 1000 1010 1020 1030 1040 1050 1100 1150 1200 1400 1600 1800 2000 2200 2500 2800 3000 4000 5000 7000 8500 10000 30000 100000 --tmax 0.15 --R 0.15 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/scan.py --scheme upwind_centred --tag x2_t015 --etas 1000 1050 --tmax 0.15 --R 0.15 --dr 5e-6 --dt 5e-7 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/scan.py --scheme upwind_centred --tag x2_t010 --etas 0 --tmax 0.1 --R 0.1 --dr 5e-6 --dt 5e-7 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/plot_scan.py --scheme upwind_centred --tag x1_t015 --extra x2_t010 x2_t015 --lte cuda/runs/benchmark_g04_nZp80/lte_profile
python cuda/runs/benchmark_g04_nZp80/hysteresis.py jump --scheme upwind_centred --eta0 1000 --eta1 1030 1040 1100 1200 1250 1300 1400 1600 2000 --tmax 0.2 --R 0.2 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/hysteresis.py jump --scheme upwind_centred --eta0 1200 --eta1 0 300 700 1000 --tmax 0.2 --R 0.2 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/hysteresis.py ramp --scheme upwind_centred --eta0 1000 --eta1 1500 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/hysteresis.py ramp --scheme upwind_centred --eta0 1000 --eta1 1250 --t1 0.15 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/hysteresis.py ramp --scheme upwind_centred --eta0 1000 --eta1 1225 --t1 0.14 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/hysteresis.py ramp --scheme upwind_centred --eta0 1200 --eta1 0 --work <scratch>
python cuda/runs/benchmark_g04_nZp80/plot_hysteresis.py --scheme upwind_centred
```
