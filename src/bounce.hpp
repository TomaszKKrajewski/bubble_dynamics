// Critical bubble (O(3) bounce) at temperature T,
//     phi'' + (2/r) phi' = dV_T/dphi,   phi'(0) = 0,   phi(r -> infinity) = 0,
// in place of CosmoTransitions' SingleFieldInstanton used by bubble.py: shooting on phi(0) with a
// Dormand-Prince 5(4) integration from the centre, bisecting between overshoot (phi < 0) and
// undershoot (phi' > 0) in x = -log(1 - phi(0)/v_t) as CosmoTransitions does. The two bracketing shots
// agree up to some radius; beyond it the profile is the linearised tail phi ~ exp(-m r)/r.
#pragma once

#include "lattice.hpp"
#include "potential/potential.hpp"

struct Bounce {
    double vt = 0, vt_grid = 0;    // broken minimum, and its value on the search grid (bubble.py's)
    double phi_top = 0;            // top of the barrier
    double phi_bar = 0;            // V(phi_bar) = V(0) on the far side of the barrier
    double rscale = 0;             // CosmoTransitions' length scale of the barrier
    double phi0 = 0;               // field at the centre
    double S3 = 0;                 // 4 pi int r^2 (phi'^2/2 + V - V(0)) dr
    double virial = 0;             // int r^2 (V - V(0)) / int r^2 phi'^2/2, -1/3 for an exact bounce
    double r_match = 0, m = 0;     // the tail phi ~ exp(-m r)/r, m^2 = V''(0), starts at r_match
    int bisections = 0;
    Vec phi;                       // on the lattice nodes
};

// Without a closed form for the broken minimum, it is the lowest point of V on scan_points equally
// spaced values in [0, scan_max] (bubble.py: np.linspace(0, 20000, 1000000)), refined by bisection.
Bounce critical_bubble(const potential::cpu::Potential& V, double T, const Vec& r, double scan_max, long long scan_points);
