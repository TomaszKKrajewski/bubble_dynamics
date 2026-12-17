// Critical bubble (O(3) bounce) at temperature T, replacing CosmoTransitions' SingleFieldInstanton
// used by bubble.py:
//     phi'' + (2/r) phi' = dV_T/dphi(phi, T),   phi'(0) = 0,   phi(r -> infinity) = 0.
//
// Shooting on phi(0): Dormand-Prince 5(4) integration from the centre (series start), overshoot
// (phi < 0) and undershoot (phi' > 0) classification, bisection in x = -log(1 - phi(0)/v_t) as in
// CosmoTransitions. The two bracketing shots agree up to a radius where their difference starts to
// grow; beyond it the linearised tail phi ~ exp(-m r)/r of the false vacuum is used (or phi = 0).
#pragma once

#include <vector>

#include "config.hpp"
#include "lattice.hpp"
#include "potential.hpp"

namespace ff {

struct BounceOptions {
    double vt_scan_max = 20000.;          // bubble.py: np.linspace(0, 20000, 1000000) for the minimum
    long long vt_scan_points = 1000000;   // (used when the potential has no closed-form minimum)
    double rtol = 1e-10;                  // relative tolerance of the ODE integration
    double xtol = 1e-14;                  // bisection tolerance (relative, on x)
    double match_tol = 1e-6;              // relative difference of the bracketing shots for the tail
    bool exponential_tail = true;         // false: phi = 0 beyond the matching radius
    bool verbose = true;
};

struct BounceResult {
    double T = 0;
    double vt = 0;        // broken-phase minimum (refined)
    double vt_grid = 0;   // grid value of the scan (what bubble.py uses), = vt when known exactly
    double phi_top = 0;   // top of the barrier
    double phi_bar = 0;   // V(phi_bar) = V(0) on the broken side of the barrier
    double rscale = 0;    // CosmoTransitions' length scale of the barrier
    double phi0 = 0;      // field at the centre
    double S3 = 0;        // 4 pi int r^2 (phi'^2/2 + V - V(0)) dr
    double virial = 0;    // int r^2 (V - V(0)) / int r^2 phi'^2/2, = -1/3 for an exact bounce
    double r_match = 0;   // radius where the tail takes over
    double m_false = 0;   // sqrt(V''(0)): decay rate of the tail
    int bisections = 0;
    std::vector<double> R, Phi, dPhi;  // profile on the integrator's steps, r <= r_match
    Vec phi;                           // profile on the lattice
};

BounceOptions bounce_options(const Config& cfg);

BounceResult solve_bounce(const Potential& V, double T, const Vec& r_lattice, const BounceOptions& opt);

}  // namespace ff
