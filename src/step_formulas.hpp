// Formulas of one node or edge that both time steps evaluate: TimeStep (evolution.cpp) on the CPU and the
// kernels of cuda/gpu_simulation.cu on the GPU, which nvcc compiles from this same header. Written once, so
// that the two steps cannot drift apart. Only +, -, *, /, sqrt, fabs and comparisons, which are correctly
// rounded on both (README.md, Build: no fused multiply-adds on either).
#pragma once

#include <math.h>

#include "potential/potential.hpp"  // potential::TemperatureDerivatives

#ifdef __CUDACC__
#define FF_HD __host__ __device__ __forceinline__
#else
#define FF_HD inline
#endif

// std::max and std::min of two doubles (the first argument when they compare equal)
FF_HD double max2(double a, double b) { return (a < b) ? b : a; }
FF_HD double min2(double a, double b) { return (b < a) ? b : a; }

FF_HD double lorentz_gamma(double v) { return 1 / sqrt(1 - v * v); }

// Pressure and enthalpy density from V_T at temperature T: p = -V_T, w = e + p with e = V_T - T dV_T/dT.
struct PressureEnthalpy {
    double p, w;
};
FF_HD PressureEnthalpy pressure_enthalpy(const potential::TemperatureDerivatives& d, double T) {
    const double p = -d.VT;
    return {p, (d.VT - T * d.dVTdT) + p};
}

// A pair of values for tau and Z.
struct TauZ {
    double tau, Z;
};

// ---- implicit_source (README.md: Fluid step) ----
// The field source of a node, S = (dV_T/dphi + F) (phidot, -d_r phi) for tau and Z, depends on them through
// the plasma's T and v, and through the friction F = eta gamma (phidot + v d_r phi) it is stiff for large eta.
// Its Jacobian, without the dV_T/dphi part and the pressure gradient, is J = (phidot, -psi) c^T with
// c = (dF/dv) grad v: one eigenvalue, lambda = c . (phidot, -psi), about -eta psi^2 / w. c of a node with the
// plasma's T, v (d: V_T and its T derivatives there) and the field phidot, psi of the source, with s = dp/dT,
// w = T s and w_T = dw/dT as solve_primitives takes them:
//   c = eta gamma (v phidot + psi) / (w (w_T - s (1 + v^2))) (-w_T v, w_T - s (1 - v^2)).
FF_HD TauZ source_gradient(const potential::TemperatureDerivatives& d, double T, double v, double phidot, double psi, double eta) {
    const double w = pressure_enthalpy(d, T).w, s = -d.dVTdT, w_T = -T * d.d2VTdT2 + s;
    const double k = eta * lorentz_gamma(v) * (v * phidot + psi) / (w * (w_T - s * (1 + v * v)));
    return {-k * w_T * v, k * (w_T - s * (1 - v * v))};
}

// z = lambda dt of the stiff mode, along (phidot, -psi)
FF_HD double stiff_z(const TauZ& c, double phidot, double psi, double dt) { return dt * (c.tau * phidot - c.Z * psi); }

// The stiff mode in the step from t to t + dt; sigma = c . S of the sources S = -G / vol at t and at t + dt/2
// (sigma0, sigma_m), and sigma_lo = c . the low-order step's whole rate (its fluxes and the source at t; with
// sigma_vacuum also the change of V_vacuum(phi) in tau). Both increments are along (phidot, -psi).
//  - The low-order step carries the mode by 1 + z, past the balance of its source and fluxes for z < -1.
//    low_order_damping stops it there: the rate along c times P = min(1, -1/z).
//  - stiff_correction, added to fix B's step, makes it the W-method with the stability function
//    R(z) = (1 + (1 - 2 g) z) / (1 - g z)^2, g = 1 - 1/sqrt(2): second order for any c, L-stable, and
//    without a change where the sources at t and t + dt/2 agree. It takes back the damping of the
//    low-order step, to that order, so the step's result does not depend on it.
constexpr double kG = 0.2928932188134524756;  // 1 - 1/sqrt(2)
FF_HD double damping(double z) { return z < -1 ? -(1 + z) / (z * z) : 0.; }  // (P - 1) / z
FF_HD double low_order_damping(double z, double sigma_lo, double dt) { return dt * dt * damping(z) * sigma_lo; }
FF_HD double stiff_correction(double z, double sigma0, double sigma_m, double sigma_lo, double dt) {
    const double a = kG * (2 * (1 - kG) - kG * z) / ((1 - kG * z) * (1 - kG * z));  // (alpha - 1) / z
    return dt * dt * (a * (sigma_m - sigma0) - damping(z) * (1 + (1 + z * a) * z / 2) * sigma_lo);
}

// ---- fct: edge e lies between nodes e and e + 1, at r_{e+1}; f[e] moves vol * u from node e + 1 to node e ----

// d of the acoustic (Rusanov) dissipation dt d (u_{e+1} - u_e) of an edge at radius r between nodes with
// velocities v0, v1: the largest signal speed (|v| + c) / (1 + |v| c) less the |v| the upwind step has
FF_HD double acoustic_coefficient(double c, double v0, double v1, double r) {
    const double va0 = fabs(v0), va1 = fabs(v1);
    const double lam0 = (va0 + c) / (1. + va0 * c), lam1 = (va1 + c) / (1. + va1 * c);
    return 0.5 * (r * r) * max2(max2(lam0, lam1) - max2(va0, va1), 0.);  // r^2 as a product, as the port
}

// expansion cap of an edge: max(0, 1 - dv / cap) where the averaged v rises by dv from v0 to v1
FF_HD double expansion_cap(double cap, double v0, double v1) { return min2(max2(1. - (v1 - v0) / cap, 0.), 1.); }

// prelimiting: no antidiffusion f down the gradient of the low-order solution u0, u1 of the edge's nodes
FF_HD double prelimit(double f, double u0, double u1) { return f * (u0 - u1) < 0. ? 0. : f; }

// Zalesak's ratios of node i (one pass): how far the fluxes f of its edges may raise and lower u_i
// without leaving the range of u over the node and its two neighbours
struct Ratios {
    double plus, minus;
};
FF_HD Ratios zalesak_ratios(const double* f, const double* u, const double* vol, int i, int N) {
    double in = 0.0, out = 0.0;  // sums of the fluxes that raise and that lower u_i
    if (i < N - 1) {
        in += max2(f[i], 0.0);
        out += min2(f[i], 0.0);
    }
    if (i > 0) {
        in -= min2(f[i - 1], 0.0);
        out -= max2(f[i - 1], 0.0);
    }
    double hi = u[i], lo = u[i];
    if (i > 0) {
        hi = max2(hi, u[i - 1]);
        lo = min2(lo, u[i - 1]);
    }
    if (i < N - 1) {
        hi = max2(hi, u[i + 1]);
        lo = min2(lo, u[i + 1]);
    }
    const double room_up = vol[i] * (hi - u[i]), room_down = vol[i] * (lo - u[i]);
    return {in > 0.0 ? min2(1.0, room_up / in) : 1.0, out < 0.0 ? min2(1.0, room_down / out) : 1.0};
}
// the factor of the flux f of edge e from the ratios of its nodes
FF_HD double zalesak_factor(double f, const double* R_plus, const double* R_minus, int e) {
    return f >= 0.0 ? min2(R_plus[e], R_minus[e + 1]) : min2(R_minus[e], R_plus[e + 1]);
}

// The admissibility limiter (fct.admissible = kappa) on the limited fluxes ft, fz of edge e, before they are
// added to tau, Z. A plasma state (T > 0, |v| < 1) exists only where q = tau - V_vacuum(phi) - |Z| > 0, and
// Zalesak's bounds on tau and Z, taken separately, cannot keep q positive. q is concave in (tau, Z), so q of
// a node keeps at least kappa times its value before the fluxes if each of its edges, its fluxes taken n
// times (n: the number of edges of the node), would keep that on its own. The edge gets one factor for both
// fluxes, the smaller of its two nodes' needs; where q is not positive the factor is 0. Along the way to q,
// the concave q stays above the chord (1 - a) q_low + a q, which is kappa q_low at the factor a.
FF_HD double admissible_factor(double kappa, int e, int N, const double* tau, const double* Z, const double* vac,
                               const double* vol, double ft, double fz) {
    // sign +1 for the edge above the node (it adds the fluxes to the node), -1 for the edge below
    const auto node = [&](int j, double sign) {
        const double n = (j == 0 || j == N - 1) ? 1. : 2.;
        const double q_low = tau[j] - vac[j] - fabs(Z[j]);
        const double t = tau[j] + sign * n * ft / vol[j], z = Z[j] + sign * n * fz / vol[j];
        const double q = t - vac[j] - fabs(z);
        if (!(q_low > 0)) return 0.;
        if (q >= kappa * q_low) return 1.;
        return (1. - kappa) * q_low / (q_low - q);
    };
    return min2(node(e, 1.), node(e + 1, -1.));
}
