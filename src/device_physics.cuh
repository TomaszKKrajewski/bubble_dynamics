// Device (GPU) versions of the friction sources and the primitive-variable solver of the host code
// (evolution.cpp, src/primitive_variables), as far as the time step uses them. The potentials on the GPU are in
// src/potential (potential::gpu::PolynomialPotential, potential::gpu::ConformalPotential).
//
// Every expression is written as in the host code (which follows the Cython code), with the same
// operation order; the build uses --fmad=false, so no multiply-adds are fused. Only +, -, *, / and
// sqrt are correctly rounded on both sides. pow with an integer exponent is evaluated correctly
// rounded (ipow), as the host library does almost always.
#pragma once

#include <cuda_runtime.h>

#include "interpolation_function_1D.cuh"           // thermal_functions::gpu::ipow
#include "potential/conformal/conformal_potential.cuh"
#include "potential/polynomial/polynomial_potential.cuh"
#include "step_formulas.hpp"  // the formulas the CPU step shares
#include "thermodynamics/equation_of_state.hpp"

namespace ffcuda {

// step_formulas.hpp: lorentz_gamma(v) = 1 / sqrt(1 - v^2)
__host__ __device__ __forceinline__ double gam(double v) { return 1 / sqrt(1 - v * v); }

// The correctly rounded integer power (external/thermal_functions)
using thermal_functions::gpu::ipow;

// ------------------------------------------------------------------------------------------------
// Friction sources (field_source of evolution.cpp) with dV = dV_T/dphi(phi, T) passed in, and the
// primitive-variable solver (primitive_variables::from_conserved on the host)
// ------------------------------------------------------------------------------------------------

__device__ __forceinline__ double Gf_tau(double dV, double eta, double dphidt, double dphidr, double v) {
    return dV * dphidt + eta * gam(v) * (dphidt + v * dphidr) * dphidt;
}
__device__ __forceinline__ double Gf_Z(double dV, double eta, double dphidt, double dphidr, double v) {
    return -dV * dphidr - eta * gam(v) * (dphidt + v * dphidr) * dphidr;
}

// Newton-Halley iteration for T of tau + p(phi, T) - (w + sqrt(w^2 + 4 Z^2))/2 = 0, started from
// T; then P = p(phi, T), v = Z / (tau + P). Leaves T, P, v unchanged if the derivative vanishes.
template <class Pot>
__device__ void tauZphi2Tpv(const Pot& V, double tau, double Z, double phi, double& T, double& P, double& v) {
    const int maxiter = 100;
    const double tol = 1.11e-16;
    const double rtol = 1.48e-8;
    double x = T;
    double x0 = T;
    for (int itr = 0; itr < maxiter; ++itr) {
        const potential::TemperatureDerivatives VT = V.T_derivatives(phi, x0);
        const double p = thermodynamics::pressure(VT);
        const double w = thermodynamics::enthalpy_density(VT, x0);
        const double dpdT = thermodynamics::dpdT(VT);
        const double d2pdT = thermodynamics::d2pdT2(VT);
        const double dwdT = thermodynamics::dwdT(VT, x0);
        const double d2wdT = thermodynamics::d2wdT2(VT, x0);
        const double root = sqrt(w * w + 4 * Z * Z);

        const double fval = tau + p - 0.5 * (w + root);
        if (fval == 0.) break;
        const double fder = dpdT - 0.5 * (dwdT + (w * dwdT) / root);
        if (fder == 0) return;
        double newton_step = fval / fder;
        const double fder2 =
            d2pdT - 0.5 * (d2wdT + ((w * d2wdT + dwdT * dwdT) * root - (dwdT + (w * dwdT)) * (w * dwdT) / root) /
                                       (w * w + 4 * Z * Z));
        const double adj = newton_step * fder2 / fder / 2;
        if (fabs(adj) < 1.) newton_step /= 1.0 - adj;
        x = x0 - newton_step;
        if (fabs(x - x0) <= tol + rtol * fabs(x)) break;
        x0 = x;
    }
    T = x;
    P = thermodynamics::pressure(V, phi, x);
    v = Z / (tau + P);
}

}  // namespace ffcuda
