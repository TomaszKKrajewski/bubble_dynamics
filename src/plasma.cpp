#include "plasma.hpp"

#include "thermodynamics/equation_of_state.hpp"

namespace {

// Csolver.tauZphi2Tpv_new: Newton-Halley iteration for the temperature in
//   f(T) = tau + p(phi, T) - (w + sqrt(w^2 + 4 Z^2)) / 2 = 0,
// at most 100 iterations, until |dT| <= 1.11e-16 + 1.48e-8 |T|; then P = p(phi, T), v = Z / (tau + P).
// If f' vanishes, T, P and v keep their values (Csolver raises there, but the exception cannot leave
// its cdef function).
void solve_node(const potential::cpu::Potential& V, double tau, double Z, double phi, double& T, double& P, double& v) {
    const thermodynamics::EquationOfState<potential::cpu::Potential> eos(V);
    double x = T, x0 = T;
    for (int iteration = 0; iteration < 100; ++iteration) {
        const thermodynamics::Quantities q = eos(phi, x0);
        const double p = q.p, w = q.w;
        const double dp = q.dpdT, d2p = q.d2pdT2, dw = q.dwdT, d2w = q.d2wdT2;
        const double root = std::sqrt(w * w + 4 * Z * Z);

        const double f = tau + p - 0.5 * (w + root);
        if (f == 0.) break;
        const double f1 = dp - 0.5 * (dw + (w * dw) / root);
        if (f1 == 0) return;
        // f'' as in Csolver.pyx, whose last term has an extra dw (w dw) / root: it only changes Halley's
        // correction, not the root
        const double f2 = d2p - 0.5 * (d2w + ((w * d2w + dw * dw) * root - (dw + (w * dw)) * (w * dw) / root) /
                                                 (w * w + 4 * Z * Z));
        double step = f / f1;
        const double halley = step * f2 / f1 / 2;
        if (std::fabs(halley) < 1.) step /= 1.0 - halley;
        x = x0 - step;
        if (std::fabs(x - x0) <= 1.11e-16 + 1.48e-8 * std::fabs(x)) break;
        x0 = x;
    }
    T = x;
    P = eos.pressure(phi, x);
    v = Z / (tau + P);
}

}  // namespace

void solve_primitives(const potential::cpu::Potential& V, const Vec& tau, const Vec& Z, const Vec& phi, Primitives& x, int N) {
#pragma omp parallel for schedule(dynamic, 128) if (N > 2048)
    for (int j = 0; j < N; ++j) solve_node(V, tau[j], Z[j], phi[j], x.T[j], x.P[j], x.v[j]);
}
