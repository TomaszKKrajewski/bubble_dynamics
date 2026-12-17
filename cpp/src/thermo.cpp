#include "thermo.hpp"

#include <cmath>

namespace ff {

void tauZphi2Tpv(const Potential& V, double tau, double Z, double phi, double& T, double& P, double& v) {
    const int maxiter = 100;
    const double tol = 1.11e-16;
    const double rtol = 1.48e-8;
    double x = T;
    double x0 = T;
    for (int itr = 0; itr < maxiter; ++itr) {
        // Equation of state at x0 (Cthermo.pyx), from VT and its T derivatives.
        double d[4];
        V.T_derivatives(phi, x0, d);
        const double p = -d[0];
        const double eps = d[0] - x0 * d[1];
        const double w = eps + p;
        const double dpdT = -d[1];
        const double d2pdT = -d[2];
        const double depsdT = -x0 * d[2];
        const double d2epsdT = -d[2] - x0 * d[3];
        const double dwdT = depsdT + dpdT;
        const double d2wdT = d2epsdT + d2pdT;
        const double root = std::sqrt(w * w + 4 * Z * Z);

        const double fval = tau + p - 0.5 * (w + root);  // solve_func
        if (fval == 0.) break;
        const double fder = dpdT - 0.5 * (dwdT + (w * dwdT) / root);  // solve_func_prime
        if (fder == 0) return;  // Csolver raises here; the exception cannot leave the cdef void function
        double newton_step = fval / fder;
        const double fder2 =  // solve_func_prime2 (kept exactly as in Csolver.pyx)
            d2pdT - 0.5 * (d2wdT + ((w * d2wdT + dwdT * dwdT) * root - (dwdT + (w * dwdT)) * (w * dwdT) / root) /
                                       (w * w + 4 * Z * Z));
        // Halley's correction, only when the denominator stays close enough to 1
        const double adj = newton_step * fder2 / fder / 2;
        if (std::fabs(adj) < 1.) newton_step /= 1.0 - adj;
        x = x0 - newton_step;
        if (std::fabs(x - x0) <= tol + rtol * std::fabs(x)) break;
        x0 = x;
    }
    T = x;
    P = -V.VT(phi, x);
    v = Z / (tau + P);
}

}  // namespace ff
