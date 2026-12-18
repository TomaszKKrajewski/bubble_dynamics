/*!
 * \file test_polynomial_potential.cpp
 *
 * \brief potential::cpu::PolynomialPotential with the parameters of the benchmark M2: its derivatives against
 * central differences of V, its temperature derivatives against V, the vacuum energy and the broken minimum.
 */
#include <cmath>

#include "check.hpp"
#include "potential/polynomial/polynomial_potential.hpp"

int main()
{
    /* the benchmark M2 of Krajewski, Lewicki & Zych (configs/polynomial_M2.cfg) */
    const potential::cpu::PolynomialPotential V(0.1111111111111111, 70.710678118654741, 0.043920523057894158,
                                                0.007716049382716049, 34.25);

    for(const double phi : {0., 10., 50., 100., 150.})
    {
        for(const double T : {50., 80., 100.})
        {
            const std::string at = check::at(phi, T);
            const potential::TemperatureDerivatives d = V.T_derivatives(phi, T);
            /* steps of the central differences: truncation error (h/x)^2 ~ 1e-8 */
            const double h_phi = 1e-4 * std::fmax(phi, 1.), h_T = 1e-4 * T;
            /* the scale of the derivatives, for the cancellations in them */
            const double scale_phi = std::fabs(V.V(phi, T)) / std::fmax(phi, 1.), scale_T = std::fabs(d.V) / T;

            check::close("dV/dphi" + at, V.dV_dphi(phi, T),
                         check::central_difference([&](double x) { return (V.V(x, T)); }, phi, h_phi), 1e-7, scale_phi);
            check::that("T_derivatives().V = V" + at, d.V == V.V(phi, T));
            check::close("dV/dT" + at, d.dV_dT,
                         check::central_difference([&](double t) { return (V.V(phi, t)); }, T, h_T), 1e-7, scale_T);
            check::close("d2V/dT2" + at, d.d2V_dT2,
                         check::central_difference([&](double t) { return (V.T_derivatives(phi, t).dV_dT); }, T, h_T),
                         1e-7, scale_T / T);
            check::close("d3V/dT3" + at, d.d3V_dT3,
                         check::central_difference([&](double t) { return (V.T_derivatives(phi, t).d2V_dT2); }, T, h_T),
                         1e-7, scale_T / (T * T));
        }
        check::that("V_vacuum(phi) = V(phi, 0)" + check::at(phi, 0.), V.V_vacuum(phi) == V.V(phi, 0.));
    }

    /* the broken minimum below the critical temperature (T_n = 80 GeV): dV/dphi = 0, below the false vacuum */
    const double T = 80.;
    const auto minimum = V.broken_minimum(T);
    if(check::that("a broken minimum at T = 80", minimum.has_value()))
    {
        const double vt = *minimum;
        check::close("dV/dphi at the broken minimum", V.dV_dphi(vt, T), 0., 1e-12,
                     std::fabs(V.V(vt, T) - V.V(0., T)) / vt);
        check::that("the broken minimum below the false vacuum", V.V(vt, T) < V.V(0., T));
    }
    return (check::result());
}
