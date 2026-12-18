/*!
 * \file test_conformal_potential.cpp
 *
 * \brief potential::cpu::ConformalPotential at the production point (configs/conformal_BL.cfg): dV/dphi against
 * central differences of V; with consistent_eos the temperature derivatives against V, without it the
 * documented difference (the radiation term without 1/(2 pi^2)); the vacuum energy.
 */
#include <cmath>

#include "check.hpp"
#include "potential/conformal/conformal_potential.hpp"

int main()
{
    const double kPi = 3.14159265358979323846;
    const double gBL = 0.3, nZp = 57, MBL = 10000, nb = 28, nf = 90;
    const potential::cpu::ConformalPotential consistent(gBL, nZp, MBL, nb, nf, THERMAL_FUNCTIONS_DATA_DIR, true);
    const potential::cpu::ConformalPotential cython(gBL, nZp, MBL, nb, nf, THERMAL_FUNCTIONS_DATA_DIR, false);

    for(const double phi : {0., 100., 1000., 3000.})
    {
        for(const double T : {500., 1140., 2000.})
        {
            const std::string at = check::at(phi, T);
            const potential::TemperatureDerivatives d = consistent.T_derivatives(phi, T);
            const double h_phi = 1e-4 * std::fmax(phi, 1.), h_T = 1e-4 * T;
            /* the scale of the derivatives, for the cancellations in them */
            const double scale_phi = std::fabs(consistent.V(phi, T)) / std::fmax(phi, 1.);
            const double scale_T = std::fabs(d.V) / T;

            /* V and dV/dphi are the same in both */
            check::that("V of both EoS" + at, consistent.V(phi, T) == cython.V(phi, T));
            check::that("dV/dphi of both EoS" + at, consistent.dV_dphi(phi, T) == cython.dV_dphi(phi, T));
            check::close("dV/dphi" + at, consistent.dV_dphi(phi, T),
                         check::central_difference([&](double x) { return (consistent.V(x, T)); }, phi, h_phi), 1e-6,
                         scale_phi);

            /* consistent_eos: the T derivatives of V */
            check::that("T_derivatives().V = V" + at, d.V == consistent.V(phi, T));
            check::close("dV/dT" + at, d.dV_dT,
                         check::central_difference([&](double t) { return (consistent.V(phi, t)); }, T, h_T), 1e-6,
                         scale_T);
            check::close("d2V/dT2" + at, d.d2V_dT2,
                         check::central_difference([&](double t) { return (consistent.T_derivatives(phi, t).dV_dT); },
                                                   T, h_T),
                         1e-6, scale_T / T);
            check::close("d3V/dT3" + at, d.d3V_dT3,
                         check::central_difference([&](double t) { return (consistent.T_derivatives(phi, t).d2V_dT2); },
                                                   T, h_T),
                         1e-6, scale_T / (T * T));

            /* the EoS of Cpotential.pyx: dV/dT with the radiation term without its 1/(2 pi^2) */
            const double radiation = 4 * T * T * T * (nb * std::pow(kPi, 4) / 45. + nf * 7 * std::pow(kPi, 4) / 360.);
            check::close("dV/dT of Cpotential.pyx" + at, cython.T_derivatives(phi, T).dV_dT,
                         d.dV_dT - radiation * (1 - 1 / (2 * kPi * kPi)), 1e-12, scale_T);
        }
    }

    /* the vacuum energy: at low T, V = V_vacuum less the radiation (J_b vanishes for M_Z' >> T) */
    for(const double phi : {1000., 3000.})
    {
        const double T = 1.;
        const double radiation = (nb * std::pow(kPi, 4) / 45. + nf * 7 * std::pow(kPi, 4) / 360.) / (2 * kPi * kPi);
        check::close("V_vacuum" + check::at(phi, T), consistent.V_vacuum(phi), consistent.V(phi, T) + radiation, 1e-9,
                     radiation);
    }
    return (check::result());
}
