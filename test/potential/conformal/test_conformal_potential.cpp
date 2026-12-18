/*!
 * \file test_conformal_potential.cpp
 *
 * \brief potential::cpu::ConformalPotential at the production point (configs/conformal_BL.cfg): its derivatives
 * against central differences of V, the radiation equation of state at phi = 0, the vacuum energy.
 */
#include <cmath>

#include "check.hpp"
#include "potential/conformal/conformal_potential.hpp"

int main()
{
    const double kPi = 3.14159265358979323846;
    const double gBL = 0.3, nZp = 57, MBL = 10000, nb = 28, nf = 90;
    const potential::cpu::ConformalPotential V(gBL, nZp, MBL, nb, nf, THERMAL_FUNCTIONS_DATA_DIR);

    for(const double phi : {0., 100., 1000., 3000.})
    {
        for(const double T : {500., 1140., 2000.})
        {
            const std::string at = check::at(phi, T);
            const potential::TemperatureDerivatives d = V.T_derivatives(phi, T);
            const double h_phi = 1e-4 * std::fmax(phi, 1.), h_T = 1e-4 * T;
            /* the scale of the derivatives, for the cancellations in them */
            const double scale_phi = std::fabs(V.V(phi, T)) / std::fmax(phi, 1.);
            const double scale_T = std::fabs(d.V) / T;

            check::close("dV/dphi" + at, V.dV_dphi(phi, T),
                         check::central_difference([&](double x) { return (V.V(x, T)); }, phi, h_phi), 1e-6,
                         scale_phi);
            check::that("T_derivatives().V = V" + at, d.V == V.V(phi, T));
            check::close("dV/dT" + at, d.dV_dT,
                         check::central_difference([&](double t) { return (V.V(phi, t)); }, T, h_T), 1e-6, scale_T);
            check::close("d2V/dT2" + at, d.d2V_dT2,
                         check::central_difference([&](double t) { return (V.T_derivatives(phi, t).dV_dT); }, T, h_T),
                         1e-6, scale_T / T);
            check::close("d3V/dT3" + at, d.d3V_dT3,
                         check::central_difference([&](double t) { return (V.T_derivatives(phi, t).d2V_dT2); }, T, h_T),
                         1e-6, scale_T / (T * T));
        }
    }

    /* at phi = 0 every species is massless: radiation, e = V - T dV/dT = 3 p = -3 V and c_s^2 = dp/de = 1/3 */
    for(const double T : {500., 1140., 2000.})
    {
        const potential::TemperatureDerivatives d = V.T_derivatives(0., T);
        const double pressure = -d.V, energy = d.V - T * d.dV_dT;
        check::close("e = 3 p" + check::at(0., T), energy, 3 * pressure, 1e-12);
        check::close("c_s^2 = 1/3" + check::at(0., T), d.dV_dT / (T * d.d2V_dT2), 1. / 3, 1e-12);
    }

    /* the vacuum energy: at low T, V = V_vacuum less the radiation (J_b vanishes for M_Z' >> T) */
    for(const double phi : {1000., 3000.})
    {
        const double T = 1.;
        const double radiation = (nb * std::pow(kPi, 4) / 45. + nf * 7 * std::pow(kPi, 4) / 360.) / (2 * kPi * kPi);
        check::close("V_vacuum" + check::at(phi, T), V.V_vacuum(phi), V.V(phi, T) + radiation, 1e-9, radiation);
    }
    return (check::result());
}
