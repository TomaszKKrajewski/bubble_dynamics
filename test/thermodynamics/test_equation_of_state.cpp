/*!
 * \file test_equation_of_state.cpp
 *
 * \brief thermodynamics::equation_of_state: pure radiation V_T = -a T^4 against its closed form (eps = 3 p,
 * c_s^2 = 1/3); for the conformal and the polynomial potentials the derivatives against central differences
 * of the fields they are the derivatives of, and the identities w = T s and deps/dT = T d^2p/dT^2.
 */
#include <cmath>
#include <string>

#include "check.hpp"
#include "potential/conformal/conformal_potential.hpp"
#include "potential/polynomial/polynomial_potential.hpp"
#include "thermodynamics/equation_of_state.hpp"

namespace
{

using thermodynamics::EquationOfState;

/*!
 * \brief The derivatives of the equation of state against central differences, and the generic identities,
 * at a point of a potential.
 * \param name the potential, for the messages
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 */
void check_point(const std::string& name, const potential::cpu::Potential& V, double phi, double T)
{
    const auto eos_at = [&](double t) { return (thermodynamics::equation_of_state(V.T_derivatives(phi, t), t)); };
    const EquationOfState eos = eos_at(T);
    const std::string at = " (" + name + ")" + check::at(phi, T);
    /* step of the central differences: truncation error (h/T)^2 ~ 1e-8 */
    const double h = 1e-4 * T;
    const auto central = [&](double EquationOfState::*field) {
        return (check::central_difference([&](double t) { return (eos_at(t).*field); }, T, h));
    };
    /* the scale of the first derivatives, for the cancellations in them (the second: divided by T) */
    const double scale = (std::fabs(eos.p) + std::fabs(eos.eps)) / T;

    check::close("dp/dT" + at, eos.dpdT, central(&EquationOfState::p), 1e-6, scale);
    check::close("d2p/dT2" + at, eos.d2pdT2, central(&EquationOfState::dpdT), 1e-6, scale / T);
    check::close("deps/dT" + at, eos.depsdT, central(&EquationOfState::eps), 1e-6, scale);
    check::close("d2eps/dT2" + at, eos.d2epsdT2, central(&EquationOfState::depsdT), 1e-6, scale / T);
    check::close("dw/dT" + at, eos.dwdT, central(&EquationOfState::w), 1e-6, scale);
    check::close("d2w/dT2" + at, eos.d2wdT2, central(&EquationOfState::dwdT), 1e-6, scale / T);
    check::close("w = T s" + at, eos.w, T * eos.dpdT, 1e-12, scale * T);
    check::close("deps/dT = T d2p/dT2" + at, eos.depsdT, T * eos.d2pdT2, 0.);
}

}  /* namespace */

int main()
{
    /* pure radiation: V_T = -a T^4, a = pi^2 g* / 90 */
    const double kPi = 3.14159265358979323846;
    const double a = kPi * kPi / 90 * 106.75;
    for(const double T : {1., 100., 1140.})
    {
        const std::string at = " (radiation, T = " + std::to_string(T) + ")";
        const double T2 = T * T, T3 = T2 * T, T4 = T2 * T2;
        const EquationOfState eos = thermodynamics::equation_of_state(
            potential::TemperatureDerivatives{-a * T4, -4 * a * T3, -12 * a * T2, -24 * a * T}, T);
        check::close("p" + at, eos.p, a * T4, 1e-15);
        check::close("eps" + at, eos.eps, 3 * a * T4, 1e-15);
        check::close("w" + at, eos.w, 4 * a * T4, 1e-15);
        check::close("dp/dT" + at, eos.dpdT, 4 * a * T3, 1e-15);
        check::close("d2p/dT2" + at, eos.d2pdT2, 12 * a * T2, 1e-15);
        check::close("deps/dT" + at, eos.depsdT, 12 * a * T3, 1e-15);
        check::close("d2eps/dT2" + at, eos.d2epsdT2, 36 * a * T2, 1e-15);
        check::close("dw/dT" + at, eos.dwdT, 16 * a * T3, 1e-15);
        check::close("d2w/dT2" + at, eos.d2wdT2, 48 * a * T2, 1e-15);
        check::close("eps = 3 p" + at, eos.eps, 3 * eos.p, 1e-15);
        check::close("c_s^2 = 1/3" + at, thermodynamics::sound_speed_squared(eos), 1. / 3, 1e-15);
    }

    /* the conformal model at its production point (configs/conformal_BL.cfg) */
    const potential::cpu::ConformalPotential conformal(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    for(const double T : {500., 1140., 2000.})
    {
        for(const double phi : {0., 1000., 3000.})
        {
            check_point("conformal", conformal, phi, T);
        }
        /* at phi = 0 the conformal plasma is radiation */
        const EquationOfState eos = thermodynamics::equation_of_state(conformal.T_derivatives(0., T), T);
        check::close("c_s^2 = 1/3 (conformal)" + check::at(0., T), thermodynamics::sound_speed_squared(eos), 1. / 3,
                     1e-12);
    }

    /* the polynomial benchmark M2 (configs/polynomial_M2.cfg) */
    const potential::cpu::PolynomialPotential polynomial(0.1111111111111111, 70.710678118654741, 0.043920523057894158,
                                                         0.007716049382716049, 34.25);
    for(const double T : {50., 80., 100.})
    {
        for(const double phi : {0., 50., 150.})
        {
            check_point("polynomial", polynomial, phi, T);
        }
    }
    return (check::result());
}
