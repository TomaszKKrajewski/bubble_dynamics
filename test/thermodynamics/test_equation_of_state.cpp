/*!
 * \file test_equation_of_state.cpp
 *
 * \brief thermodynamics::EquationOfState with three potentials: pure radiation (radiation.hpp) against its
 * closed form (eps = 3 p, c_s^2 = 1/3); the conformal and the polynomial potentials, the derivatives against
 * central differences of the quantities they are the derivatives of and the identities w = T s and
 * deps/dT = T d^2p/dT^2; the conformal potential through potential::cpu::Potential, as the program has it.
 */
#include <cmath>
#include <string>

#include "check.hpp"
#include "potential/conformal/conformal_potential.hpp"
#include "potential/polynomial/polynomial_potential.hpp"
#include "radiation.hpp"
#include "thermodynamics/equation_of_state.hpp"

namespace
{

using thermodynamics::EquationOfState;
using thermodynamics::Quantities;

/*!
 * \brief The derivatives against central differences, and the generic identities, at a point.
 * \tparam Potential the class of the potential
 * \param name the potential, for the messages
 * \param eos the equation of state of the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 */
template<class Potential>
void check_point(const std::string& name, const EquationOfState<Potential>& eos, double phi, double T)
{
    const Quantities q = eos(phi, T);
    const std::string at = " (" + name + ")" + check::at(phi, T);
    /* step of the central differences: truncation error (h/T)^2 ~ 1e-8 */
    const double h = 1e-4 * T;
    const auto central = [&](double Quantities::*quantity) {
        return (check::central_difference([&](double t) { return (eos(phi, t).*quantity); }, T, h));
    };
    /* the scale of the first derivatives, for the cancellations in them (the second: divided by T) */
    const double scale = (std::fabs(q.p) + std::fabs(q.eps)) / T;

    check::close("dp/dT" + at, q.dpdT, central(&Quantities::p), 1e-6, scale);
    check::close("d2p/dT2" + at, q.d2pdT2, central(&Quantities::dpdT), 1e-6, scale / T);
    check::close("deps/dT" + at, q.depsdT, central(&Quantities::eps), 1e-6, scale);
    check::close("d2eps/dT2" + at, q.d2epsdT2, central(&Quantities::depsdT), 1e-6, scale / T);
    check::close("dw/dT" + at, q.dwdT, central(&Quantities::w), 1e-6, scale);
    check::close("d2w/dT2" + at, q.d2wdT2, central(&Quantities::dwdT), 1e-6, scale / T);
    check::close("w = T s" + at, q.w, T * q.dpdT, 1e-12, scale * T);
    check::close("deps/dT = T d2p/dT2" + at, q.depsdT, T * q.d2pdT2, 0.);
    check::that("pressure(phi, T) = the quantities' p" + at, eos.pressure(phi, T) == q.p);
}

}  /* namespace */

int main()
{
    /* pure radiation: V_T = -a T^4, a = pi^2 g* / 90 */
    const double kPi = 3.14159265358979323846;
    const check::Radiation radiation{kPi * kPi / 90 * 106.75};
    const EquationOfState<check::Radiation> radiation_eos(radiation);
    const double a = radiation.a;
    for(const double T : {1., 100., 1140.})
    {
        const std::string at = " (radiation, T = " + std::to_string(T) + ")";
        const double T2 = T * T, T3 = T2 * T, T4 = T2 * T2;
        const Quantities q = radiation_eos(0., T);
        check::close("p" + at, q.p, a * T4, 1e-15);
        check::close("eps" + at, q.eps, 3 * a * T4, 1e-15);
        check::close("w" + at, q.w, 4 * a * T4, 1e-15);
        check::close("dp/dT" + at, q.dpdT, 4 * a * T3, 1e-15);
        check::close("d2p/dT2" + at, q.d2pdT2, 12 * a * T2, 1e-15);
        check::close("deps/dT" + at, q.depsdT, 12 * a * T3, 1e-15);
        check::close("d2eps/dT2" + at, q.d2epsdT2, 36 * a * T2, 1e-15);
        check::close("dw/dT" + at, q.dwdT, 16 * a * T3, 1e-15);
        check::close("d2w/dT2" + at, q.d2wdT2, 48 * a * T2, 1e-15);
        check::close("eps = 3 p" + at, q.eps, 3 * q.p, 1e-15);
        check::close("c_s^2 = 1/3" + at, radiation_eos.sound_speed_squared(0., T), 1. / 3, 1e-15);
        check::that("pressure = p" + at, radiation_eos.pressure(0., T) == q.p);
    }

    /* the conformal model at its production point (configs/conformal_BL.cfg) */
    const potential::cpu::ConformalPotential conformal(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    const EquationOfState<potential::cpu::ConformalPotential> conformal_eos(conformal);
    /* the same through the interface, as the program has it */
    const potential::cpu::Potential& any = conformal;
    const EquationOfState<potential::cpu::Potential> any_eos(any);
    for(const double T : {500., 1140., 2000.})
    {
        for(const double phi : {0., 1000., 3000.})
        {
            check_point("conformal", conformal_eos, phi, T);
            check::that("the same through potential::cpu::Potential" + check::at(phi, T),
                        any_eos(phi, T).d2wdT2 == conformal_eos(phi, T).d2wdT2);
        }
        /* at phi = 0 the conformal plasma is radiation */
        check::close("c_s^2 = 1/3 (conformal)" + check::at(0., T), conformal_eos.sound_speed_squared(0., T), 1. / 3,
                     1e-12);
    }

    /* the polynomial benchmark M2 (configs/polynomial_M2.cfg) */
    const potential::cpu::PolynomialPotential polynomial(0.1111111111111111, 70.710678118654741, 0.043920523057894158,
                                                         0.007716049382716049, 34.25);
    const EquationOfState<potential::cpu::PolynomialPotential> polynomial_eos(polynomial);
    for(const double T : {50., 80., 100.})
    {
        for(const double phi : {0., 50., 150.})
        {
            check_point("polynomial", polynomial_eos, phi, T);
        }
    }
    return (check::result());
}
