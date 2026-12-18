/*!
 * \file test_equation_of_state.cpp
 *
 * \brief The equation of state (thermodynamics/equation_of_state.hpp) with three potentials: pure radiation
 * (radiation.hpp) against its closed form (eps = 3 p, c_s^2 = 1/3); the conformal and the polynomial potentials,
 * the derivatives against central differences of the quantities they are the derivatives of and the identities
 * w = T s and deps/dT = T d^2p/dT^2; the conformal potential through potential::cpu::Potential, as the program has
 * it.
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

/*!
 * \brief The derivatives against central differences, and the generic identities, at a point.
 * \tparam Potential the class of the potential
 * \param name the potential, for the messages
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 */
template<class Potential>
void check_point(const std::string& name, const Potential& V, double phi, double T)
{
    using namespace thermodynamics;
    const std::string at = " (" + name + ")" + check::at(phi, T);
    /* step of the central differences: truncation error (h/T)^2 ~ 1e-8 */
    const double h = 1e-4 * T;
    /* the central difference in T of a quantity of the equation of state */
    const auto central = [&](double (*quantity)(const Potential&, double, double)) {
        return (check::central_difference([&](double t) { return (quantity(V, phi, t)); }, T, h));
    };
    /* the scale of the first derivatives, for the cancellations in them (the second: divided by T) */
    const double scale = (std::fabs(pressure(V, phi, T)) + std::fabs(energy_density(V, phi, T))) / T;

    check::close("dp/dT" + at, dpdT(V, phi, T), central(&pressure<Potential>), 1e-6, scale);
    check::close("d2p/dT2" + at, d2pdT2(V, phi, T), central(&dpdT<Potential>), 1e-6, scale / T);
    check::close("deps/dT" + at, depsdT(V, phi, T), central(&energy_density<Potential>), 1e-6, scale);
    check::close("d2eps/dT2" + at, d2epsdT2(V, phi, T), central(&depsdT<Potential>), 1e-6, scale / T);
    check::close("dw/dT" + at, dwdT(V, phi, T), central(&enthalpy_density<Potential>), 1e-6, scale);
    check::close("d2w/dT2" + at, d2wdT2(V, phi, T), central(&dwdT<Potential>), 1e-6, scale / T);
    check::close("w = T s" + at, enthalpy_density(V, phi, T), T * dpdT(V, phi, T), 1e-12, scale * T);
    check::close("deps/dT = T d2p/dT2" + at, depsdT(V, phi, T), T * d2pdT2(V, phi, T), 0.);
    check::that("p from V_T alone = p from the T derivatives" + at,
                pressure(V, phi, T) == pressure(V.T_derivatives(phi, T)));
}

}  /* namespace */

int main()
{
    using namespace thermodynamics;

    /* pure radiation: V_T = -a T^4, a = pi^2 g* / 90 */
    const double kPi = 3.14159265358979323846;
    const check::Radiation radiation{kPi * kPi / 90 * 106.75};
    const double a = radiation.a;
    for(const double T : {1., 100., 1140.})
    {
        const std::string at = " (radiation, T = " + std::to_string(T) + ")";
        const double T2 = T * T, T3 = T2 * T, T4 = T2 * T2;
        check::close("p" + at, pressure(radiation, 0., T), a * T4, 1e-15);
        check::close("eps" + at, energy_density(radiation, 0., T), 3 * a * T4, 1e-15);
        check::close("w" + at, enthalpy_density(radiation, 0., T), 4 * a * T4, 1e-15);
        check::close("dp/dT" + at, dpdT(radiation, 0., T), 4 * a * T3, 1e-15);
        check::close("d2p/dT2" + at, d2pdT2(radiation, 0., T), 12 * a * T2, 1e-15);
        check::close("deps/dT" + at, depsdT(radiation, 0., T), 12 * a * T3, 1e-15);
        check::close("d2eps/dT2" + at, d2epsdT2(radiation, 0., T), 36 * a * T2, 1e-15);
        check::close("dw/dT" + at, dwdT(radiation, 0., T), 16 * a * T3, 1e-15);
        check::close("d2w/dT2" + at, d2wdT2(radiation, 0., T), 48 * a * T2, 1e-15);
        check::close("eps = 3 p" + at, energy_density(radiation, 0., T), 3 * pressure(radiation, 0., T), 1e-15);
        check::close("c_s^2 = 1/3" + at, sound_speed_squared(radiation, 0., T), 1. / 3, 1e-15);
    }

    /* the conformal model at its production point (configs/conformal_BL.cfg) */
    const potential::cpu::ConformalPotential conformal(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    /* the same through the interface, as the program has it */
    const potential::cpu::Potential& any = conformal;
    for(const double T : {500., 1140., 2000.})
    {
        for(const double phi : {0., 1000., 3000.})
        {
            check_point("conformal", conformal, phi, T);
            check::that("the same through potential::cpu::Potential" + check::at(phi, T),
                        d2wdT2(any, phi, T) == d2wdT2(conformal, phi, T));
        }
        /* at phi = 0 the conformal plasma is radiation */
        check::close("c_s^2 = 1/3 (conformal)" + check::at(0., T), sound_speed_squared(conformal, 0., T), 1. / 3,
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
