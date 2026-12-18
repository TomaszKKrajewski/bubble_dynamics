/*!
 * \file test_from_conserved.cpp
 *
 * \brief primitive_variables::from_conserved: (T, v) -> (tau, Z) -> (T, v) for pure radiation, the conformal and
 * the polynomial potentials; its failures (a vanishing derivative, no convergence, no physical solution); the
 * conversion of all nodes, which throws primitive_variables::ConversionError for the first node that fails.
 */
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "check.hpp"
#include "potential/conformal/conformal_potential.hpp"
#include "potential/polynomial/polynomial_potential.hpp"
#include "primitive_variables/from_conserved.hpp"
#include "primitive_variables/primitive_variables.hpp"
#include "thermodynamics/radiation.hpp"

namespace
{

using primitive_variables::PrimitiveVariables;
using primitive_variables::Status;
using thermodynamics::EquationOfState;

/*! V_T = c at every temperature: dp/dT = dw/dT = 0, so the derivative of the equation for T vanishes */
struct Vacuum
{
    double c;  /*!< V_T */

    /*!
     * \brief The potential.
     * \param phi the field (GeV), on which it does not depend
     * \param T the temperature (GeV), on which it does not depend
     * \return V_T = c
     */
    double VT([[maybe_unused]] double phi, [[maybe_unused]] double T) const
    {
        return (c);
    }

    /*!
     * \brief The potential and its first three temperature derivatives.
     * \param phi the field (GeV), on which they do not depend
     * \param T the temperature (GeV), on which they do not depend
     * \return c, 0, 0, 0
     */
    potential::TemperatureDerivatives T_derivatives([[maybe_unused]] double phi, [[maybe_unused]] double T) const
    {
        return (potential::TemperatureDerivatives{c, 0., 0., 0.});
    }
};

/*! The conserved densities of a node */
struct Conserved
{
    double tau;  /*!< w gamma^2 - p */
    double Z;    /*!< w gamma^2 v */
};

/*!
 * \brief The conserved densities of the plasma at a temperature and a velocity.
 * \tparam Potential the class of the potential
 * \param eos the equation of state
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \param v the velocity
 * \return tau and Z
 */
template<class Potential>
Conserved conserved(const EquationOfState<Potential>& eos, double phi, double T, double v)
{
    const thermodynamics::Quantities q = eos(phi, T);
    const double gamma2 = 1 / (1 - v * v);
    return (Conserved{q.w * gamma2 - q.p, q.w * gamma2 * v});
}

/*!
 * \brief The conversion of the conserved densities of (T, v) back to T, v, from below and from above.
 * \tparam Potential the class of the potential
 * \param name the potential, for the messages
 * \param eos the equation of state
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \param v the velocity
 */
template<class Potential>
void check_round_trip(const std::string& name, const EquationOfState<Potential>& eos, double phi, double T, double v)
{
    const Conserved u = conserved(eos, phi, T, v);
    for(const double start : {0.7 * T, 1.4 * T})
    {
        const std::string at = " (" + name + ", v = " + std::to_string(v) + ", from T = " + std::to_string(start) +
                               ")" + check::at(phi, T);
        PrimitiveVariables x{start, 0., 0.};
        if(check::that("converged" + at, primitive_variables::from_conserved(eos, u.tau, u.Z, phi, x) ==
                                             Status::converged))
        {
            check::close("T" + at, x.T, T, 1e-12);
            check::close("v" + at, x.v, v, 1e-12, 1e-12);
            check::that("p = p(phi, T)" + at, x.p == eos.pressure(phi, x.T));
        }
    }
}

/*!
 * \brief A failed conversion: its status, and the primitive variables left as they were.
 * \tparam Potential the class of the potential
 * \param what the case, for the messages
 * \param eos the equation of state
 * \param u the conserved densities
 * \param phi the field (GeV)
 * \param expected the status, or Status::converged for any failure
 */
template<class Potential>
void check_failure(const std::string& what, const EquationOfState<Potential>& eos, const Conserved& u, double phi,
                   Status expected)
{
    PrimitiveVariables x{100., 1., 0.5};
    const Status status = primitive_variables::from_conserved(eos, u.tau, u.Z, phi, x);
    if(expected == Status::converged)
    {
        check::that(what + ": not converged", status != Status::converged);
    }
    else
    {
        check::that(what + ": " + primitive_variables::reason(expected), status == expected);
    }
    check::that(what + ": unchanged", x.T == 100. && x.p == 1. && x.v == 0.5);
}

}  /* namespace */

int main()
{
    const double kPi = 3.14159265358979323846;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    /* pure radiation */
    const check::Radiation radiation{kPi * kPi / 90 * 106.75};
    const EquationOfState<check::Radiation> radiation_eos(radiation);
    for(const double T : {1., 100., 1140.})
    {
        for(const double v : {0., 0.3, -0.9})
        {
            check_round_trip("radiation", radiation_eos, 0., T, v);
        }
    }

    /* the conformal model at its production point (configs/conformal_BL.cfg) */
    const potential::cpu::ConformalPotential conformal(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    const EquationOfState<potential::cpu::ConformalPotential> conformal_eos(conformal);
    for(const double T : {500., 1140., 2000.})
    {
        for(const double phi : {0., 1000., 3000.})
        {
            for(const double v : {0., 0.5, -0.95})
            {
                check_round_trip("conformal", conformal_eos, phi, T, v);
            }
        }
    }

    /* the polynomial benchmark M2 (configs/polynomial_M2.cfg) */
    const potential::cpu::PolynomialPotential polynomial(0.1111111111111111, 70.710678118654741, 0.043920523057894158,
                                                         0.007716049382716049, 34.25);
    const EquationOfState<potential::cpu::PolynomialPotential> polynomial_eos(polynomial);
    for(const double T : {50., 80., 100.})
    {
        for(const double phi : {0., 50., 150.})
        {
            for(const double v : {0., 0.5})
            {
                check_round_trip("polynomial", polynomial_eos, phi, T, v);
            }
        }
    }

    /* the failures */
    const Vacuum vacuum{1.};
    const EquationOfState<Vacuum> vacuum_eos(vacuum);
    check_failure("V_T independent of T", vacuum_eos, Conserved{3., 1.}, 0., Status::vanishing_derivative);
    check_failure("tau not a number", radiation_eos, Conserved{nan, 0.}, 0., Status::no_convergence);
    check_failure("|Z| > tau, no physical state", radiation_eos, Conserved{1., 2.}, 0., Status::converged);

    /* all nodes, as the time step converts them: nodes 2 and 4 fail, the error names node 2 */
    const int N = 6;
    std::vector<double> tau(N), Z(N), phi(N), T(N);
    primitive_variables::Primitives x{std::vector<double>(N, 1000.), std::vector<double>(N, 0.),
                                      std::vector<double>(N, 0.)};
    for(int j = 0; j < N; ++j)
    {
        phi[j] = 500. * j;
        T[j] = 1000. + 100. * j;
        const Conserved u = conserved(conformal_eos, phi[j], T[j], 0.1 * j);
        tau[j] = u.tau;
        Z[j] = u.Z;
    }
    primitive_variables::from_conserved(conformal, tau, Z, phi, x, N);
    for(int j = 0; j < N; ++j)
    {
        check::close("T of node " + std::to_string(j), x.T[j], T[j], 1e-12);
    }
    tau[2] = nan;
    tau[4] = nan;
    x.T.assign(N, 1000.);
    bool thrown = false;
    try
    {
        primitive_variables::from_conserved(conformal, tau, Z, phi, x, N);
    }
    catch(const primitive_variables::ConversionError& e)
    {
        thrown = true;
        check::that("the error names node 2", e.node() == 2);
        check::that("the error: no convergence", e.status() == Status::no_convergence);
        check::that("the message names node 2", std::string(e.what()).find("node 2:") != std::string::npos);
    }
    check::that("ConversionError thrown", thrown);
    for(const int j : {0, 1, 3, 5})
    {
        check::close("T of node " + std::to_string(j) + " with nodes 2 and 4 failing", x.T[j], T[j], 1e-12);
    }
    return (check::result());
}
