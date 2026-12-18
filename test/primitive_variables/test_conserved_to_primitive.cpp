/*!
 * \file test_conserved_to_primitive.cpp
 *
 * \brief primitive_variables::ConservedToPrimitive: (T, v) -> (tau, Z) (primitive_variables::conserved) -> (T, v)
 * for pure radiation, the conformal and the polynomial potentials; its failures (a vanishing derivative, no
 * convergence, no physical solution) and their reports; the conversion of all nodes, which throws
 * primitive_variables::ConversionError for the first node that fails.
 */
#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include "check.hpp"
#include "potential/conformal/conformal_potential.hpp"
#include "potential/polynomial/polynomial_potential.hpp"
#include "primitive_variables/conserved_to_primitive.hpp"
#include "primitive_variables/primitive_variables.hpp"
#include "primitive_variables/variables.hpp"
#include "thermodynamics/radiation.hpp"

namespace
{

using primitive_variables::ConservedToPrimitive;
using primitive_variables::ConservedVariables;
using primitive_variables::ConversionReport;
using primitive_variables::PrimitiveVariables;
using primitive_variables::Status;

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

/*!
 * \brief The conversion of the conserved variables of (T, v) back to T, v, from below and from above.
 * \tparam Potential the class of the potential
 * \param name the potential, for the messages
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \param v the velocity
 */
template<class Potential>
void check_round_trip(const std::string& name, const Potential& V, double phi, double T, double v)
{
    const ConservedToPrimitive<Potential> to_primitive(V);
    const ConservedVariables u = primitive_variables::conserved(V, phi, T, v);
    for(const double start : {0.7 * T, 1.4 * T})
    {
        const std::string at = " (" + name + ", v = " + std::to_string(v) + ", from T = " + std::to_string(start) +
                               ")" + check::at(phi, T);
        PrimitiveVariables x{start, 0., 0.};
        ConversionReport report;
        to_primitive(x, u, phi, report);
        if(check::that("converged" + at, !report.failed()))
        {
            check::close("T" + at, x.T, T, 1e-12);
            check::close("v" + at, x.v, v, 1e-12, 1e-12);
            check::that("p = p(phi, T)" + at, x.p == thermodynamics::pressure(V, phi, x.T));
            check::that("iterations" + at, report.iterations > 0 && report.iterations < 20);
        }
    }
}

/*!
 * \brief A failed conversion: its report, and the primitive variables left as they were.
 * \tparam Potential the class of the potential
 * \param what the case, for the messages
 * \param to_primitive the conversion
 * \param u the conserved variables
 * \param phi the field (GeV)
 * \param expected the status, or Status::converged for any failure
 */
template<class Potential>
void check_failure(const std::string& what, const ConservedToPrimitive<Potential>& to_primitive,
                   const ConservedVariables& u, double phi, Status expected)
{
    PrimitiveVariables x{100., 0.5, 1.};
    ConversionReport report;
    to_primitive(x, u, phi, report);
    check::that(what + ": failed", report.failed());
    if(expected != Status::converged)
    {
        check::that(what + ": " + primitive_variables::reason(expected), report.status == expected);
    }
    check::that(what + ": unchanged", x.T == 100. && x.v == 0.5 && x.p == 1.);
    /* the report keeps what was converted (NaN is not equal to itself) */
    check::that(what + ": the report's tau", report.u.tau == u.tau || (std::isnan(report.u.tau) && std::isnan(u.tau)));
    check::that(what + ": the report's Z, phi and T", report.u.Z == u.Z && report.phi == phi && report.T_start == 100.);
    check::that(what + ": the message", report.message().find(primitive_variables::reason(report.status)) == 0);
}

}  /* namespace */

int main()
{
    const double kPi = 3.14159265358979323846;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    /* pure radiation */
    const check::Radiation radiation{kPi * kPi / 90 * 106.75};
    for(const double T : {1., 100., 1140.})
    {
        for(const double v : {0., 0.3, -0.9})
        {
            check_round_trip("radiation", radiation, 0., T, v);
        }
    }

    /* the conformal model at its production point (configs/conformal_BL.cfg) */
    const potential::cpu::ConformalPotential conformal(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    for(const double T : {500., 1140., 2000.})
    {
        for(const double phi : {0., 1000., 3000.})
        {
            for(const double v : {0., 0.5, -0.95})
            {
                check_round_trip("conformal", conformal, phi, T, v);
            }
        }
    }

    /* the polynomial benchmark M2 (configs/polynomial_M2.cfg) */
    const potential::cpu::PolynomialPotential polynomial(0.1111111111111111, 70.710678118654741, 0.043920523057894158,
                                                         0.007716049382716049, 34.25);
    for(const double T : {50., 80., 100.})
    {
        for(const double phi : {0., 50., 150.})
        {
            for(const double v : {0., 0.5})
            {
                check_round_trip("polynomial", polynomial, phi, T, v);
            }
        }
    }

    /* the failures */
    const Vacuum vacuum{1.};
    const ConservedToPrimitive<Vacuum> vacuum_to_primitive(vacuum);
    const ConservedToPrimitive<check::Radiation> radiation_to_primitive(radiation);
    check_failure("V_T independent of T", vacuum_to_primitive, ConservedVariables{3., 1.}, 0.,
                  Status::vanishing_derivative);
    check_failure("tau not a number", radiation_to_primitive, ConservedVariables{nan, 0.}, 0.,
                  Status::no_convergence);
    check_failure("|Z| > tau, no physical state", radiation_to_primitive, ConservedVariables{1., 2.}, 0.,
                  Status::converged);
    /* the most iterations: one is not enough from twice the temperature */
    const ConservedToPrimitive<check::Radiation> one_iteration(radiation, 1);
    check_failure("one iteration", one_iteration, primitive_variables::conserved(radiation, 0., 50., 0.3), 0.,
                  Status::no_convergence);

    /* all nodes, as the time step converts them: nodes 2 and 4 fail, the error names node 2 */
    const int N = 6;
    std::vector<double> phi(N), T(N);
    primitive_variables::Conserved u{std::vector<double>(N), std::vector<double>(N)};
    primitive_variables::Primitives x{std::vector<double>(N, 1000.), std::vector<double>(N, 0.),
                                      std::vector<double>(N, 0.)};
    for(int j = 0; j < N; ++j)
    {
        phi[j] = 500. * j;
        T[j] = 1000. + 100. * j;
        const ConservedVariables node = primitive_variables::conserved(conformal, phi[j], T[j], 0.1 * j);
        u.tau[j] = node.tau;
        u.Z[j] = node.Z;
    }
    primitive_variables::from_conserved(conformal, u, phi, x, N);
    for(int j = 0; j < N; ++j)
    {
        check::close("T of node " + std::to_string(j), x.T[j], T[j], 1e-12);
    }
    u.tau[2] = nan;
    u.tau[4] = nan;
    x.T.assign(N, 1000.);
    bool thrown = false;
    try
    {
        primitive_variables::from_conserved(conformal, u, phi, x, N);
    }
    catch(const primitive_variables::ConversionError& e)
    {
        thrown = true;
        check::that("the error names node 2", e.node() == 2);
        check::that("the error: no convergence", e.report().status == Status::no_convergence);
        check::that("the error: all iterations", e.report().iterations == primitive_variables::kMaxIterations);
        check::that("the message names node 2", std::string(e.what()).find("node 2:") != std::string::npos);
    }
    check::that("ConversionError thrown", thrown);
    for(const int j : {0, 1, 3, 5})
    {
        check::close("T of node " + std::to_string(j) + " with nodes 2 and 4 failing", x.T[j], T[j], 1e-12);
    }
    return (check::result());
}
