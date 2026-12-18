/*!
 * \file primitive_variables.cpp
 *
 * \brief primitive_variables::ConversionError and the conversion of all nodes on the CPU (primitive_variables.hpp).
 */
#include "primitive_variables/primitive_variables.hpp"

#include <algorithm>
#include <cstdio>
#include <string>

#include "thermodynamics/equation_of_state.hpp"

namespace primitive_variables
{

namespace
{

/*!
 * \brief The message of a conversion that failed.
 * \param node the node
 * \param status why the conversion failed
 * \param tau the node's tau
 * \param Z the node's Z
 * \param phi the node's field (GeV)
 * \param T the temperature the conversion started from (GeV)
 * \return the message
 */
std::string message(int node, Status status, double tau, double Z, double phi, double T)
{
    char text[320];
    std::snprintf(text, sizeof text,
                  "conversion to primitive variables failed at node %d: %s (tau = %.17g, Z = %.17g, phi = %.17g, "
                  "starting from T = %.17g)",
                  node, reason(status), tau, Z, phi, T);
    return (text);
}

}  /* namespace */

ConversionError::ConversionError(int node, Status status, double tau, double Z, double phi, double T)
    : std::runtime_error(message(node, status, tau, Z, phi, T)), node_(node), status_(status)
{
}

void from_conserved(const potential::cpu::Potential& V, const std::vector<double>& tau, const std::vector<double>& Z,
                    const std::vector<double>& phi, Primitives& x, int N)
{
    const thermodynamics::EquationOfState<potential::cpu::Potential> eos(V);
    /* an exception cannot leave an OpenMP loop: the loop finds the first node that fails */
    int first_failure = N;
#pragma omp parallel for schedule(dynamic, 128) if(N > 2048) reduction(min : first_failure)
    for(int j = 0; j < N; ++j)
    {
        PrimitiveVariables y{x.T[j], x.P[j], x.v[j]};
        if(from_conserved(eos, tau[j], Z[j], phi[j], y) == Status::converged)
        {
            x.T[j] = y.T;
            x.P[j] = y.p;
            x.v[j] = y.v;
        }
        else
        {
            first_failure = std::min(first_failure, j);
        }
    }
    if(first_failure < N)
    {
        /* that node again, for why it failed: it kept the temperature it started from */
        const int j = first_failure;
        PrimitiveVariables y{x.T[j], x.P[j], x.v[j]};
        throw ConversionError(j, from_conserved(eos, tau[j], Z[j], phi[j], y), tau[j], Z[j], phi[j], x.T[j]);
    }
}

}  /* namespace primitive_variables */
