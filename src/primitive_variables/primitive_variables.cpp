/*!
 * \file primitive_variables.cpp
 *
 * \brief primitive_variables::ConversionError and the conversion of all nodes on the CPU (primitive_variables.hpp).
 */
#include "primitive_variables/primitive_variables.hpp"

#include <algorithm>
#include <string>

namespace primitive_variables
{

ConversionError::ConversionError(int node, const ConversionReport& report)
    : std::runtime_error("conversion to primitive variables failed at node " + std::to_string(node) + ": " +
                         report.message()),
      node_(node), report_(report)
{
}

void from_conserved(const potential::cpu::Potential& V, const std::vector<double>& tau, const std::vector<double>& Z,
                    const std::vector<double>& phi, Primitives& x, int N)
{
    const ConservedToPrimitive<potential::cpu::Potential> to_primitive(V);
    /* an exception cannot leave an OpenMP loop: the loop finds the first node that fails */
    int first_failure = N;
#pragma omp parallel for schedule(dynamic, 128) if(N > 2048) reduction(min : first_failure)
    for(int j = 0; j < N; ++j)
    {
        PrimitiveVariables y{x.T[j], x.v[j], x.P[j]};
        ConversionReport report;
        to_primitive(y, ConservedVariables{tau[j], Z[j]}, phi[j], report);
        if(!report.failed())
        {
            x.T[j] = y.T;
            x.v[j] = y.v;
            x.P[j] = y.p;
        }
        else
        {
            first_failure = std::min(first_failure, j);
        }
    }
    if(first_failure < N)
    {
        /* that node again, for its report: it kept the temperature it started from */
        const int j = first_failure;
        PrimitiveVariables y{x.T[j], x.v[j], x.P[j]};
        ConversionReport report;
        to_primitive(y, ConservedVariables{tau[j], Z[j]}, phi[j], report);
        throw ConversionError(j, report);
    }
}

}  /* namespace primitive_variables */
