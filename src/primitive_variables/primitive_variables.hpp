/*!
 * \file primitive_variables.hpp
 *
 * \brief The conserved and the primitive variables of the plasma at the nodes, primitive_variables::Conserved and
 * primitive_variables::Primitives, and the conversion on the CPU (OpenMP), which throws
 * primitive_variables::ConversionError with
 * the report of the first node where it fails (the variables and the conversion of one node: variables.hpp,
 * conserved_to_primitive.hpp).
 */
#ifndef PRIMITIVE_VARIABLES_PRIMITIVE_VARIABLES_HPP_
#define PRIMITIVE_VARIABLES_PRIMITIVE_VARIABLES_HPP_

#include <stdexcept>
#include <vector>

#include "potential/potential.hpp"
#include "primitive_variables/conserved_to_primitive.hpp"

namespace primitive_variables
{

/*! The conserved variables at the nodes */
struct Conserved
{
    std::vector<double> tau;  /*!< the energy density tau = w gamma^2 - p */
    std::vector<double> Z;    /*!< the momentum density Z = w gamma^2 v */
};

/*! The primitive variables at the nodes */
struct Primitives
{
    std::vector<double> T;  /*!< the temperature (GeV) */
    std::vector<double> P;  /*!< the pressure */
    std::vector<double> v;  /*!< the velocity of the plasma */
};

/*! The conversion of a node that failed: which node, and the report of its conversion */
class ConversionError : public std::runtime_error
{
public:
    /*!
     * \brief The error of a node.
     * \param node the node
     * \param report the report of its conversion
     */
    ConversionError(int node, const ConversionReport& report);

    /*!
     * \brief The node.
     * \return its index
     */
    int node() const
    {
        return (node_);
    }

    /*!
     * \brief How the conversion of the node went.
     * \return the report of its conversion
     */
    const ConversionReport& report() const
    {
        return (report_);
    }

private:
    int node_;                 /*!< the node */
    ConversionReport report_;  /*!< the report of its conversion */
};

/*!
 * \brief The primitive variables at the nodes 0..N-1 from the conserved ones, in parallel (OpenMP).
 * \param V the potential
 * \param u the conserved variables of the nodes
 * \param phi the field (GeV)
 * \param x on entry: the temperatures to start from (x.T); on return the primitive variables of the nodes
 * \param N the number of nodes
 * \throw ConversionError for the first node where the conversion fails, with its report (after all nodes were
 * converted; the nodes that failed keep their values of x)
 */
void from_conserved(const potential::cpu::Potential& V, const Conserved& u, const std::vector<double>& phi,
                    Primitives& x, int N);

}  /* namespace primitive_variables */

#endif /* PRIMITIVE_VARIABLES_PRIMITIVE_VARIABLES_HPP_ */
