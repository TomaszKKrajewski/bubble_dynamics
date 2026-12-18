/*!
 * \file primitive_variables.hpp
 *
 * \brief The primitive variables of the plasma at the nodes, primitive_variables::Primitives, and their
 * conversion from the conserved ones on the CPU (OpenMP), which throws primitive_variables::ConversionError
 * where it fails (the conversion of one node: conserved_to_primitive.hpp).
 */
#ifndef PRIMITIVE_VARIABLES_PRIMITIVE_VARIABLES_HPP_
#define PRIMITIVE_VARIABLES_PRIMITIVE_VARIABLES_HPP_

#include <stdexcept>
#include <vector>

#include "potential/potential.hpp"
#include "primitive_variables/conserved_to_primitive.hpp"

namespace primitive_variables
{

/*! The primitive variables at the nodes */
struct Primitives
{
    std::vector<double> T;  /*!< the temperature (GeV) */
    std::vector<double> P;  /*!< the pressure */
    std::vector<double> v;  /*!< the velocity of the plasma */
};

/*! The conversion of a node that failed: which node, why, and from what */
class ConversionError : public std::runtime_error
{
public:
    /*!
     * \brief The error of a node.
     * \param node the node
     * \param status why the conversion failed
     * \param tau the node's tau
     * \param Z the node's Z
     * \param phi the node's field (GeV)
     * \param T the temperature the conversion started from (GeV)
     */
    ConversionError(int node, Status status, double tau, double Z, double phi, double T);

    /*!
     * \brief The node.
     * \return its index
     */
    int node() const
    {
        return (node_);
    }

    /*!
     * \brief Why the conversion failed.
     * \return the status of the conversion
     */
    Status status() const
    {
        return (status_);
    }

private:
    int node_;       /*!< the node */
    Status status_;  /*!< why the conversion failed */
};

/*!
 * \brief The primitive variables at the nodes 0..N-1 from the conserved ones, in parallel (OpenMP).
 * \param V the potential
 * \param tau the energy densities tau = w gamma^2 - p
 * \param Z the momentum densities Z = w gamma^2 v
 * \param phi the field (GeV)
 * \param x on entry: the temperatures to start from (x.T); on return the primitive variables of the nodes
 * \param N the number of nodes
 * \throw ConversionError for the first node where the conversion fails (after all nodes were converted; the
 * nodes that failed keep their values of x)
 */
void from_conserved(const potential::cpu::Potential& V, const std::vector<double>& tau, const std::vector<double>& Z,
                    const std::vector<double>& phi, Primitives& x, int N);

}  /* namespace primitive_variables */

#endif /* PRIMITIVE_VARIABLES_PRIMITIVE_VARIABLES_HPP_ */
