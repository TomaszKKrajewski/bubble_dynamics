/*!
 * \file variables.hpp
 *
 * \brief The variables of the plasma at a node, on the CPU and the GPU: the conserved ones,
 * primitive_variables::ConservedVariables (tau, Z), and the primitive ones, primitive_variables::PrimitiveVariables
 * (T, v, and the pressure there), as RePrimAnd's cons_vars_mhd and prim_vars_mhd; and the conserved variables of
 * the primitive ones, primitive_variables::conserved (the way back, the conversion, is in
 * conserved_to_primitive.hpp).
 *
 * The plasma at the field phi of the node has the pressure p(phi, T) and the enthalpy density w(phi, T) of the
 * equation of state (thermodynamics/equation_of_state.hpp); with gamma^2 = 1 / (1 - v^2) its conserved energy and
 * momentum densities are
 *
 *     tau = w gamma^2 - p,   Z = w gamma^2 v.
 */
#ifndef PRIMITIVE_VARIABLES_VARIABLES_HPP_
#define PRIMITIVE_VARIABLES_VARIABLES_HPP_

#include "potential/potential.hpp"
#include "thermodynamics/equation_of_state.hpp"

namespace primitive_variables
{

/*! The conserved variables of the plasma at a node: its energy and momentum densities */
struct ConservedVariables
{
    double tau;  /*!< the energy density tau = w gamma^2 - p */
    double Z;    /*!< the momentum density Z = w gamma^2 v */
};

/*! The primitive variables of the plasma at a node, T and v, and the pressure there */
struct PrimitiveVariables
{
    double T;  /*!< the temperature (GeV) */
    double v;  /*!< the velocity of the plasma */
    double p;  /*!< the pressure p(phi, T) */
};

/*!
 * \brief The conserved variables of the plasma at a node from its temperature and velocity.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (CPU or GPU, as for
 * thermodynamics::energy_density)
 * \param V the potential
 * \param phi the field at the node (GeV)
 * \param T the temperature (GeV)
 * \param v the velocity of the plasma
 * \return tau = w gamma^2 - p and Z = w gamma^2 v
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE ConservedVariables conserved(const Potential& V, double phi, double T, double v)
{
    /* w and p from one evaluation of V_T and its temperature derivatives */
    const potential::TemperatureDerivatives VT = V.T_derivatives(phi, T);
    const double w = thermodynamics::enthalpy_density(VT, T), p = thermodynamics::pressure(VT);
    const double gamma2 = 1 / (1 - v * v);
    return (ConservedVariables{w * gamma2 - p, w * gamma2 * v});
}

}  /* namespace primitive_variables */

#endif /* PRIMITIVE_VARIABLES_VARIABLES_HPP_ */
