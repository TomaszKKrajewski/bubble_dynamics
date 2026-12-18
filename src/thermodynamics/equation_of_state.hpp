/*!
 * \file equation_of_state.hpp
 *
 * \brief The equation of state of the plasma from the thermally corrected potential V_T alone, the same for
 * every model: thermodynamics::EquationOfState and thermodynamics::equation_of_state, on the CPU and the GPU.
 *
 * V_T(phi, T) is the free energy density of the plasma at the field phi, so the generic relations
 *
 *     p = -V_T,   eps = V_T - T dV_T/dT,   w = eps + p = T s,   s = dp/dT = -dV_T/dT
 *
 * give the pressure, the energy density, the enthalpy density and the entropy density, and their temperature
 * derivatives follow from those of V_T (potential::TemperatureDerivatives).
 */
#ifndef THERMODYNAMICS_EQUATION_OF_STATE_HPP_
#define THERMODYNAMICS_EQUATION_OF_STATE_HPP_

#include "potential/potential.hpp"

#ifndef CUDA_HOST_DEVICE
#ifdef __CUDACC__
/*! Functions for both the host and the device */
#define CUDA_HOST_DEVICE __host__ __device__
#else
/*! Functions for both the host and the device (only the host without CUDA) */
#define CUDA_HOST_DEVICE
#endif
#endif

namespace thermodynamics
{

/*! The pressure, the energy density and the enthalpy density of the plasma, and their first two T derivatives */
struct EquationOfState
{
    double p;         /*!< the pressure, -V_T */
    double eps;       /*!< the energy density, V_T - T dV_T/dT */
    double w;         /*!< the enthalpy density, eps + p = T s */
    double dpdT;      /*!< dp/dT, the entropy density s */
    double d2pdT2;    /*!< d^2p/dT^2 */
    double depsdT;    /*!< deps/dT = T ds/dT */
    double d2epsdT2;  /*!< d^2eps/dT^2 */
    double dwdT;      /*!< dw/dT */
    double d2wdT2;    /*!< d^2w/dT^2 */
};

/*!
 * \brief The equation of state at a temperature, from V_T and its temperature derivatives there.
 * \param d V_T and its first three temperature derivatives at the field and the temperature
 * \param T the temperature (GeV)
 * \return the pressure, the energy and enthalpy densities and their first two temperature derivatives
 */
CUDA_HOST_DEVICE inline EquationOfState equation_of_state(const potential::TemperatureDerivatives& d, double T)
{
    EquationOfState eos;
    eos.p = -d.VT;
    eos.eps = d.VT - T * d.dVTdT;
    eos.w = eos.eps + eos.p;
    eos.dpdT = -d.dVTdT;
    eos.d2pdT2 = -d.d2VTdT2;
    eos.depsdT = -T * d.d2VTdT2;
    eos.d2epsdT2 = -d.d2VTdT2 - T * d.d3VTdT3;
    eos.dwdT = eos.depsdT + eos.dpdT;
    eos.d2wdT2 = eos.d2epsdT2 + eos.d2pdT2;
    return (eos);
}

/*!
 * \brief The speed of sound squared at fixed field.
 * \param eos the equation of state at a temperature
 * \return c_s^2 = dp/deps = (dp/dT) / (deps/dT)
 */
CUDA_HOST_DEVICE inline double sound_speed_squared(const EquationOfState& eos)
{
    return (eos.dpdT / eos.depsdT);
}

}  /* namespace thermodynamics */

#endif /* THERMODYNAMICS_EQUATION_OF_STATE_HPP_ */
