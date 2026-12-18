/*!
 * \file equation_of_state.hpp
 *
 * \brief The equation of state of the plasma from the thermally corrected potential V_T alone, the same for every
 * model (Cthermo.pyx): the pressure, the energy and enthalpy densities, their temperature derivatives and the
 * speed of sound, each a function of its own, on the CPU and the GPU.
 *
 * V_T(phi, T) is the free energy density of the plasma at the field phi, so the generic relations
 *
 *     p = -V_T,   eps = V_T - T dV_T/dT,   w = eps + p = T s,   s = dp/dT = -dV_T/dT
 *
 * give the pressure p, the energy density eps, the enthalpy density w and the entropy density s; their temperature
 * derivatives follow from those of V_T. Each quantity has two forms:
 *  - a function template over the class of the potential, at a field and a temperature, e.g.
 *    thermodynamics::enthalpy_density(V, phi, T), which evaluates the potential there;
 *  - the relation itself, a function of the values of V_T and its temperature derivatives at a point
 *    (potential::TemperatureDerivatives), e.g. thermodynamics::enthalpy_density(V, T): for several quantities at
 *    one point from one evaluation of the potential (the conversion to primitive variables takes six of them at
 *    each iteration).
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

#ifndef NV_EXEC_CHECK_DISABLE
#ifdef __CUDACC__
/*!
 * Before a template for both the host and the device that calls functions of its parameter: nvcc then checks the
 * calls only where the template is used (a CPU potential on the host, a GPU one on the device)
 */
#define NV_EXEC_CHECK_DISABLE _Pragma("nv_exec_check_disable")
#else
/*! Before a template for both the host and the device that calls functions of its parameter (nothing without CUDA) */
#define NV_EXEC_CHECK_DISABLE
#endif
#endif

namespace thermodynamics
{

/*!
 * \brief The pressure.
 * \param V V_T and its temperature derivatives at the point
 * \return p = -V_T
 */
CUDA_HOST_DEVICE inline double pressure(const potential::TemperatureDerivatives& V)
{
    return (-V.VT);
}

/*!
 * \brief The energy density.
 * \param V V_T and its temperature derivatives at the point
 * \param T the temperature (GeV)
 * \return eps = V_T - T dV_T/dT
 */
CUDA_HOST_DEVICE inline double energy_density(const potential::TemperatureDerivatives& V, double T)
{
    return (V.VT - T * V.dVTdT);
}

/*!
 * \brief The enthalpy density.
 * \param V V_T and its temperature derivatives at the point
 * \param T the temperature (GeV)
 * \return w = eps + p (= T s)
 */
CUDA_HOST_DEVICE inline double enthalpy_density(const potential::TemperatureDerivatives& V, double T)
{
    return (energy_density(V, T) + pressure(V));
}

/*!
 * \brief The temperature derivative of the pressure, the entropy density.
 * \param V V_T and its temperature derivatives at the point
 * \return s = dp/dT = -dV_T/dT
 */
CUDA_HOST_DEVICE inline double dpdT(const potential::TemperatureDerivatives& V)
{
    return (-V.dVTdT);
}

/*!
 * \brief The second temperature derivative of the pressure.
 * \param V V_T and its temperature derivatives at the point
 * \return d^2p/dT^2 = -d^2V_T/dT^2
 */
CUDA_HOST_DEVICE inline double d2pdT2(const potential::TemperatureDerivatives& V)
{
    return (-V.d2VTdT2);
}

/*!
 * \brief The temperature derivative of the energy density.
 * \param V V_T and its temperature derivatives at the point
 * \param T the temperature (GeV)
 * \return deps/dT = -T d^2V_T/dT^2 (= T ds/dT)
 */
CUDA_HOST_DEVICE inline double depsdT(const potential::TemperatureDerivatives& V, double T)
{
    return (-T * V.d2VTdT2);
}

/*!
 * \brief The second temperature derivative of the energy density.
 * \param V V_T and its temperature derivatives at the point
 * \param T the temperature (GeV)
 * \return d^2eps/dT^2 = -d^2V_T/dT^2 - T d^3V_T/dT^3
 */
CUDA_HOST_DEVICE inline double d2epsdT2(const potential::TemperatureDerivatives& V, double T)
{
    return (-V.d2VTdT2 - T * V.d3VTdT3);
}

/*!
 * \brief The temperature derivative of the enthalpy density.
 * \param V V_T and its temperature derivatives at the point
 * \param T the temperature (GeV)
 * \return dw/dT = deps/dT + dp/dT
 */
CUDA_HOST_DEVICE inline double dwdT(const potential::TemperatureDerivatives& V, double T)
{
    return (depsdT(V, T) + dpdT(V));
}

/*!
 * \brief The second temperature derivative of the enthalpy density.
 * \param V V_T and its temperature derivatives at the point
 * \param T the temperature (GeV)
 * \return d^2w/dT^2 = d^2eps/dT^2 + d^2p/dT^2
 */
CUDA_HOST_DEVICE inline double d2wdT2(const potential::TemperatureDerivatives& V, double T)
{
    return (d2epsdT2(V, T) + d2pdT2(V));
}

/*!
 * \brief The speed of sound squared at fixed field.
 * \param V V_T and its temperature derivatives at the point
 * \param T the temperature (GeV)
 * \return c_s^2 = dp/deps = (dp/dT) / (deps/dT)
 */
CUDA_HOST_DEVICE inline double sound_speed_squared(const potential::TemperatureDerivatives& V, double T)
{
    return (dpdT(V) / depsdT(V, T));
}

/*!
 * \brief The pressure at a field and a temperature, from V_T alone.
 * \tparam Potential the class of the potential, with VT(phi, T): potential::cpu::Potential and its models on the
 * CPU, the views of the potentials of potential::gpu on the GPU
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return p = -V_T(phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double pressure(const Potential& V, double phi, double T)
{
    return (-V.VT(phi, T));
}

/*!
 * \brief The energy density at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T), which returns
 * potential::TemperatureDerivatives: potential::cpu::Potential and its models on the CPU, the views of the
 * potentials of potential::gpu on the GPU
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return eps(phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double energy_density(const Potential& V, double phi, double T)
{
    return (energy_density(V.T_derivatives(phi, T), T));
}

/*!
 * \brief The enthalpy density at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (as for energy_density)
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return w(phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double enthalpy_density(const Potential& V, double phi, double T)
{
    return (enthalpy_density(V.T_derivatives(phi, T), T));
}

/*!
 * \brief The temperature derivative of the pressure, the entropy density, at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (as for energy_density)
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return s = dp/dT at (phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double dpdT(const Potential& V, double phi, double T)
{
    return (dpdT(V.T_derivatives(phi, T)));
}

/*!
 * \brief The second temperature derivative of the pressure at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (as for energy_density)
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return d^2p/dT^2 at (phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double d2pdT2(const Potential& V, double phi, double T)
{
    return (d2pdT2(V.T_derivatives(phi, T)));
}

/*!
 * \brief The temperature derivative of the energy density at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (as for energy_density)
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return deps/dT at (phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double depsdT(const Potential& V, double phi, double T)
{
    return (depsdT(V.T_derivatives(phi, T), T));
}

/*!
 * \brief The second temperature derivative of the energy density at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (as for energy_density)
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return d^2eps/dT^2 at (phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double d2epsdT2(const Potential& V, double phi, double T)
{
    return (d2epsdT2(V.T_derivatives(phi, T), T));
}

/*!
 * \brief The temperature derivative of the enthalpy density at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (as for energy_density)
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return dw/dT at (phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double dwdT(const Potential& V, double phi, double T)
{
    return (dwdT(V.T_derivatives(phi, T), T));
}

/*!
 * \brief The second temperature derivative of the enthalpy density at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (as for energy_density)
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return d^2w/dT^2 at (phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double d2wdT2(const Potential& V, double phi, double T)
{
    return (d2wdT2(V.T_derivatives(phi, T), T));
}

/*!
 * \brief The speed of sound squared at fixed field, at a field and a temperature.
 * \tparam Potential the class of the potential, with T_derivatives(phi, T) (as for energy_density)
 * \param V the potential
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return c_s^2 at (phi, T)
 */
NV_EXEC_CHECK_DISABLE
template<class Potential>
CUDA_HOST_DEVICE double sound_speed_squared(const Potential& V, double phi, double T)
{
    return (sound_speed_squared(V.T_derivatives(phi, T), T));
}

}  /* namespace thermodynamics */

#endif /* THERMODYNAMICS_EQUATION_OF_STATE_HPP_ */
