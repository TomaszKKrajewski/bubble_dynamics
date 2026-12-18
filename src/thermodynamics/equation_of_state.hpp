/*!
 * \file equation_of_state.hpp
 *
 * \brief The equation of state of the plasma from the thermally corrected potential V_T alone, the same for
 * every model: thermodynamics::EquationOfState, a template over the class of the potential, on the CPU and
 * the GPU, and the quantities it gives, thermodynamics::Quantities.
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

/*! The pressure, the energy density and the enthalpy density of the plasma, and their first two T derivatives */
struct Quantities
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
 * \brief The generic relations: the quantities at a temperature from V_T and its temperature derivatives there.
 * \param d V_T and its first three temperature derivatives at the field and the temperature
 * \param T the temperature (GeV)
 * \return the pressure, the energy and enthalpy densities and their first two temperature derivatives
 */
CUDA_HOST_DEVICE inline Quantities quantities(const potential::TemperatureDerivatives& d, double T)
{
    Quantities q;
    q.p = -d.VT;
    q.eps = d.VT - T * d.dVTdT;
    q.w = q.eps + q.p;
    q.dpdT = -d.dVTdT;
    q.d2pdT2 = -d.d2VTdT2;
    q.depsdT = -T * d.d2VTdT2;
    q.d2epsdT2 = -d.d2VTdT2 - T * d.d3VTdT3;
    q.dwdT = q.depsdT + q.dpdT;
    q.d2wdT2 = q.d2epsdT2 + q.d2pdT2;
    return (q);
}

/*!
 * \brief The speed of sound squared at fixed field.
 * \param q the quantities at a temperature
 * \return c_s^2 = dp/deps = (dp/dT) / (deps/dT)
 */
CUDA_HOST_DEVICE inline double sound_speed_squared(const Quantities& q)
{
    return (q.dpdT / q.depsdT);
}

/*!
 * \brief The equation of state of the plasma with the potential V_T of a model.
 * \tparam Potential the class of the potential, with VT(phi, T) and T_derivatives(phi, T), which returns
 * potential::TemperatureDerivatives: potential::cpu::Potential and its models on the CPU, the views of the
 * potentials of potential::gpu on the GPU
 */
template<class Potential>
class EquationOfState
{
public:
    /*!
     * \brief The equation of state of a potential, which it refers to.
     * \param potential the potential (it must outlive the equation of state)
     */
    CUDA_HOST_DEVICE explicit EquationOfState(const Potential& potential)
        : potential_(potential)
    {
    }

    /*!
     * \brief The quantities at a point, from one evaluation of V_T and its temperature derivatives.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \return the pressure, the energy and enthalpy densities and their first two temperature derivatives
     */
    NV_EXEC_CHECK_DISABLE
    CUDA_HOST_DEVICE Quantities operator()(double phi, double T) const
    {
        return (quantities(potential_.T_derivatives(phi, T), T));
    }

    /*!
     * \brief The pressure, from V_T alone.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \return p = -V_T(phi, T)
     */
    NV_EXEC_CHECK_DISABLE
    CUDA_HOST_DEVICE double pressure(double phi, double T) const
    {
        return (-potential_.VT(phi, T));
    }

    /*!
     * \brief The speed of sound squared at fixed field.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \return c_s^2 = (dp/dT) / (deps/dT) at (phi, T)
     */
    CUDA_HOST_DEVICE double sound_speed_squared(double phi, double T) const
    {
        return (thermodynamics::sound_speed_squared((*this)(phi, T)));
    }

private:
    const Potential& potential_;  /*!< the potential V_T */
};

}  /* namespace thermodynamics */

#endif /* THERMODYNAMICS_EQUATION_OF_STATE_HPP_ */
