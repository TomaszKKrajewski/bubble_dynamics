/*!
 * \file radiation.hpp
 *
 * \brief A potential for the tests of the equation of state: pure radiation, V_T = -a T^4 at every field, on
 * the CPU and the GPU (the least a class needs for the equation of state, thermodynamics/equation_of_state.hpp).
 */
#ifndef BUBBLE_DYNAMICS_TEST_THERMODYNAMICS_RADIATION_HPP_
#define BUBBLE_DYNAMICS_TEST_THERMODYNAMICS_RADIATION_HPP_

#include "thermodynamics/equation_of_state.hpp"

namespace check
{

/*! Pure radiation: V_T = -a T^4 with a = pi^2 g* / 90, the same at every field */
struct Radiation
{
    double a;  /*!< pi^2 g* / 90 */

    /*!
     * \brief The potential.
     * \param phi the field (GeV), on which it does not depend
     * \param T the temperature (GeV)
     * \return V_T = -a T^4
     */
    CUDA_HOST_DEVICE double VT([[maybe_unused]] double phi, double T) const
    {
        const double T2 = T * T;
        return (-a * (T2 * T2));
    }

    /*!
     * \brief The potential and its first three temperature derivatives.
     * \param phi the field (GeV), on which they do not depend
     * \param T the temperature (GeV)
     * \return -a T^4, -4 a T^3, -12 a T^2, -24 a T
     */
    CUDA_HOST_DEVICE potential::TemperatureDerivatives T_derivatives([[maybe_unused]] double phi, double T) const
    {
        const double T2 = T * T, T3 = T2 * T, T4 = T2 * T2;
        return (potential::TemperatureDerivatives{-a * T4, -4 * a * T3, -12 * a * T2, -24 * a * T});
    }
};

}  /* namespace check */

#endif /* BUBBLE_DYNAMICS_TEST_THERMODYNAMICS_RADIATION_HPP_ */
