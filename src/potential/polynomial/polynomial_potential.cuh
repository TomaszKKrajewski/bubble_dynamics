/*!
 * \file polynomial_potential.cuh
 *
 * \brief potential::gpu::PolynomialPotential: potential::cpu::PolynomialPotential (polynomial_potential.hpp)
 * on the GPU; kernels take its view(), potential::gpu::PolynomialPotentialView, passed by value.
 *
 * Every expression is written as in the host code, with the same operation order; compile with
 * --fmad=false, so that no multiply-adds are fused (only +, -, * and /: the same results on the host and the
 * device).
 */
#ifndef POTENTIAL_POLYNOMIAL_POLYNOMIAL_POTENTIAL_CUH_
#define POTENTIAL_POLYNOMIAL_POLYNOMIAL_POTENTIAL_CUH_

#include <cuda_runtime.h>

#include "potential/polynomial/polynomial_potential.hpp"

namespace potential
{

namespace gpu
{

/*!
 * \brief What a kernel takes of a gpu::PolynomialPotential: its constants (trivially copyable, passed by value).
 */
struct PolynomialPotentialView : PolynomialConstants
{
    /*!
     * \brief The potential, as cpu::PolynomialPotential::V.
     * \param field the field (GeV)
     * \param temp the temperature (GeV)
     * \return V_T(field, temp)
     */
    __device__ double VT(double field, double temp) const
    {
        const double V0 = -0.5 * g * T0sq * field * field + 0.25 * lam * field * field * field * field;
        const double Vtherm = -a_rad * temp * temp * temp * temp + 0.5 * g * temp * temp * field * field -
                              dl * temp * field * field * field / 3.;
        return (V0 + Vtherm);
    }

    /*!
     * \brief The field derivative of the potential, as cpu::PolynomialPotential::dV_dphi.
     * \param field the field (GeV)
     * \param T the temperature (GeV)
     * \return dV_T/dphi
     */
    __device__ double dVTdphi(double field, double T) const
    {
        return (g * (T * T - T0sq) * field - dl * T * field * field + lam * field * field * field);
    }

    /*!
     * \brief The vacuum energy, as cpu::PolynomialPotential::V_vacuum.
     * \param field the field (GeV)
     * \return V_T(field, 0)
     */
    __device__ double V_vacuum(double field) const
    {
        return (VT(field, 0.));
    }

    /*!
     * \brief The first temperature derivative of the potential.
     * \param field the field (GeV)
     * \param T the temperature (GeV)
     * \return dV_T/dT
     */
    __device__ double dVTdT(double field, double T) const
    {
        return (-4. * a_rad * T * T * T + g * T * field * field - dl * field * field * field / 3.);
    }

    /*!
     * \brief The second temperature derivative of the potential.
     * \param field the field (GeV)
     * \param T the temperature (GeV)
     * \return d^2V_T/dT^2
     */
    __device__ double d2VTdT2(double field, double T) const
    {
        return (-12. * a_rad * T * T + g * field * field);
    }

    /*!
     * \brief The third temperature derivative of the potential.
     * \param T the temperature (GeV)
     * \return d^3V_T/dT^3
     */
    __device__ double d3VTdT3(double /*field*/, double T) const
    {
        return (-24. * a_rad * T);
    }

    /*!
     * \brief The potential and its first three temperature derivatives, as cpu::PolynomialPotential::T_derivatives.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \param out V_T, dV_T/dT, d^2V_T/dT^2, d^3V_T/dT^3
     */
    __device__ void T_derivatives(double phi, double T, double out[4]) const
    {
        out[0] = VT(phi, T);
        out[1] = dVTdT(phi, T);
        out[2] = d2VTdT2(phi, T);
        out[3] = d3VTdT3(phi, T);
    }
};

/*!
 * \brief The polynomial potential on the GPU, made from cpu::PolynomialPotential: it keeps its constants for the
 * view.
 */
class PolynomialPotential
{
public:
    using View = PolynomialPotentialView;  /*!< what kernels take */

    /*!
     * \brief The potential of the host on the GPU.
     * \param potential the potential on the CPU
     */
    explicit PolynomialPotential(const cpu::PolynomialPotential& potential)
        : constants_(potential.constants())
    {
    }

    /*!
     * \brief What kernels take.
     * \return the constants of the potential
     */
    View view() const
    {
        View v;
        static_cast<PolynomialConstants&>(v) = constants_;
        return (v);
    }

private:
    PolynomialConstants constants_;  /*!< the constants, as the host computes them */
};

}  /* namespace gpu */

}  /* namespace potential */

#endif /* POTENTIAL_POLYNOMIAL_POLYNOMIAL_POTENTIAL_CUH_ */
