/*!
 * \file polynomial_potential.hpp
 *
 * \brief potential::cpu::PolynomialPotential: the polynomial benchmark potential of Krajewski, Lewicki &
 * Zych, PRD 108 (2023) 103523, Eq. (3).
 *
 *     V_T = 1/2 gamma (T^2 - T0^2) phi^2 - 1/3 delta T phi^3 + 1/4 lambda phi^4 - a T^4,   a = pi^2 g* / 90,
 *
 * whose zero-temperature part is V0 = -1/2 gamma T0^2 phi^2 + 1/4 lambda phi^4.
 *
 * potential::gpu::PolynomialPotential (polynomial_potential.cuh) is the same potential on the GPU.
 */
#ifndef POTENTIAL_POLYNOMIAL_POLYNOMIAL_POTENTIAL_HPP_
#define POTENTIAL_POLYNOMIAL_POLYNOMIAL_POTENTIAL_HPP_

#include <optional>
#include <string>

#include "potential/potential.hpp"

namespace potential
{

/*! The constants of the polynomial potential, as the host computes them (for the GPU's copy) */
struct PolynomialConstants
{
    double g = 0;      /*!< gamma */
    double T0sq = 0;   /*!< T0^2 */
    double dl = 0;     /*!< delta */
    double lam = 0;    /*!< lambda */
    double a_rad = 0;  /*!< a = pi^2 g* / 90 */
};

namespace cpu
{

/*!
 * \brief The polynomial benchmark potential on the CPU.
 */
class PolynomialPotential : public Potential
{
public:
    /*!
     * \brief The potential with the parameters of Table I of the paper.
     * \param gamma the coefficient of the phi^2 term
     * \param T0 the temperature at which the phi^2 term changes sign (GeV)
     * \param delta the coefficient of the phi^3 term
     * \param lambda the coefficient of the phi^4 term
     * \param gstar the number of relativistic degrees of freedom
     */
    PolynomialPotential(double gamma, double T0, double delta, double lambda, double gstar);

    double VT(double phi, double T) const override;
    double dVTdphi(double phi, double T) const override;
    TemperatureDerivatives T_derivatives(double phi, double T) const override;
    double V0(double phi) const override;

    /*!
     * \brief The broken-phase minimum, the larger root of dV/dphi = 0.
     * \param T the temperature (GeV)
     * \return the field at the minimum, or nothing if there is none
     */
    std::optional<double> broken_minimum(double T) const override;

    std::string describe() const override;

    /*!
     * \brief The constants of the potential, for the GPU's copy.
     * \return gamma, T0^2, delta, lambda, a
     */
    PolynomialConstants constants() const;

private:
    double g_;      /*!< gamma */
    double T0_;     /*!< T0 (GeV) */
    double dl_;     /*!< delta */
    double lam_;    /*!< lambda */
    double gstar_;  /*!< g* */
    double a_;      /*!< a = pi^2 g* / 90 */
};

}  /* namespace cpu */

}  /* namespace potential */

#endif /* POTENTIAL_POLYNOMIAL_POLYNOMIAL_POTENTIAL_HPP_ */
