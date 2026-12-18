/*!
 * \file conformal_potential.hpp
 *
 * \brief potential::cpu::ConformalPotential: the classically conformal U(1)_{B-L} model (Cpotential.pyx,
 * parameters.py), the Coleman-Weinberg potential of the Z' loop and its one-loop thermal part; nb light
 * bosons and nf light fermions are radiation.
 *
 * consistent_eos = false keeps the T derivatives of Cpotential.pyx, which are not those of V_T: they lack
 * the factor 1/(2 pi^2) of the radiation term (e = 52 p for massless species instead of 3 p), and the
 * J_b2, J_b3 coefficients of the second and third derivative differ. true takes the derivatives of V_T as
 * written. V_T and dV_T/dphi, and with them the critical bubble, are the same in both.
 *
 * potential::gpu::ConformalPotential (conformal_potential.cuh) is the same potential on the GPU.
 */
#ifndef POTENTIAL_CONFORMAL_CONFORMAL_POTENTIAL_HPP_
#define POTENTIAL_CONFORMAL_CONFORMAL_POTENTIAL_HPP_

#include <string>

#include "bosonic_thermal_functions.hpp"
#include "potential/potential.hpp"

namespace potential
{

/*! The intervals of the table of J_b (thermal_functions: bosonic_thermal_functions_12_8.h5) */
constexpr int kThermalTableIntervals = 12;
/*! The degree of the polynomials of the table of J_b (thermal_functions: bosonic_thermal_functions_12_8.h5) */
constexpr int kThermalTableDegree = 8;

/*! The bosonic thermal function J_b of the Z' loop on the CPU */
using BosonicThermalFunction =
    thermal_functions::cpu::BosonicThermalFunction<kThermalTableIntervals, kThermalTableDegree>;

/*! The constants of the conformal potential, as the host computes them (for the GPU's copy) */
struct ConformalConstants
{
    double nZp = 0;           /*!< the Z' degrees of freedom */
    double log_s = 0;         /*!< log of the renormalisation scale M_BL^2 / (4 gBL^2) */
    double nb = 0;            /*!< the light bosons */
    double nf = 0;            /*!< the light fermions */
    double kPi2 = 0;          /*!< std::pow(pi, 2) */
    double kPi4 = 0;          /*!< std::pow(pi, 4) */
    double c_MZ = 0;          /*!< M_Z'^2 = c_MZ phi^2 */
    double c_dMZ = 0;         /*!< d M_Z'^2 / dphi = c_dMZ phi */
    double c_V0 = 0;          /*!< nZp gBL^4 / (4 pi^2), the coefficient of V0 */
    double c_dV0 = 0;         /*!< nZp gBL^4 / pi^2, the coefficient of dV0/dphi */
    bool consistent = false;  /*!< consistent_eos */
};

namespace cpu
{

/*!
 * \brief The classically conformal U(1)_{B-L} potential on the CPU.
 */
class ConformalPotential : public Potential
{
public:
    /*!
     * \brief The potential of the model.
     * \param gBL the B-L gauge coupling
     * \param nZp the Z' degrees of freedom
     * \param MBL the B-L breaking scale (GeV)
     * \param nb the other light bosons
     * \param nf the light fermions
     * \param tables the folder of the table of the bosonic thermal function
     * \param consistent_eos whether the T derivatives are those of V_T (true) or of Cpotential.pyx (false)
     * \throw std::runtime_error if the table cannot be read
     */
    ConformalPotential(double gBL, double nZp, double MBL, double nb, double nf, const std::string& tables,
                       bool consistent_eos);

    double V(double phi, double T) const override;
    double dV_dphi(double phi, double T) const override;
    TemperatureDerivatives T_derivatives(double phi, double T) const override;

    /*!
     * \brief The vacuum energy, the Coleman-Weinberg potential V0 (V_T(phi, 0) would evaluate J_b at z = infinity).
     * \param phi the field (GeV)
     * \return V0(phi)
     */
    double V_vacuum(double phi) const override;

    std::string describe() const override;

    /*!
     * \brief The constants of the potential, for the GPU's copy.
     * \return the constants, as the host computes them
     */
    ConformalConstants constants() const;

    /*!
     * \brief The bosonic thermal function of the Z' loop, for the GPU's copy.
     * \return J_b on the CPU
     */
    const BosonicThermalFunction& bosonic_thermal_function() const
    {
        return (bosonic_);
    }

private:
    /*!
     * \brief The Z' mass squared.
     * \param phi the field (GeV)
     * \return M_Z'^2 = 4 gBL^2 phi^2
     */
    double M2(double phi) const;

    /*!
     * \brief The Coleman-Weinberg potential of the Z' loop.
     * \param phi the field (GeV)
     * \return V0(phi)
     */
    double V0(double phi) const;

    /*!
     * \brief The field derivative of the Coleman-Weinberg potential.
     * \param phi the field (GeV)
     * \return dV0/dphi
     */
    double dV0_dphi(double phi) const;

    /*!
     * \brief A T derivative less that of the radiation term -(nb pi^4/45 + nf 7 pi^4/360) T^4/(2 pi^2).
     * \param y the derivative of the rest
     * \param c 4 T^3, 12 T^2, 24 T for the first, second, third derivative
     * \return y less the derivative of the radiation (without the 1/(2 pi^2) unless consistent_eos)
     */
    double minus_radiation(double y, double c) const;

    double g_;                        /*!< gBL */
    double nZp_;                      /*!< the Z' degrees of freedom */
    double MBL_;                      /*!< M_BL (GeV) */
    double nb_;                       /*!< the light bosons */
    double nf_;                       /*!< the light fermions */
    BosonicThermalFunction bosonic_;  /*!< J_b of the Z' loop */
    bool consistent_;                 /*!< consistent_eos */
    double log_v2_;                   /*!< log of the renormalisation scale v_phi^2 = M_BL^2 / (4 g^2) */
    double cV0_;                      /*!< nZp gBL^4 / (4 pi^2) */
    double cdV0_;                     /*!< nZp gBL^4 / pi^2 */
};

}  /* namespace cpu */

}  /* namespace potential */

#endif /* POTENTIAL_CONFORMAL_CONFORMAL_POTENTIAL_HPP_ */
