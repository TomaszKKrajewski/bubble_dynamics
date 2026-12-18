/*!
 * \file potential.hpp
 *
 * \brief The thermally corrected effective potential V_T(phi, T) of the scalar field: the interface
 * potential::cpu::Potential of the models, and make_potential, which makes the model a configuration names.
 *
 * V_T = V0 + its thermal part, where V0 is the potential at T = 0. V_T includes the radiation of the light
 * species, so that the plasma has p = -V_T and e = V_T - T dV_T/dT (thermodynamics/equation_of_state.hpp). The models are in subfolders: conformal/ (the classically conformal
 * U(1)_{B-L} model, potential::cpu::ConformalPotential) and polynomial/ (the polynomial benchmark,
 * potential::cpu::PolynomialPotential); each with its GPU copy (potential::gpu::, .cuh).
 */
#ifndef POTENTIAL_POTENTIAL_HPP_
#define POTENTIAL_POTENTIAL_HPP_

#include <memory>
#include <optional>
#include <string>

class Config;

namespace potential
{

/*! V_T and its first three temperature derivatives at fixed phi */
struct TemperatureDerivatives
{
    double VT;       /*!< V_T */
    double dVTdT;    /*!< dV_T/dT */
    double d2VTdT2;  /*!< d^2V_T/dT^2 */
    double d3VTdT3;  /*!< d^3V_T/dT^3 */
};

namespace cpu
{

/*!
 * \brief The interface of the potentials on the CPU.
 */
class Potential
{
public:
    virtual ~Potential() = default;

    /*!
     * \brief The thermally corrected potential.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \return V_T(phi, T)
     */
    virtual double VT(double phi, double T) const = 0;

    /*!
     * \brief The field derivative of the potential.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \return dV_T/dphi at (phi, T)
     */
    virtual double dVTdphi(double phi, double T) const = 0;

    /*!
     * \brief The potential and its first three temperature derivatives.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \return V_T, dV_T/dT, d^2V_T/dT^2, d^3V_T/dT^3 at (phi, T)
     */
    virtual TemperatureDerivatives T_derivatives(double phi, double T) const = 0;

    /*!
     * \brief The zero-temperature potential, the vacuum energy: the plasma's pressure tends to -V0(phi) as T -> 0.
     * \param phi the field (GeV)
     * \return V0(phi) = V_T(phi, 0)
     */
    virtual double V0(double phi) const = 0;

    /*!
     * \brief The broken-phase minimum when it is known in closed form (otherwise the bounce searches for it).
     * \param T the temperature (GeV)
     * \return the field at the minimum, or nothing
     */
    virtual std::optional<double> broken_minimum([[maybe_unused]] double T) const
    {
        return (std::nullopt);
    }

    /*!
     * \brief The model and its parameters, for the log.
     * \return a line of text
     */
    virtual std::string describe() const = 0;
};

}  /* namespace cpu */

/*!
 * \brief The potential a configuration names (key model): conformal_BL (Cpotential.pyx) or polynomial
 * (verification/Cpotential.pyx), with the parameters of the configuration.
 * \param cfg the configuration
 * \return the potential
 * \throw std::runtime_error for an unknown model or a missing parameter
 */
std::unique_ptr<cpu::Potential> make_potential(const Config& cfg);

}  /* namespace potential */

#endif /* POTENTIAL_POTENTIAL_HPP_ */
