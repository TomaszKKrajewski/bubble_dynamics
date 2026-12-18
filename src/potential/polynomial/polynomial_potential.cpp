/*!
 * \file polynomial_potential.cpp
 *
 * \brief potential::cpu::PolynomialPotential (polynomial_potential.hpp).
 */
#include "potential/polynomial/polynomial_potential.hpp"

#include <cmath>
#include <sstream>

namespace potential
{

namespace cpu
{

namespace
{

const double kPi = 3.14159265358979323846; /*!< pi */

}  /* namespace */

PolynomialPotential::PolynomialPotential(double gamma, double T0, double delta, double lambda, double gstar)
    : g_(gamma), T0_(T0), dl_(delta), lam_(lambda), gstar_(gstar), a_(kPi * kPi / 90. * gstar)
{
}

double PolynomialPotential::V(double f, double T) const
{
    const double V0 = -0.5 * g_ * (T0_ * T0_) * f * f + 0.25 * lam_ * f * f * f * f;
    return (V0 + (-a_ * T * T * T * T + 0.5 * g_ * T * T * f * f - dl_ * T * f * f * f / 3.));
}

double PolynomialPotential::dV_dphi(double f, double T) const
{
    return (g_ * (T * T - T0_ * T0_) * f - dl_ * T * f * f + lam_ * f * f * f);
}

TemperatureDerivatives PolynomialPotential::T_derivatives(double f, double T) const
{
    return (TemperatureDerivatives{V(f, T), -4. * a_ * T * T * T + g_ * T * f * f - dl_ * f * f * f / 3.,
                                   -12. * a_ * T * T + g_ * f * f, -24. * a_ * T});
}

double PolynomialPotential::V_vacuum(double f) const
{
    return (V(f, 0.));
}

std::optional<double> PolynomialPotential::broken_minimum(double T) const
{
    const double disc = (dl_ * T) * (dl_ * T) - 4. * lam_ * (g_ * (T * T - T0_ * T0_));
    if(disc < 0)
    {
        return (std::nullopt);
    }
    return ((dl_ * T + std::sqrt(disc)) / (2. * lam_));
}

std::string PolynomialPotential::describe() const
{
    std::ostringstream s;
    s << "polynomial: gamma = " << g_ << ", T0 = " << T0_ << ", delta = " << dl_ << ", lambda = " << lam_
      << ", g* = " << gstar_;
    return (s.str());
}

PolynomialConstants PolynomialPotential::constants() const
{
    return (PolynomialConstants{g_, T0_ * T0_, dl_, lam_, a_});
}

}  /* namespace cpu */

}  /* namespace potential */
