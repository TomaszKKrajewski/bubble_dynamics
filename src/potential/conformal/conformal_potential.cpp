/*!
 * \file conformal_potential.cpp
 *
 * \brief potential::cpu::ConformalPotential (conformal_potential.hpp).
 */
#include "potential/conformal/conformal_potential.hpp"

#include <cmath>
#include <sstream>

namespace potential
{

namespace cpu
{

namespace
{

const double kPi = 3.14159265358979323846;  /*!< pi */
/* std::pow(x, 2), not x * x: MSVC's pow differs from the product in the last bit */
const double kPi2 = std::pow(kPi, 2);  /*!< pi^2 */
const double kPi4 = std::pow(kPi, 4);  /*!< pi^4 */

/*!
 * For z = M_Z'^2/T^2 <= kZTiny the T derivatives drop their J_b2 and J_b3 terms. Those are smaller than the
 * result by z^(1/2) or less, but evaluate to 0 * inf = NaN once M_Z'^2 or z underflows (the
 * high-temperature expansions of J_b2, J_b3 diverge as z -> 0).
 */
const double kZTiny = 1e-100;

}  /* namespace */

ConformalPotential::ConformalPotential(double gBL, double nZp, double MBL, double nb, double nf,
                                       const std::string& tables, bool consistent_eos)
    : g_(gBL), nZp_(nZp), MBL_(MBL), nb_(nb), nf_(nf), bosonic_(tables), consistent_(consistent_eos),
      log_v2_(std::log(MBL * MBL / (4 * std::pow(gBL, 2)))),
      cV0_(nZp * std::pow(gBL, 4) / (4 * kPi2)),
      cdV0_(nZp * std::pow(gBL, 4) / kPi2)
{
}

double ConformalPotential::V(double phi, double T) const
{
    const double T2 = T * T;
    const double y = nZp_ * bosonic_(M2(phi) / T2) - nb_ * kPi4 / 45. - nf_ * 7 * kPi4 / 360.;
    return (V0(phi) + y * (T2 * T2) / (2 * kPi * kPi));
}

double ConformalPotential::dV_dphi(double phi, double T) const
{
    const double T2 = T * T;
    return (dV0_dphi(phi) +
            nZp_ * (T2 / (2 * kPi2)) * (8 * std::pow(g_, 2) * phi) * bosonic_.derivative<1>(M2(phi) / T2));
}

TemperatureDerivatives ConformalPotential::T_derivatives(double phi, double T) const
{
    const double T2 = T * T, T3 = T2 * T, T4 = T2 * T2, T5 = T2 * T3;
    const double m2 = M2(phi), m4 = std::pow(m2, 2), m6 = std::pow(m2, 3), z = m2 / T2;
    /* J_b and its derivatives */
    const double J0 = bosonic_(z), J1 = bosonic_.derivative<1>(z);
    const bool massive = phi > 0 && z > kZTiny;
    const double J2 = massive ? bosonic_.derivative<2>(z) : 0., J3 = massive ? bosonic_.derivative<3>(z) : 0.;
    /*
     * J_b2 coefficient of the second derivative (Cpotential.pyx: 1/2 instead of 2) and the J_b2, J_b3
     * coefficients of the third (9 and 1 instead of 6 and 4)
     */
    const double J2_term = consistent_ ? nZp_ * 2 * m4 / (T2 * kPi2) * J2 : nZp_ * m4 / (2 * T2 * kPi2) * J2;
    const double c2 = consistent_ ? 6 : 9, c3 = consistent_ ? 4 : 1;

    const double V = V0(phi) + (nZp_ * J0 - nb_ * kPi4 / 45. - nf_ * 7 * kPi4 / 360.) * T4 / (2 * kPi * kPi);
    const double d1 = nZp_ * (2 * T3 / kPi2) * J0 - nZp_ * (T / kPi2) * m2 * J1;
    const double d2 = nZp_ * 6 * (T2 / kPi2) * J0 - nZp_ * m2 * (5 / kPi2) * J1 + J2_term;
    const double d3 = nZp_ * 12 * (T / kPi2) * J0 - nZp_ * (12 / (T * kPi2)) * m2 * J1 +
                      nZp_ * m4 * (c2 / (T3 * kPi2)) * J2 - nZp_ * m6 * (c3 / (T5 * kPi2)) * J3;
    return (TemperatureDerivatives{V, minus_radiation(d1, 4 * T3), minus_radiation(d2, 12 * T2),
                                   minus_radiation(d3, 24 * T)});
}

double ConformalPotential::V_vacuum(double phi) const
{
    return (V0(phi));
}

std::string ConformalPotential::describe() const
{
    std::ostringstream s;
    s << "conformal B-L: gBL = " << g_ << ", nZp = " << nZp_ << ", MBL = " << MBL_
      << " GeV, light bosons/fermions = " << nb_ << "/" << nf_
      << (consistent_ ? ", consistent EoS (T derivatives of V_T)" : ", EoS of Cpotential.pyx");
    return (s.str());
}

ConformalConstants ConformalPotential::constants() const
{
    ConformalConstants c;
    c.nZp = nZp_;
    c.log_s = log_v2_;
    c.nb = nb_;
    c.nf = nf_;
    c.kPi2 = kPi2;
    c.kPi4 = kPi4;
    c.c_MZ = 4 * std::pow(g_, 2);   /* M2 */
    c.c_dMZ = 8 * std::pow(g_, 2);  /* dV_dphi */
    c.c_V0 = cV0_;
    c.c_dV0 = cdV0_;
    c.consistent = consistent_;
    return (c);
}

double ConformalPotential::M2(double phi) const
{
    return (4 * std::pow(g_, 2) * std::pow(phi, 2));
}

double ConformalPotential::V0(double phi) const
{
    if(!(phi > 0.))
    {
        return (0.);
    }
    const double phi2 = phi * phi;
    return (cV0_ * (phi2 * phi2) * (2.0 * std::log(phi) - log_v2_ - 0.5));
}

double ConformalPotential::dV0_dphi(double phi) const
{
    if(!(phi > 0))
    {
        return (0.);
    }
    return (cdV0_ * (phi * phi) * phi * (2.0 * std::log(phi) - log_v2_));
}

double ConformalPotential::minus_radiation(double y, double c) const
{
    const double bosons = c * nb_ * kPi4 / 45., fermions = c * nf_ * 7 * kPi4 / 360.;
    return (consistent_ ? y - (bosons + fermions) / (2 * kPi * kPi) : y - bosons - fermions);
}

}  /* namespace cpu */

}  /* namespace potential */
