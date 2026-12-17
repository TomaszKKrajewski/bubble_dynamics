// Thermally corrected effective potential V_T(phi, T) and its derivatives (Cpotential.pyx).
//
// V_T includes the radiation term of the light degrees of freedom, so that the equation of
// state is p = -V_T, e = V_T - T dV_T/dT (thermo.hpp).
#pragma once

#include <memory>
#include <string>

#include "config.hpp"
#include "thermal_functions.hpp"

namespace ff {

class Potential {
public:
    virtual ~Potential() = default;

    virtual double VT(double phi, double T) const = 0;
    virtual double dVTdphi(double phi, double T) const = 0;
    virtual double dVTdT(double phi, double T) const = 0;
    virtual double d2VTdphidT(double phi, double T) const = 0;
    virtual double d2VTdT2(double phi, double T) const = 0;
    virtual double d3VTdT3(double phi, double T) const = 0;

    // {VT, dVT/dT, d2VT/dT2, d3VT/dT3} at once (needed together by the primitive-variable solver).
    virtual void T_derivatives(double phi, double T, double out[4]) const {
        out[0] = VT(phi, T);
        out[1] = dVTdT(phi, T);
        out[2] = d2VTdT2(phi, T);
        out[3] = d3VTdT3(phi, T);
    }

    // Broken-phase minimum at temperature T if known in closed form (otherwise found numerically).
    virtual bool true_vacuum(double /*T*/, double& /*phi*/) const { return false; }

    virtual std::string describe() const = 0;
};

// Classically conformal U(1)_{B-L} model of the project (Cpotential.pyx, parameters.py):
// Coleman-Weinberg potential of the Z' loop plus its one-loop thermal part, other light
// species as radiation.
//
// consistent_eos: Cpotential.pyx's dVTdT, d2VTdT2, d3VTdT3 take the T derivatives of the light
// species' radiation term -(nb pi^4/45 + nf 7 pi^4/360) T^4/(2 pi^2) of Vtherm without its factor
// 1/(2 pi^2) (and d2VTdphidT adds that term although it does not depend on phi). The enthalpy
// w = -T dV_T/dT is then too large and p = -V_T, e = V_T - T dV_T/dT are inconsistent (e = 52 p
// and c_s = 0.14 for massless species). false (default) keeps Cpotential.pyx's formulas;
// true uses the derivatives of V_T as written (e = 3p, c_s^2 = 1/3 for massless species).
// true also corrects Z' terms that only the Newton-Halley step of the T, p, v solver and the
// function tables use: the J_b2 coefficient of d2VTdT2 (1/2 -> 2) and with it those of
// d3VTdT3 (9, 1 -> 6, 4), and the missing factor dM_Z'^2/dphi of the J_b2 term of d2VTdphidT.
class ConformalBLPotential : public Potential {
public:
    ConformalBLPotential(double gBL, double nZp, double MBL, int num_boson_dof, int num_fermion_dof,
                         const std::string& bosonic_table, bool consistent_eos = false);

    double VT(double phi, double T) const override;
    double dVTdphi(double phi, double T) const override;
    double dVTdT(double phi, double T) const override;
    double d2VTdphidT(double phi, double T) const override;
    double d2VTdT2(double phi, double T) const override;
    double d3VTdT3(double phi, double T) const override;
    void T_derivatives(double phi, double T, double out[4]) const override;
    std::string describe() const override;

    const BosonicThermalFunctions& thermal_functions() const { return J_; }

private:
    double V0(double phi) const;
    double dV0dphi(double phi) const;
    double Vtherm(double phi, double T) const;
    double MZp2(double phi) const;
    double dMZp2dphi(double phi) const;

    double gBL_, nZp_, MBL_;
    int num_boson_dof_, num_fermion_dof_;
    double renormScaleSq_, log_s_, nb_, nf_;
    BosonicThermalFunctions J_;
    bool consistent_;
};

// Polynomial benchmark potential of Krajewski, Lewicki & Zych, PRD 108 (2023) 103523, Eq. (3):
// V = 1/2 gamma (T^2 - T0^2) phi^2 - 1/3 delta T phi^3 + 1/4 lambda phi^4 - a T^4, a = pi^2 g*/90.
class PolynomialPotential : public Potential {
public:
    PolynomialPotential(double gamma, double T0, double delta, double lambda, double gstar);

    double VT(double phi, double T) const override;
    double dVTdphi(double phi, double T) const override;
    double dVTdT(double phi, double T) const override;
    double d2VTdphidT(double phi, double T) const override;
    double d2VTdT2(double phi, double T) const override;
    double d3VTdT3(double phi, double T) const override;
    bool true_vacuum(double T, double& phi) const override;
    std::string describe() const override;

private:
    double g_, T0_, T0sq_, dl_, lam_, gstar_, a_rad_;
};

// Builds the potential selected by "model" (conformal_BL or polynomial) and fills in model
// defaults (e.g. the M1/M2 benchmarks for model_preset).
std::unique_ptr<Potential> make_potential(Config& cfg);

}  // namespace ff
