// Thermally corrected effective potential V_T(phi, T) of the scalar, with the radiation of the light
// species included, so that the plasma has p = -V_T and e = V_T - T dV_T/dT (plasma.hpp).
#pragma once

#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "bosonic_thermal_functions.hpp"  // thermal_functions::cpu::BosonicThermalFunction

class Config;

// The bosonic thermal function J_b from the table of 12 intervals of degree 8 (thermal_functions:
// bosonic_thermal_functions_12_8.h5); the GPU's copy (device_physics.cuh) is made from it
constexpr int kThermalTableIntervals = 12, kThermalTableDegree = 8;
using BosonicThermalFunction = thermal_functions::cpu::BosonicThermalFunction<kThermalTableIntervals, kThermalTableDegree>;

// V_T and its first three temperature derivatives at fixed phi.
struct TempDerivatives {
    double V, dV_dT, d2V_dT2, d3V_dT3;
};

// The constants of the two potentials as the GPU's copies of them take them (PolynomialDevice and ConformalDevice
// in cuda/device_physics.cuh, which are built on these structs), computed by the host potentials (constants()) with
// the expressions of their own formulas, so that the GPU starts from the host's numbers.
struct PolynomialConstants {
    double g = 0, T0sq = 0, dl = 0, lam = 0, a_rad = 0;  // gamma, T0^2, delta, lambda, a = pi^2 g*/90
};
struct ConformalConstants {
    double nZp = 0, log_s = 0, nb = 0, nf = 0;  // log_s: log of the renormalisation scale M_BL^2 / (4 gBL^2)
    double kPi2 = 0, kPi4 = 0;                  // std::pow(pi, 2), std::pow(pi, 4)
    double c_MZ = 0, c_dMZ = 0;                 // M_Z'^2 = c_MZ phi^2, d M_Z'^2 / dphi = c_dMZ phi
    double c_V0 = 0, c_dV0 = 0;                 // nZp gBL^4 / (4 pi^2) and nZp gBL^4 / pi^2: V0 and dV0/dphi
    bool consistent = false;                    // consistent_eos
};
struct ModelConstants {
    enum Kind { kPolynomial, kConformal } kind = kPolynomial;
    PolynomialConstants polynomial;  // kPolynomial
    ConformalConstants conformal;    // kConformal, and its bosonic thermal function
    const BosonicThermalFunction* bosonic_thermal_function = nullptr;  //   (the GPU copies its table)
};

class Potential {
public:
    virtual ~Potential() = default;
    virtual double V(double phi, double T) const = 0;
    virtual double dV_dphi(double phi, double T) const = 0;
    virtual TempDerivatives T_derivatives(double phi, double T) const = 0;
    // V_T(phi, 0), the vacuum energy: the plasma's pressure tends to -V_vacuum(phi) as T -> 0.
    virtual double V_vacuum(double phi) const = 0;
    // The broken-phase minimum when it is known in closed form (otherwise the bounce searches for it).
    virtual std::optional<double> broken_minimum(double /*T*/) const { return std::nullopt; }
    virtual std::string describe() const = 0;
    // For the GPU's copy of the potential (field_fluid_cuda)
    virtual ModelConstants constants() const = 0;
};

// The potential named by "model": conformal_BL (Cpotential.pyx) or polynomial
// (verification/Cpotential.pyx), with the parameters of the configuration.
std::unique_ptr<Potential> make_potential(const Config& cfg);
