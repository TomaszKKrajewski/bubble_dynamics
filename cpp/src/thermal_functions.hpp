// Bosonic one-loop thermal function J_b(z), z = m^2/T^2, and its first three derivatives.
//
// Translation of thermal_functions/Cbosonic_thermal_functions.pyx: for 1e-3 < z < 1e3 the values
// come from the project's piecewise-polynomial table (bosonic_interpolation_coefficients.npy, 12
// intervals in x = asinh(120 z), degree 8); outside that range from the high-temperature (small z)
// and low-temperature (large z) expansions, exactly as written in the Cython module (including its
// sign of the low-T J_b0 and the factor 0.128 of the high-T J_b2).
#pragma once

#include <array>
#include <string>
#include <vector>

namespace ff {

class BosonicThermalFunctions {
public:
    explicit BosonicThermalFunctions(const std::string& coefficient_file);

    double J0(double z) const;
    double J1(double z) const;
    double J2(double z) const;
    double J3(double z) const;

private:
    static constexpr int kP = 8;           // polynomial degree per interval
    static constexpr int kIntervals = 12;  // number of intervals

    int bisection(double x) const;
    double table(const std::vector<double>& c, int derivative, double x) const;

    std::array<double, kIntervals + 1> intervals_{};
    std::vector<double> c0_, c1_, c2_, c3_;
    double zmin_ = 0.0;
    double zmax_ = 0.0;
    double rescaling_total_ = 0.0;
};

}  // namespace ff
