// Bosonic one-loop thermal function J_b(z), z = m^2/T^2, and its first three derivatives
// (thermal_functions/Cbosonic_thermal_functions.pyx). For 1e-3 < z < 1e3 the values come from the
// project's table (bosonic_interpolation_coefficients.npy: degree-8 polynomials on 12 intervals of
// x = asinh(120 z)); outside that range from the high-temperature (small z) and low-temperature
// (large z) expansions as written in the Cython module, including its sign of the low-T J_b0 and the
// factor 0.128 of the high-T J_b2.
#pragma once

#include <array>
#include <string>
#include <vector>

// The constants of BosonicJ, for the GPU's copy of J_b (ThermalTables in cuda/device_physics.cuh): the table's
// range zmin < z < zmax, x = asinh(rescaling_total z), and the constants of the high-temperature expansion.
struct BosonicJConstants {
    double zmin = 0, zmax = 0, rescaling_total = 0;
    double C0 = 0, C1 = 0, C2 = 0, C3 = 0, logAb = 0;
};

class BosonicJ {
public:
    explicit BosonicJ(const std::string& table_file);

    double J0(double z) const;
    double J1(double z) const;
    double J2(double z) const;
    double J3(double z) const;

    // For the GPU's copy: the constants, and the coefficients c0..c3 (rows 1..4 of the file, 108 values each)
    // followed by the 13 interval edges
    BosonicJConstants constants() const;
    std::vector<double> coefficients_and_edges() const;

private:
    static constexpr int kIntervals = 12, kDegree = 8;

    // k-th derivative of the table in x = asinh(120 z), from row k + 1 of the coefficient file
    double table(int k, double x) const;

    std::array<double, kIntervals + 1> edges_{};
    std::array<std::vector<double>, 4> coef_;
};
