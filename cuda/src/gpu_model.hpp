// Parameters of the device potential (device_physics.cuh), computed on the host from the run
// configuration with the same expressions as the C++ constructors (cpp/src/potential.cpp,
// thermal_functions.cpp), so that the constants are the values the C++ code uses.
// Plain C++ (no CUDA headers): built by the host compiler like the C++ port.
#pragma once

#include <vector>

#include "config.hpp"

namespace ffcuda {

struct ModelParams {
    enum Kind { kPolynomial, kConformal } kind = kPolynomial;

    // PolynomialPotential: gamma, T0^2, delta, lambda, a = pi^2 g*/90
    double g = 0, T0sq = 0, dl = 0, lam = 0, a_rad = 0;

    // ConformalBLPotential
    double nZp = 0, log_s = 0, nb = 0, nf = 0, kPi2 = 0, kPi4 = 0;
    double c_MZ = 0, c_dMZ = 0, c_V0 = 0, c_dV0 = 0;
    bool consistent_eos = false;   // config key consistent_eos (see cpp/src/potential.hpp)

    // BosonicThermalFunctions: c0..c3 (108 each) and the 13 interval edges; expansion constants
    std::vector<double> table;
    double zmin = 0, zmax = 0, rescaling_total = 0;
    double C0 = 0, C1 = 0, C2 = 0, C3 = 0, logAb = 0;
};

// cfg as left by ff::make_potential (which fills in the M1/M2 preset values).
ModelParams make_model_params(const ff::Config& cfg);

}  // namespace ffcuda
