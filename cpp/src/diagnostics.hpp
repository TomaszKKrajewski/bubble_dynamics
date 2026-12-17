// Function tables for validating the port against the Python/Cython code
// (cpp/validation/compare_functions.py): V_T and its derivatives on a (phi, T) grid, the bosonic
// thermal functions J_b (conformal model) and the primitive-variable solver on random states.
#pragma once

#include <string>

#include "config.hpp"
#include "potential.hpp"

namespace ff {

void dump_functions(const Potential& V, const Config& cfg, const std::string& path);

}  // namespace ff
