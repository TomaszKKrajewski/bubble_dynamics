// The plasma as a perfect fluid with the equation of state of V_T: p = -V_T, e = V_T - T dV_T/dT,
// w = e + p. The time step evolves the conserved densities tau = w gamma^2 - p and Z = w gamma^2 v;
// the primitive variables T, p, v follow from them and phi (Csolver.pyx).
#pragma once

#include <cmath>

#include "lattice.hpp"
#include "potential/potential.hpp"
#include "step_formulas.hpp"  // lorentz_gamma, pressure_enthalpy

struct Primitives {
    Vec T, P, v;
};

// T, P, v at nodes 0..N-1 from tau, Z and phi; x.T holds the starting values of the iteration.
void solve_primitives(const potential::cpu::Potential& V, const Vec& tau, const Vec& Z, const Vec& phi, Primitives& x, int N);
