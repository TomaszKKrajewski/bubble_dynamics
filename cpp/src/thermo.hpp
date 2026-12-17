// Equation of state and friction sources (Cthermo.pyx), and the primitive-variable solver
// (Csolver.pyx): T, p, v from the conserved variables tau = w gamma^2 - p, Z = w gamma^2 v.
#pragma once

#include <cmath>

#include "potential.hpp"

namespace ff {

inline double gam(double v) { return 1 / std::sqrt(1 - v * v); }

class Thermo {
public:
    Thermo(const Potential& V, double eta) : V_(V), eta_(eta) {}

    const Potential& potential() const { return V_; }
    double eta() const { return eta_; }

    double p(double phi, double T) const { return -V_.VT(phi, T); }
    double eps(double phi, double T) const { return V_.VT(phi, T) - T * V_.dVTdT(phi, T); }
    double w(double phi, double T) const { return eps(phi, T) + p(phi, T); }

    // Friction sources (Cthermo.Gf_tau, Cthermo.Gf_Z).
    double Gf_tau(double phi, double dphidt, double dphidr, double T, double v) const {
        return V_.dVTdphi(phi, T) * dphidt + eta_ * gam(v) * (dphidt + v * dphidr) * dphidt;
    }
    double Gf_Z(double phi, double dphidt, double dphidr, double T, double v) const {
        return -V_.dVTdphi(phi, T) * dphidr - eta_ * gam(v) * (dphidt + v * dphidr) * dphidr;
    }

private:
    const Potential& V_;
    double eta_;
};

// Csolver.tauZphi2Tpv_new: Newton-Halley iteration for T of
//   tau + p(phi, T) - (w + sqrt(w^2 + 4 Z^2))/2 = 0,
// started from the value in T (at most 100 iterations, |dT| <= 1.11e-16 + 1.48e-8 |T|);
// then P = p(phi, T) and v = Z / (tau + P).
void tauZphi2Tpv(const Potential& V, double tau, double Z, double phi, double& T, double& P, double& v);

}  // namespace ff
