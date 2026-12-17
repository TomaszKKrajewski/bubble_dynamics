#include "potential.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

namespace ff {

namespace {
const double kPi = 3.14159265358979323846;
const double kPi2 = std::pow(kPi, 2);
const double kPi4 = std::pow(kPi, 4);
// For z = M_Z'^2 / T^2 at or below kZTiny the T-derivatives take the phi = 0 expressions. The J_b2,
// J_b3 terms this drops are smaller than the result by a factor z^(1/2) or less (1e-50 at kZTiny),
// far below rounding, but evaluating them gives 0 * inf = NaN once M_Z'^2 (or z) underflows: the
// high-T expansions of J_b2, J_b3 diverge as z -> 0 (phi below ~1e-150 GeV at T ~ 2 TeV).
const double kZTiny = 1e-100;
}  // namespace

// ---------------------------------------------------------------------------------------------
// Conformal B-L model (Cpotential.pyx). Operation order follows the Cython code.
// ---------------------------------------------------------------------------------------------

ConformalBLPotential::ConformalBLPotential(double gBL, double nZp, double MBL, int num_boson_dof,
                                           int num_fermion_dof, const std::string& bosonic_table,
                                           bool consistent_eos)
    : gBL_(gBL),
      nZp_(nZp),
      MBL_(MBL),
      num_boson_dof_(num_boson_dof),
      num_fermion_dof_(num_fermion_dof),
      J_(bosonic_table),
      consistent_(consistent_eos) {
    renormScaleSq_ = MBL * MBL / (4 * std::pow(gBL, 2));  // parameters.py: vphi2 = MBL**2 / (4 * gBL**2)
    log_s_ = std::log(renormScaleSq_);
    nb_ = num_boson_dof_ - nZp_;
    nf_ = num_fermion_dof_;
}

double ConformalBLPotential::MZp2(double phi) const { return 4 * std::pow(gBL_, 2) * std::pow(phi, 2); }
double ConformalBLPotential::dMZp2dphi(double phi) const { return 8 * std::pow(gBL_, 2) * phi; }

double ConformalBLPotential::V0(double phi) const {
    if (phi > 0.) {
        const double a = std::log(phi);
        const double b = 2.0 * a - log_s_ - 0.5;
        const double phi2 = phi * phi;
        return (nZp_ * std::pow(gBL_, 4) / (4 * kPi2)) * (phi2 * phi2) * b;
    }
    return 0.;
}

double ConformalBLPotential::dV0dphi(double phi) const {
    if (phi > 0) {
        const double phi2 = phi * phi;
        return (nZp_ * std::pow(gBL_, 4) / kPi2) * phi2 * phi * (2.0 * std::log(phi) - log_s_);
    }
    return 0.;
}

double ConformalBLPotential::Vtherm(double phi, double T) const {
    const double T2 = T * T;
    const double T4 = T2 * T2;
    double y = 0;
    y += nZp_ * J_.J0(MZp2(phi) / T2);
    y -= nb_ * kPi4 / 45.;
    y -= nf_ * 7 * kPi4 / 360.;
    return y * T4 / (2 * kPi * kPi);
}

double ConformalBLPotential::VT(double phi, double T) const { return V0(phi) + Vtherm(phi, T); }

double ConformalBLPotential::dVTdphi(double phi, double T) const {
    const double T2 = T * T;
    double y = 0;
    y += nZp_ * (T2 / (2 * kPi2)) * dMZp2dphi(phi) * J_.J1(MZp2(phi) / T2);
    return dV0dphi(phi) + y;
}

double ConformalBLPotential::dVTdT(double phi, double T) const {
    const double T2 = T * T;
    const double T3 = T2 * T;
    const double z = MZp2(phi) / T2;
    double y = 0;
    y += nZp_ * (2 * T3 / kPi2) * J_.J0(z) - nZp_ * (T / kPi2) * MZp2(phi) * J_.J1(z);
    if (consistent_) return y - (4 * T3 * nb_ * kPi4 / 45. + 4 * T3 * nf_ * 7 * kPi4 / 360.) / (2 * kPi * kPi);
    return y - 4 * T3 * nb_ * kPi4 / 45. - 4 * T3 * nf_ * 7 * kPi4 / 360.;
}

// As in Cpotential.pyx, including its radiation term (not used by the time loop); without it
// for consistent_eos.
double ConformalBLPotential::d2VTdphidT(double phi, double T) const {
    const double T2 = T * T;
    const double T3 = T2 * T;
    const double z = MZp2(phi) / T2;
    double y = 0;
    if (phi > 0 && z > kZTiny)
        y += nZp_ * dMZp2dphi(phi) * (T / kPi2) * J_.J1(z) -
             (consistent_ ? nZp_ * dMZp2dphi(phi) * MZp2(phi) / (T * kPi2) * J_.J2(z)
                          : nZp_ * MZp2(phi) / (T * kPi2) * J_.J2(z));
    else
        y += nZp_ * dMZp2dphi(phi) * (T / kPi2) * J_.J1(z);
    if (consistent_) return y;
    return y - 4 * T3 * nb_ * kPi4 / 45. - 4 * T3 * nf_ * 7 * kPi4 / 360.;
}

double ConformalBLPotential::d2VTdT2(double phi, double T) const {
    const double T2 = T * T;
    const double z = MZp2(phi) / T2;
    double y = 0;
    if (phi > 0 && z > kZTiny)
        y += nZp_ * 6 * (T2 / kPi2) * J_.J0(z) - nZp_ * MZp2(phi) * (5 / kPi2) * J_.J1(z) +
             (consistent_ ? nZp_ * 2 * std::pow(MZp2(phi), 2) / (T2 * kPi2) * J_.J2(z)
                          : nZp_ * std::pow(MZp2(phi), 2) / (2 * T2 * kPi2) * J_.J2(z));
    else
        y += nZp_ * 6 * (T2 / kPi2) * J_.J0(z) - nZp_ * MZp2(phi) * (5 / kPi2) * J_.J1(z);
    if (consistent_) return y - (12 * T2 * nb_ * kPi4 / 45. + 12 * T2 * nf_ * 7 * kPi4 / 360.) / (2 * kPi * kPi);
    return y - 12 * T2 * nb_ * kPi4 / 45. - 12 * T2 * nf_ * 7 * kPi4 / 360.;
}

double ConformalBLPotential::d3VTdT3(double phi, double T) const {
    const double T2 = T * T;
    const double T3 = T2 * T;
    const double T5 = T2 * T3;
    const double z = MZp2(phi) / T2;
    double y = 0;
    if (phi > 0 && z > kZTiny)
        y += nZp_ * 12 * (T / kPi2) * J_.J0(z) - nZp_ * (12 / (T * kPi2)) * MZp2(phi) * J_.J1(z) +
             nZp_ * std::pow(MZp2(phi), 2) * ((consistent_ ? 6 : 9) / (T3 * kPi2)) * J_.J2(z) -
             nZp_ * std::pow(MZp2(phi), 3) * ((consistent_ ? 4 : 1) / (T5 * kPi2)) * J_.J3(z);
    else
        y += nZp_ * 12 * (T / kPi2) * J_.J0(z) - nZp_ * (12 / (T * kPi2)) * MZp2(phi) * J_.J1(z);
    if (consistent_) return y - (24 * T * nb_ * kPi4 / 45. + 24 * T * nf_ * 7 * kPi4 / 360.) / (2 * kPi * kPi);
    return y - 24 * T * nb_ * kPi4 / 45. - 24 * T * nf_ * 7 * kPi4 / 360.;
}

// Same formulas as VT, dVTdT, d2VTdT2, d3VTdT3 above, with each J_b evaluated once.
void ConformalBLPotential::T_derivatives(double phi, double T, double out[4]) const {
    const double T2 = T * T;
    const double T3 = T2 * T;
    const double T4 = T2 * T2;
    const double T5 = T2 * T3;
    const double m2 = MZp2(phi);
    const double z = m2 / T2;
    const double J0 = J_.J0(z);
    const double J1 = J_.J1(z);
    double y;
    // VT = V0 + Vtherm
    y = 0;
    y += nZp_ * J0;
    y -= nb_ * kPi4 / 45.;
    y -= nf_ * 7 * kPi4 / 360.;
    out[0] = V0(phi) + y * T4 / (2 * kPi * kPi);
    // dVT/dT
    y = 0;
    y += nZp_ * (2 * T3 / kPi2) * J0 - nZp_ * (T / kPi2) * m2 * J1;
    out[1] = consistent_ ? y - (4 * T3 * nb_ * kPi4 / 45. + 4 * T3 * nf_ * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                         : y - 4 * T3 * nb_ * kPi4 / 45. - 4 * T3 * nf_ * 7 * kPi4 / 360.;
    if (phi > 0 && z > kZTiny) {
        const double J2 = J_.J2(z);
        const double J3 = J_.J3(z);
        y = 0;
        y += nZp_ * 6 * (T2 / kPi2) * J0 - nZp_ * m2 * (5 / kPi2) * J1 +
             (consistent_ ? nZp_ * 2 * std::pow(m2, 2) / (T2 * kPi2) * J2 : nZp_ * std::pow(m2, 2) / (2 * T2 * kPi2) * J2);
        out[2] = consistent_ ? y - (12 * T2 * nb_ * kPi4 / 45. + 12 * T2 * nf_ * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                             : y - 12 * T2 * nb_ * kPi4 / 45. - 12 * T2 * nf_ * 7 * kPi4 / 360.;
        y = 0;
        y += nZp_ * 12 * (T / kPi2) * J0 - nZp_ * (12 / (T * kPi2)) * m2 * J1 +
             nZp_ * std::pow(m2, 2) * ((consistent_ ? 6 : 9) / (T3 * kPi2)) * J2 -
             nZp_ * std::pow(m2, 3) * ((consistent_ ? 4 : 1) / (T5 * kPi2)) * J3;
        out[3] = consistent_ ? y - (24 * T * nb_ * kPi4 / 45. + 24 * T * nf_ * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                             : y - 24 * T * nb_ * kPi4 / 45. - 24 * T * nf_ * 7 * kPi4 / 360.;
    } else {
        y = 0;
        y += nZp_ * 6 * (T2 / kPi2) * J0 - nZp_ * m2 * (5 / kPi2) * J1;
        out[2] = consistent_ ? y - (12 * T2 * nb_ * kPi4 / 45. + 12 * T2 * nf_ * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                             : y - 12 * T2 * nb_ * kPi4 / 45. - 12 * T2 * nf_ * 7 * kPi4 / 360.;
        y = 0;
        y += nZp_ * 12 * (T / kPi2) * J0 - nZp_ * (12 / (T * kPi2)) * m2 * J1;
        out[3] = consistent_ ? y - (24 * T * nb_ * kPi4 / 45. + 24 * T * nf_ * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                             : y - 24 * T * nb_ * kPi4 / 45. - 24 * T * nf_ * 7 * kPi4 / 360.;
    }
}

std::string ConformalBLPotential::describe() const {
    std::ostringstream s;
    s << "conformal B-L: gBL = " << gBL_ << ", nZp = " << nZp_ << ", MBL = " << MBL_
      << " GeV, boson/fermion dof = " << num_boson_dof_ << "/" << num_fermion_dof_;
    if (consistent_) s << ", consistent EoS (radiation T-derivatives with 1/(2 pi^2))";
    return s.str();
}

// ---------------------------------------------------------------------------------------------
// Polynomial benchmark potential (verification/Cpotential.pyx)
// ---------------------------------------------------------------------------------------------

PolynomialPotential::PolynomialPotential(double gamma, double T0, double delta, double lambda, double gstar)
    : g_(gamma), T0_(T0), T0sq_(T0 * T0), dl_(delta), lam_(lambda), gstar_(gstar), a_rad_(kPi * kPi / 90. * gstar) {}

double PolynomialPotential::VT(double field, double temp) const {
    const double V0 = -0.5 * g_ * T0sq_ * field * field + 0.25 * lam_ * field * field * field * field;
    const double Vtherm = -a_rad_ * temp * temp * temp * temp + 0.5 * g_ * temp * temp * field * field -
                          dl_ * temp * field * field * field / 3.;
    return V0 + Vtherm;
}
double PolynomialPotential::dVTdphi(double field, double T) const {
    return g_ * (T * T - T0sq_) * field - dl_ * T * field * field + lam_ * field * field * field;
}
double PolynomialPotential::dVTdT(double field, double T) const {
    return -4. * a_rad_ * T * T * T + g_ * T * field * field - dl_ * field * field * field / 3.;
}
double PolynomialPotential::d2VTdphidT(double field, double T) const { return 2. * g_ * T * field - dl_ * field * field; }
double PolynomialPotential::d2VTdT2(double field, double T) const { return -12. * a_rad_ * T * T + g_ * field * field; }
double PolynomialPotential::d3VTdT3(double /*field*/, double T) const { return -24. * a_rad_ * T; }

bool PolynomialPotential::true_vacuum(double T, double& phi) const {
    const double m2 = g_ * (T * T - T0_ * T0_);
    const double disc = (dl_ * T) * (dl_ * T) - 4. * lam_ * m2;
    if (disc < 0) return false;
    phi = (dl_ * T + std::sqrt(disc)) / (2. * lam_);
    return true;
}

std::string PolynomialPotential::describe() const {
    std::ostringstream s;
    s << "polynomial: gamma = " << g_ << ", T0 = " << T0_ << ", delta = " << dl_ << ", lambda = " << lam_
      << ", g* = " << gstar_;
    return s.str();
}

// ---------------------------------------------------------------------------------------------

std::unique_ptr<Potential> make_potential(Config& cfg) {
    const std::string model = cfg.get_string("model");
    if (model == "conformal_BL") {
        const double nZp = cfg.get_double("nZp");
        // parameters.py: num_boson_dof = numBosonDof + nZp, num_fermion_dof = numFermionDof
        const int nb = static_cast<int>(cfg.get_int("numBosonDof") + static_cast<long long>(nZp));
        const int nf = static_cast<int>(cfg.get_int("numFermionDof"));
        return std::make_unique<ConformalBLPotential>(cfg.get_double("gBL"), nZp, cfg.get_double("MBL"), nb, nf,
                                                      cfg.get_string("bosonic_table"),
                                                      cfg.get_int("consistent_eos", 0) != 0);
    }
    if (model == "polynomial") {
        // Benchmarks of the paper's Table I (verification/models.py); explicit keys override.
        const std::string preset = cfg.get_string("model_preset", "");
        if (preset == "M1" || preset == "M2") {
            auto def = [&](const char* k, double v) {
                if (!cfg.has(k)) cfg.set(k, [&] { std::ostringstream o; o.precision(17); o << v; return o.str(); }());
            };
            def("Tc", 100.0);
            def("T0", 100.0 / std::sqrt(2.0));
            def("gamma", preset == "M1" ? 1.0 / 18.0 : 2.0 / 18.0);
            def("delta", std::sqrt(10.0) / 72.0);
            def("lambda", preset == "M1" ? 10.0 / 648.0 : 5.0 / 648.0);
            def("Tn", preset == "M1" ? 86.0 : 80.0);
            def("gstar", 34.25);
        } else if (!preset.empty()) {
            throw std::runtime_error("unknown model_preset '" + preset + "' (M1 or M2)");
        }
        return std::make_unique<PolynomialPotential>(cfg.get_double("gamma"), cfg.get_double("T0"),
                                                     cfg.get_double("delta"), cfg.get_double("lambda"),
                                                     cfg.get_double("gstar"));
    }
    throw std::runtime_error("unknown model '" + model + "' (conformal_BL or polynomial)");
}

}  // namespace ff
