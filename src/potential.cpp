#include "potential.hpp"

#include <cmath>
#include <sstream>
#include <stdexcept>

#include "config.hpp"
#include "bosonic_thermal_functions.hpp"

namespace {

const double kPi = 3.14159265358979323846;
// std::pow(x, 2), not x * x, wherever cpp/ has it: README.md, Build
const double kPi2 = std::pow(kPi, 2);
const double kPi4 = std::pow(kPi, 4);

// For z = M_Z'^2/T^2 <= kZTiny the T derivatives drop their J_b2 and J_b3 terms. Those are smaller
// than the result by z^(1/2) or less, but evaluate to 0 * inf = NaN once M_Z'^2 or z underflows
// (the high-temperature expansions of J_b2, J_b3 diverge as z -> 0).
const double kZTiny = 1e-100;

// Classically conformal U(1)_{B-L} model (Cpotential.pyx, parameters.py): Coleman-Weinberg potential
// of the Z' loop and its one-loop thermal part; nb light bosons and nf light fermions are radiation.
//
// consistent_eos = false keeps the T derivatives of Cpotential.pyx, which are not those of V_T: they
// lack the factor 1/(2 pi^2) of the radiation term (e = 52 p for massless species instead of 3 p), and
// the J_b2, J_b3 coefficients of the second and third derivative differ. true takes the derivatives
// of V_T as written. V_T and dV_T/dphi, and with them the critical bubble, are the same in both.
class ConformalBL final : public Potential {
public:
    // tables: the folder of the table of the bosonic thermal function
    ConformalBL(double gBL, double nZp, double MBL, double nb, double nf, const std::string& tables, bool consistent_eos)
        : g_(gBL), nZp_(nZp), MBL_(MBL), nb_(nb), nf_(nf), bosonic_(tables), consistent_(consistent_eos),
          log_v2_(std::log(MBL * MBL / (4 * std::pow(gBL, 2)))),  // renormalisation scale v_phi^2 = M_BL^2 / (4 g^2)
          cV0_(nZp * std::pow(gBL, 4) / (4 * kPi2)),
          cdV0_(nZp * std::pow(gBL, 4) / kPi2) {}

    double V(double phi, double T) const override {
        const double T2 = T * T;
        const double y = nZp_ * bosonic_(M2(phi) / T2) - nb_ * kPi4 / 45. - nf_ * 7 * kPi4 / 360.;
        return V0(phi) + y * (T2 * T2) / (2 * kPi * kPi);
    }

    double dV_dphi(double phi, double T) const override {
        const double T2 = T * T;
        return dV0_dphi(phi) +
               nZp_ * (T2 / (2 * kPi2)) * (8 * std::pow(g_, 2) * phi) * bosonic_.derivative<1>(M2(phi) / T2);
    }

    TempDerivatives T_derivatives(double phi, double T) const override {
        const double T2 = T * T, T3 = T2 * T, T4 = T2 * T2, T5 = T2 * T3;
        const double m2 = M2(phi), m4 = std::pow(m2, 2), m6 = std::pow(m2, 3), z = m2 / T2;
        // J_b and its derivatives
        const double J0 = bosonic_(z), J1 = bosonic_.derivative<1>(z);
        const bool massive = phi > 0 && z > kZTiny;
        const double J2 = massive ? bosonic_.derivative<2>(z) : 0., J3 = massive ? bosonic_.derivative<3>(z) : 0.;
        // J_b2 coefficient of the second derivative (Cpotential.pyx: 1/2 instead of 2) and the
        // J_b2, J_b3 coefficients of the third (9 and 1 instead of 6 and 4)
        const double J2_term = consistent_ ? nZp_ * 2 * m4 / (T2 * kPi2) * J2 : nZp_ * m4 / (2 * T2 * kPi2) * J2;
        const double c2 = consistent_ ? 6 : 9, c3 = consistent_ ? 4 : 1;

        const double V = V0(phi) + (nZp_ * J0 - nb_ * kPi4 / 45. - nf_ * 7 * kPi4 / 360.) * T4 / (2 * kPi * kPi);
        const double d1 = nZp_ * (2 * T3 / kPi2) * J0 - nZp_ * (T / kPi2) * m2 * J1;
        const double d2 = nZp_ * 6 * (T2 / kPi2) * J0 - nZp_ * m2 * (5 / kPi2) * J1 + J2_term;
        const double d3 = nZp_ * 12 * (T / kPi2) * J0 - nZp_ * (12 / (T * kPi2)) * m2 * J1 +
                          nZp_ * m4 * (c2 / (T3 * kPi2)) * J2 - nZp_ * m6 * (c3 / (T5 * kPi2)) * J3;
        return {V, minus_radiation(d1, 4 * T3), minus_radiation(d2, 12 * T2), minus_radiation(d3, 24 * T)};
    }

    // V(phi, 0) would evaluate J_b at z = infinity
    double V_vacuum(double phi) const override { return V0(phi); }

    std::string describe() const override {
        std::ostringstream s;
        s << "conformal B-L: gBL = " << g_ << ", nZp = " << nZp_ << ", MBL = " << MBL_
          << " GeV, light bosons/fermions = " << nb_ << "/" << nf_
          << (consistent_ ? ", consistent EoS (T derivatives of V_T)" : ", EoS of Cpotential.pyx");
        return s.str();
    }

    ModelConstants constants() const override {
        ModelConstants m;
        m.kind = ModelConstants::kConformal;
        ConformalConstants& c = m.conformal;
        c.nZp = nZp_;
        c.log_s = log_v2_;
        c.nb = nb_;
        c.nf = nf_;
        c.kPi2 = kPi2;
        c.kPi4 = kPi4;
        c.c_MZ = 4 * std::pow(g_, 2);   // M2
        c.c_dMZ = 8 * std::pow(g_, 2);  // dV_dphi
        c.c_V0 = cV0_;
        c.c_dV0 = cdV0_;
        c.consistent = consistent_;
        m.bosonic_thermal_function = &bosonic_;
        return m;
    }

private:
    double M2(double phi) const { return 4 * std::pow(g_, 2) * std::pow(phi, 2); }  // Z' mass squared

    double V0(double phi) const {
        if (!(phi > 0.)) return 0.;
        const double phi2 = phi * phi;
        return cV0_ * (phi2 * phi2) * (2.0 * std::log(phi) - log_v2_ - 0.5);
    }
    double dV0_dphi(double phi) const {
        if (!(phi > 0)) return 0.;
        return cdV0_ * (phi * phi) * phi * (2.0 * std::log(phi) - log_v2_);
    }

    // y minus the T derivative of the radiation term -(nb pi^4/45 + nf 7 pi^4/360) T^4/(2 pi^2), with
    // c = 4 T^3, 12 T^2, 24 T for the first, second, third derivative.
    double minus_radiation(double y, double c) const {
        const double bosons = c * nb_ * kPi4 / 45., fermions = c * nf_ * 7 * kPi4 / 360.;
        return consistent_ ? y - (bosons + fermions) / (2 * kPi * kPi) : y - bosons - fermions;
    }

    double g_, nZp_, MBL_, nb_, nf_;
    BosonicThermalFunction bosonic_;  // J_b of the Z' loop
    bool consistent_;
    double log_v2_, cV0_, cdV0_;
};

// Polynomial benchmark potential of Krajewski, Lewicki & Zych, PRD 108 (2023) 103523, Eq. (3):
// V = 1/2 gamma (T^2 - T0^2) phi^2 - 1/3 delta T phi^3 + 1/4 lambda phi^4 - a T^4, a = pi^2 g*/90.
class Polynomial final : public Potential {
public:
    Polynomial(double gamma, double T0, double delta, double lambda, double gstar)
        : g_(gamma), T0_(T0), dl_(delta), lam_(lambda), gstar_(gstar), a_(kPi * kPi / 90. * gstar) {}

    double V(double f, double T) const override {
        const double V0 = -0.5 * g_ * (T0_ * T0_) * f * f + 0.25 * lam_ * f * f * f * f;
        return V0 + (-a_ * T * T * T * T + 0.5 * g_ * T * T * f * f - dl_ * T * f * f * f / 3.);
    }
    double dV_dphi(double f, double T) const override {
        return g_ * (T * T - T0_ * T0_) * f - dl_ * T * f * f + lam_ * f * f * f;
    }
    TempDerivatives T_derivatives(double f, double T) const override {
        return {V(f, T), -4. * a_ * T * T * T + g_ * T * f * f - dl_ * f * f * f / 3., -12. * a_ * T * T + g_ * f * f,
                -24. * a_ * T};
    }
    double V_vacuum(double f) const override { return V(f, 0.); }
    std::optional<double> broken_minimum(double T) const override {
        const double disc = (dl_ * T) * (dl_ * T) - 4. * lam_ * (g_ * (T * T - T0_ * T0_));
        if (disc < 0) return std::nullopt;
        return (dl_ * T + std::sqrt(disc)) / (2. * lam_);
    }
    std::string describe() const override {
        std::ostringstream s;
        s << "polynomial: gamma = " << g_ << ", T0 = " << T0_ << ", delta = " << dl_ << ", lambda = " << lam_
          << ", g* = " << gstar_;
        return s.str();
    }
    ModelConstants constants() const override {
        ModelConstants m;
        m.polynomial = {g_, T0_ * T0_, dl_, lam_, a_};
        return m;
    }

private:
    double g_, T0_, dl_, lam_, gstar_, a_;
};

}  // namespace

std::unique_ptr<Potential> make_potential(const Config& cfg) {
    const std::string model = cfg.text("model");
    if (model == "conformal_BL")  // numbers of degrees of freedom are integers, as in Cpotential.pyx
        return std::make_unique<ConformalBL>(
            cfg.number("gBL"), static_cast<double>(cfg.integer("nZp")), cfg.number("MBL"),
            static_cast<double>(cfg.integer("numBosonDof")), static_cast<double>(cfg.integer("numFermionDof")),
            // the tables of thermal_functions, generated by the build, unless thermal_tables names another folder
            cfg.has("thermal_tables") ? cfg.path("thermal_tables") : std::string(THERMAL_FUNCTIONS_DATA_DIR),
            cfg.integer("consistent_eos", 0) != 0);
    if (model == "polynomial")
        return std::make_unique<Polynomial>(cfg.number("gamma"), cfg.number("T0"), cfg.number("delta"),
                                            cfg.number("lambda"), cfg.number("gstar"));
    throw std::runtime_error("unknown model '" + model + "' (conformal_BL or polynomial)");
}
