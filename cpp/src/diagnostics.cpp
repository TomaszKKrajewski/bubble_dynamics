#include "diagnostics.hpp"

#include <cmath>
#include <cstdio>
#include <vector>

#include "lattice.hpp"
#include "npy.hpp"
#include "thermo.hpp"

namespace ff {

void dump_functions(const Potential& V, const Config& cfg, const std::string& path) {
    const double Tn = cfg.get_double("Tn");
    double vt = 0;
    const double phi_default = V.true_vacuum(Tn, vt) ? 2.0 * vt : cfg.get_double("vt_scan_max", 20000.);
    const double phi_max = cfg.get_double("dump_phi_max", phi_default);
    const int n_phi = static_cast<int>(cfg.get_int("dump_n_phi", 41));
    const double T_min = cfg.get_double("dump_T_min", 0.5 * Tn);
    const double T_max = cfg.get_double("dump_T_max", 1.5 * Tn);
    const int n_T = static_cast<int>(cfg.get_int("dump_n_T", 11));

    // field values: uniform grid plus a few small ones (small-mass expansions of J_b)
    std::vector<double> phis;
    for (double f : {1e-9, 1e-6, 1e-4, 1e-3}) phis.push_back(f * phi_max);
    for (int i = 0; i < n_phi; ++i) phis.push_back(phi_max * i / (n_phi - 1));
    std::vector<double> Ts;
    for (int i = 0; i < n_T; ++i) Ts.push_back(T_min + (T_max - T_min) * i / (n_T - 1));

    Vec phi, T, VT, dVTdphi, dVTdT, d2VTdphidT, d2VTdT2, d3VTdT3;
    for (double t : Ts) {
        for (double p : phis) {
            phi.push_back(p);
            T.push_back(t);
            VT.push_back(V.VT(p, t));
            dVTdphi.push_back(V.dVTdphi(p, t));
            dVTdT.push_back(V.dVTdT(p, t));
            d2VTdphidT.push_back(V.d2VTdphidT(p, t));
            d2VTdT2.push_back(V.d2VTdT2(p, t));
            d3VTdT3.push_back(V.d3VTdT3(p, t));
        }
    }

    // primitive-variable solver: states (phi, T, v) -> (tau, Z), solved from a guess 3% off
    Vec s_phi, s_tau, s_Z, s_Tguess, s_T0, s_v0, s_T, s_P, s_v;
    const double vels[] = {0.0, 0.3, -0.6, 0.95};
    int count = 0;
    for (double t : Ts) {
        for (double p : phis) {
            for (double vel : vels) {
                const double w = V.VT(p, t) - t * V.dVTdT(p, t) + (-V.VT(p, t));
                const double P = -V.VT(p, t);
                const double g2 = std::pow(gam(vel), 2);
                const double tau = w * g2 - P, Z = w * g2 * vel;
                double Tg = t * ((count++ % 2 == 0) ? 1.03 : 0.97), Pp = 0, vv = 0;
                s_phi.push_back(p);
                s_tau.push_back(tau);
                s_Z.push_back(Z);
                s_Tguess.push_back(Tg);
                s_T0.push_back(t);
                s_v0.push_back(vel);
                tauZphi2Tpv(V, tau, Z, p, Tg, Pp, vv);
                s_T.push_back(Tg);
                s_P.push_back(Pp);
                s_v.push_back(vv);
            }
        }
    }

    NpzWriter out(path);
    out.add("phi", phi);
    out.add("T", T);
    out.add("VT", VT);
    out.add("dVTdphi", dVTdphi);
    out.add("dVTdT", dVTdT);
    out.add("d2VTdphidT", d2VTdphidT);
    out.add("d2VTdT2", d2VTdT2);
    out.add("d3VTdT3", d3VTdT3);
    out.add("s_phi", s_phi);
    out.add("s_tau", s_tau);
    out.add("s_Z", s_Z);
    out.add("s_Tguess", s_Tguess);
    out.add("s_T0", s_T0);
    out.add("s_v0", s_v0);
    out.add("s_T", s_T);
    out.add("s_P", s_P);
    out.add("s_v", s_v);

    if (const auto* cbl = dynamic_cast<const ConformalBLPotential*>(&V)) {
        const BosonicThermalFunctions& J = cbl->thermal_functions();
        Vec z, J0, J1, J2, J3;
        for (int i = 0; i <= 1200; ++i) z.push_back(std::pow(10.0, -6.0 + 12.0 * i / 1200));
        for (double b : {1e-3, 1e3, 0.12 / 120, 1.2e5 / 120}) z.push_back(b);  // expansion / table edges
        for (double x : z) {
            J0.push_back(J.J0(x));
            J1.push_back(J.J1(x));
            J2.push_back(J.J2(x));
            J3.push_back(J.J3(x));
        }
        out.add("z", z);
        out.add("J0", J0);
        out.add("J1", J1);
        out.add("J2", J2);
        out.add("J3", J3);
    }
    out.close();
    std::printf("[dump] %zu potential points, %zu solver states -> %s\n", phi.size(), s_phi.size(), path.c_str());
}

}  // namespace ff
