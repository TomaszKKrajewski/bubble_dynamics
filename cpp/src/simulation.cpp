#include "simulation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

#include "evolution.hpp"
#include "npy.hpp"

namespace ff {

InitialState make_initial_state(const Thermo& th, const Vec& phi, double Tn) {
    const std::size_t n = phi.size();
    InitialState s;
    s.phi = phi;
    s.T.assign(n, Tn);
    s.v.assign(n, 0.0);
    s.P.resize(n);
    s.tau.resize(n);
    s.Z.resize(n);
    for (std::size_t j = 0; j < n; ++j) {
        const double g2 = std::pow(gam(s.v[j]), 2);
        s.P[j] = th.p(phi[j], s.T[j]);
        s.tau[j] = th.w(phi[j], s.T[j]) * g2 - s.P[j];
        s.Z[j] = th.w(phi[j], s.T[j]) * g2 * s.v[j];
    }
    return s;
}

std::vector<EtaSwitch> parse_eta_schedule(const std::string& text, double dt, long long nsteps) {
    std::vector<EtaSwitch> out;
    std::string item;
    auto take = [&](const std::string& it) {
        const std::size_t colon = it.find(':');
        auto number = [&](const std::string& s) {
            std::size_t used = 0;
            double x = 0;
            try {
                x = std::stod(s, &used);
            } catch (const std::exception&) {
                used = 0;
            }
            if (s.empty() || used != s.size() || !std::isfinite(x))
                throw std::runtime_error("eta_schedule: expected t:eta, got '" + it + "'");
            return x;
        };
        if (colon == std::string::npos) throw std::runtime_error("eta_schedule: expected t:eta, got '" + it + "'");
        const double t = number(it.substr(0, colon));
        const double eta = number(it.substr(colon + 1));
        if (t < 0) throw std::runtime_error("eta_schedule: negative time in '" + it + "'");
        if (eta < 0) throw std::runtime_error("eta_schedule: negative eta in '" + it + "'");
        const long long step = std::llround(t / dt);
        if (step > nsteps)
            throw std::runtime_error("eta_schedule: '" + it + "' is after the end of the run (t_max = " +
                                     std::to_string(static_cast<double>(nsteps) * dt) + ")");
        if (!out.empty() && step < out.back().step)
            throw std::runtime_error("eta_schedule: times must not decrease ('" + it + "')");
        out.push_back({step, eta});
    };
    for (const char c : text + ",") {
        if (c == ',' || c == ' ' || c == '\t') {
            if (!item.empty()) take(item);
            item.clear();
        } else {
            item += c;
        }
    }
    return out;
}

std::string describe_eta_schedule(const std::vector<EtaSwitch>& sw, double dt) {
    auto one = [&](const EtaSwitch& s) {
        char buf[96];
        std::snprintf(buf, sizeof buf, "eta = %g GeV from step %lld (t = %g)", s.eta, s.step,
                      static_cast<double>(s.step) * dt);
        return std::string(buf);
    };
    std::string d = std::to_string(sw.size()) + (sw.size() == 1 ? " switch: " : " switches: ");
    for (std::size_t i = 0; i < sw.size(); ++i) {
        if (i == 3 && sw.size() > 4) {
            d += ", ..., " + one(sw.back());
            break;
        }
        d += (i ? ", " : "") + one(sw[i]);
    }
    return d;
}

namespace {

void write_snapshot(const std::string& path, const Lattice& L, double t, const Vec& phi, const Vec& phidot,
                    const Vec& psi, const Vec& v, const Vec& T, const Vec& P, const Vec& tau, const Vec& Z) {
    const std::size_t n = L.r.size();
    Vec xi(n), ones(n, 1.0);
    for (std::size_t j = 0; j < n; ++j) xi[j] = L.r[j] / t;
    NpzWriter w(path);
    w.add("r", L.r);
    w.add("xi", xi);
    w.add("phi", phi);
    w.add("phidot", phidot);
    w.add("psi", psi);
    w.add("v", v);
    w.add("T", T);
    w.add("P", P);
    w.add("tau", tau);
    w.add("Z", Z);
    // run.py saves its flux-limiter coefficients, which stay 1 (the limiter loop is disabled)
    for (const char* name : {"limiter1_m", "limiter1_0", "limiter1_p", "limiter2_m", "limiter2_0", "limiter2_p"})
        w.add(name, ones);
    w.close();
}

int first_nonfinite(const Vec& a, int n) {
    for (int j = 0; j < n; ++j)
        if (!std::isfinite(a[j])) return j;
    return -1;
}

}  // namespace

RunStats run_simulation(const Lattice& L, const Thermo& th0, const InitialState& init, const RunSettings& rs) {
    const Potential& V = th0.potential();
    // eta_schedule: the equation of state and sources with eta of each switch (th0 before the first)
    std::vector<Thermo> th_switch;
    th_switch.reserve(rs.eta_switches.size());
    for (const EtaSwitch& s : rs.eta_switches) th_switch.emplace_back(V, s.eta);
    const Thermo* th_now = &th0;
    std::size_t next_switch = 0;
    const int N = L.N;
    const std::size_t n = static_cast<std::size_t>(N) + 1;
    const double dt = L.dt;
    const double hdt = 0.5 * dt;  // run.py: "0.5 * dt * x" is (0.5 * dt) * x

    // ---- run.py: initial values ----
    Vec phi_H = init.phi, tau_H = init.tau, Z_H = init.Z;
    Vec T_H = init.T, v_H = init.v, P_H = init.P;
    Vec q_H(n, 0.0), phidot_H(n, 0.0), psi_H(n, 0.0);
    Vec phi_L = init.phi, tau_L = init.tau, Z_L = init.Z;
    Vec T_L = init.T, v_L = init.v, P_L = init.P;
    Vec q_L(n, 0.0), phidot_L(n, 0.0), psi_L(n, 0.0);
    Vec Ftau_H(N, 0.0), FZ_H(N, 0.0);
    Vec taudot_H(n, 0.0), Gtau_H(n, 0.0), Zdot_H(n, 0.0), GZ_H(n, 0.0);
    Vec Ftau_L(n, 0.0), FZ_L(n, 0.0);
    Vec taudot_L(n, 0.0), Gtau_L(n, 0.0), Zdot_L(n, 0.0), GZ_L(n, 0.0);
    Vec tau_temp(n, 0.0), Z_temp(n, 0.0), phidot_H_old(n, 0.0), phidot_H_mean(n, 0.0);
    Vec phi_half, psi_half, T_n, P_n, v_n, T_new, P_new, v_new;
    Vec T_mid(n, 0.0), P_mid(n, 0.0), v_mid(n, 0.0), q_mid(n, 0.0);
    Vec Gtau_B(n, 0.0), GZ_B(n, 0.0), scratch(n, 0.0);
    Mat3 KL, KL_mid;
    Vec Ftau_mid(n, 0.0), FZ_mid(n, 0.0);

    std::filesystem::create_directories(rs.output_dir);
    const long long report = rs.progress_every > 0 ? rs.progress_every : std::max(1LL, rs.nsteps / 10);
    RunStats st;
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };

    for (long long k = 0; k < rs.nsteps; ++k) {
        const double t = static_cast<double>(k) * dt;
        while (next_switch < th_switch.size() && rs.eta_switches[next_switch].step <= k)
            th_now = &th_switch[next_switch++];
        const Thermo& th = *th_now;

        // ################ HIGH ORDER ################
        evaluate_psi(L, phi_H, psi_H);
        evaluate_psi(L, P_H, q_H);
        evaluate_fluxes(L, tau_H, Z_H, P_H, v_H, Ftau_H, FZ_H);
        ho_update_taudot(L, th, phi_H, phidot_H, psi_H, T_H, v_H, Ftau_H, taudot_H, Gtau_H);
        ho_update_Zdot(L, th, phi_H, phidot_H, psi_H, T_H, P_H, v_H, q_H, FZ_H, Zdot_H, GZ_H);

        // tau, Z at the half step (temporary values); phi half step
        for (std::size_t j = 0; j < n; ++j) {
            tau_temp[j] = tau_H[j] - hdt * taudot_H[j];
            Z_temp[j] = Z_H[j] - hdt * Zdot_H[j];
            phi_H[j] += hdt * phidot_H[j];
        }

        update_Tpv(L, V, T_H, P_H, v_H, phi_H, tau_temp, Z_temp);
        evaluate_psi(L, P_H, q_H);
        evaluate_fluxes(L, tau_H, Z_H, P_H, v_H, Ftau_H, FZ_H);

        phidot_H_old = phidot_H;
        update_phidot(L, th, phi_H, phidot_H, psi_H, v_H, T_H);
        for (std::size_t j = 0; j < n; ++j) phidot_H_mean[j] = (phidot_H[j] + phidot_H_old[j]) / 2;
        evaluate_psi(L, phi_H, psi_H);
        // field and its gradient at t + dt/2, kept for the end-of-step source correction
        phi_half = phi_H;
        psi_half = psi_H;

        ho_update_taudot(L, th, phi_H, phidot_H_mean, psi_H, T_H, v_H, Ftau_H, taudot_H, Gtau_H);
        ho_update_Zdot(L, th, phi_H, phidot_H_mean, psi_H, T_H, P_H, v_H, q_H, FZ_H, Zdot_H, GZ_H);

        for (std::size_t j = 0; j < n; ++j) phi_H[j] += hdt * phidot_H[j];

        // ################ LOW ORDER ################
        update_Tpv(L, V, T_L, P_L, v_L, phi_L, tau_L, Z_L);
        evaluate_psi(L, P_L, q_L);
        // low-order fluid variables at t, kept for the end-of-step source correction
        T_n = T_L;
        P_n = P_L;
        v_n = v_L;
        for (std::size_t j = 0; j < n; ++j) Ftau_L[j] = tau_L[j] + P_L[j];
        FZ_L = Z_L;

        low_order_advection(L, v_L, KL);
        evaluate_psi(L, phi_L, psi_L);
        lo_update_taudot(L, th, phi_L, phidot_L, psi_L, T_L, v_L, Ftau_L, KL, taudot_L, Gtau_L);
        lo_update_Zdot(L, th, phi_L, phidot_L, psi_L, T_L, P_L, v_L, q_L, FZ_L, KL, Zdot_L, GZ_L);

        for (std::size_t j = 0; j < n; ++j) {
            phi_L[j] += hdt * phidot_L[j];
            tau_L[j] -= hdt * taudot_L[j];
            Z_L[j] -= hdt * Zdot_L[j];
        }
        update_phidot(L, th, phi_L, phidot_L, psi_L, v_L, T_L);
        for (std::size_t j = 0; j < n; ++j) {
            phi_L[j] += hdt * phidot_L[j];
            tau_L[j] -= hdt * taudot_L[j];
            Z_L[j] -= hdt * Zdot_L[j];
        }
        // run.py also computes and prelimits the antidiffusive fluxes here; with its limiter loop
        // disabled (range(0)) they never enter the solution, so they are not computed.

        tau_H = tau_L;
        Z_H = Z_L;

        // End-of-step source correction (fix B): replace the low-order sources by sources with the
        // field at t + dt/2 and the averaged phidot, and T, v, p, d_r p of the low-order solution
        // averaged over t and t + dt.
        T_new = T_L;
        P_new = P_L;
        v_new = v_L;
        update_Tpv(L, V, T_new, P_new, v_new, phi_H, tau_L, Z_L);
        for (std::size_t j = 0; j < n; ++j) {
            T_mid[j] = 0.5 * (T_n[j] + T_new[j]);
            P_mid[j] = 0.5 * (P_n[j] + P_new[j]);
            v_mid[j] = 0.5 * (v_n[j] + v_new[j]);
        }
        evaluate_psi(L, P_mid, q_mid);
        ho_update_taudot(L, th, phi_half, phidot_H_mean, psi_half, T_mid, v_mid, Ftau_H, scratch, Gtau_B);
        ho_update_Zdot(L, th, phi_half, phidot_H_mean, psi_half, T_mid, P_mid, v_mid, q_mid, FZ_H, scratch, GZ_B);
        for (int j = 0; j < N; ++j) {
            tau_H[j] += ((-dt) * (Gtau_B[j] - Gtau_L[j])) / L.mass[j];
            Z_H[j] += ((-dt) * (GZ_B[j] - GZ_L[j])) / L.mass[j];
        }
        if (rs.centred_fluxes) {
            // End-of-step flux correction (centred_fluxes): replace the low-order fluxes at t by fluxes
            // with tau + p, Z and the advection matrix (velocity, diffusion) averaged over t and t + dt,
            // as fix B does for the sources; the fluid update becomes a Heun step. Without it the
            // fluxes are forward Euler while d_r p is centred, which amplifies sound waves in plasma
            // at rest (growth rate c_s^2 dt / (4 dr^2), 4-cell mode; see cpp/README.md).
            for (std::size_t j = 0; j < n; ++j) {
                Ftau_mid[j] = 0.5 * (Ftau_L[j] + (tau_L[j] + P_new[j]));
                FZ_mid[j] = 0.5 * (FZ_L[j] + Z_L[j]);
            }
            low_order_advection(L, v_mid, KL_mid);
            // row j of K F, in the operation order of lo_update_taudot
            auto row = [&](const Mat3& K, const Vec& F, int j) {
                if (j == 0) return K[0][kDiag] * F[0] + K[0][kUp] * F[1];
                if (j == N - 1) return K[j][kDown] * F[j - 1] + K[j][kDiag] * F[j];
                return K[j][kDown] * F[j - 1] + K[j][kDiag] * F[j] + K[j][kUp] * F[j + 1];
            };
            for (int j = 0; j < N; ++j) {
                tau_H[j] += ((-dt) * (row(KL_mid, Ftau_mid, j) - row(KL, Ftau_L, j))) / L.mass[j];
                Z_H[j] += ((-dt) * (row(KL_mid, FZ_mid, j) - row(KL, FZ_L, j))) / L.mass[j];
            }
        }

        update_Tpv(L, V, T_H, P_H, v_H, phi_H, tau_H, Z_H);
        evaluate_psi(L, P_H, q_H);
        tau_L = tau_H;
        Z_L = Z_H;
        phi_L = phi_H;
        phidot_L = phidot_H;
        T_L = T_H;
        P_L = P_H;
        v_L = v_H;
        st.steps = k + 1;

        // run.py stops on the first floating-point warning; stop here on the first non-finite value
        for (const Vec* a : {&tau_H, &Z_H, &phi_H, &phidot_H, &T_H, &v_H}) {
            const int j = first_nonfinite(*a, N);
            if (j >= 0) {
                st.ok = false;
                st.error = "non-finite value at node " + std::to_string(j) + " in step " + std::to_string(k + 1);
                break;
            }
        }
        if (!st.ok) break;

        if ((k + 1) % rs.psteps == 0 || k + 1 > rs.nsteps - rs.last_snapshots) {
            const std::string path =
                (std::filesystem::path(rs.output_dir) / ("profiles_step_new" + std::to_string(k + 1) + ".npz")).string();
            write_snapshot(path, L, t, phi_H, phidot_H, psi_H, v_H, T_H, P_H, tau_H, Z_H);
            ++st.snapshots;
        }
        if ((k + 1) % report == 0 && k + 1 < rs.nsteps) {
            const double el = elapsed();
            std::printf("[field_fluid] step %lld/%lld  %.1f s elapsed, ~%.0f s left\n", k + 1, rs.nsteps, el,
                        el / static_cast<double>(k + 1) * static_cast<double>(rs.nsteps - k - 1));
            std::fflush(stdout);
        }
    }
    st.seconds = elapsed();
    return st;
}

}  // namespace ff
