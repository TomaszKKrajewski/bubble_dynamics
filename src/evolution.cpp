#include "evolution.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "step_formulas.hpp"
#include "thermodynamics/equation_of_state.hpp"

namespace {

// Energy and momentum the field passes to the plasma at one node (Cthermo.Gf_tau, Gf_Z): the force
// dV_T/dphi and the friction eta gamma (phidot + v d_r phi), times phidot (tau) and -d_r phi (Z).
struct FieldSource {
    double tau, Z;
};
FieldSource field_source(double dVTdphi, double phidot, double psi, double v, double eta) {
    const double friction = eta * lorentz_gamma(v) * (phidot + v * psi);
    return {dVTdphi * phidot + friction * phidot, -dVTdphi * psi - friction * psi};
}

// Sources G of tau and Z at nodes 0..N-1, in the code's convention (rate = (K F + G) / vol): the field's
// energy and momentum, and the pressure gradient dP in the momentum. run.py takes phidot = 0 at the
// last evolved node.
void sources(const Lattice& L, const potential::cpu::Potential& V, const Vec& phi, const Vec& phidot, const Vec& psi,
             const primitive_variables::Primitives& f, const Vec& dP, double eta, Vec& G_tau, Vec& G_Z) {
    const int N = L.N;
#pragma omp parallel for schedule(dynamic, 256) if (N > 2048)
    for (int j = 0; j < N; ++j) {
        const FieldSource s = field_source(V.dVTdphi(phi[j], f.T[j]), j == N - 1 ? 0.0 : phidot[j], psi[j], f.v[j], eta);
        G_tau[j] = -L.vol[j] * s.tau;
        G_Z[j] = -L.vol[j] * (s.Z - dP[j]);
    }
}

// phidot from t to t + dt at phi(t + dt/2) (Cevolution_functions.update_phidot):
//   phi'' = Laplacian(phi) - dV_T/dphi - eta gamma (phidot + v d_r phi),
// with the friction on phidot implicit (trapezoidal), the rest explicit.
void field_step(const Lattice& L, const potential::cpu::Potential& V, const Vec& phi, const Vec& phidot, const Vec& psi,
                const primitive_variables::Primitives& f, double eta, Vec& phidot_new) {
    const double dt = L.dt;
#pragma omp parallel for schedule(dynamic, 256) if (L.N > 2048)
    for (int j = 0; j < L.N; ++j) {
        const double g = lorentz_gamma(f.v[j]);
        const double damping = 0.5 * dt * eta * g;
        const double drift = eta * g * f.v[j] * L.vol[j] * psi[j];  // eta gamma v d_r phi, times the cell volume
        const double force = V.dVTdphi(phi[j], f.T[j]) - (L.laplacian(phi, j) - drift) / L.vol[j];
        // pow(x, -1) and pow(x, 2), not 1 / x and x * x, wherever cpp/ has them: README.md, Build
        phidot_new[j] = std::pow(1 + damping, -1) * ((1 - damping) * phidot[j] - dt * force);
    }
}

// Zalesak's limiter, one pass (fct_increments of run_fct2.py), for the fluxes f[e] of the edges
// e = 0..N-2 (step_formulas.hpp). Each flux is scaled down, in place. R_plus, R_minus: scratch.
void zalesak_limit(const Lattice& L, Vec& f, const Vec& u, Vec& R_plus, Vec& R_minus) {
    const int N = L.N;
    for (int i = 0; i < N; ++i) {
        const Ratios R = zalesak_ratios(f.data(), u.data(), L.vol.data(), i, N);
        R_plus[i] = R.plus;
        R_minus[i] = R.minus;
    }
    for (int e = 0; e < N - 1; ++e) f[e] *= zalesak_factor(f[e], R_plus.data(), R_minus.data(), e);
}

// Adds the fluxes f[e] of the edges to u (f[e] moves vol * u from node e + 1 to node e).
void add_fluxes(const Lattice& L, const Vec& f, Vec& u) {
    const int N = L.N;
    for (int j = 0; j < N; ++j) {
        double d = 0.0;
        if (j < N - 1) d += f[j];
        if (j > 0) d -= f[j - 1];
        u[j] += d / L.vol[j];
    }
}

}  // namespace

State initial_state(const potential::cpu::Potential& V, const Vec& phi, double Tn) {
    const std::size_t n = phi.size();
    State s;
    s.phi = phi;
    s.phidot.assign(n, 0.0);
    s.cons.tau.assign(n, 0.0);
    s.cons.Z.assign(n, 0.0);  // tau = w gamma^2 - P and Z = w gamma^2 v, at v = 0
    s.prim.T.assign(n, Tn);
    s.prim.P.assign(n, 0.0);
    s.prim.v.assign(n, 0.0);
    s.psi.assign(n, 0.0);
    for (std::size_t j = 0; j < n; ++j) {
        const potential::TemperatureDerivatives VT = V.T_derivatives(phi[j], Tn);
        s.prim.P[j] = thermodynamics::pressure(VT);
        s.cons.tau[j] = thermodynamics::enthalpy_density(VT, Tn) - s.prim.P[j];
    }
    return s;
}

void TimeStep::advance(State& s, double eta) {
    const int N = L.N;
    const double dt = L.dt, hdt = 0.5 * dt;

    // 1. Fluid predictor at t + dt/2 with the high-order (centred) fluxes, for the field equation.
    L.gradient(s.phi, psi);
    L.gradient(s.prim.P, dP);
    sources(L, V, s.phi, s.phidot, psi, s.prim, dP, eta, G_tau, G_Z);
    for (int j = 0; j < N; ++j) {
        F_tau[j] = (s.cons.tau[j] + s.prim.P[j]) * s.prim.v[j];
        F_Z[j] = s.cons.Z[j] * s.prim.v[j];
    }
    for (int j = 0; j < N; ++j) {
        predictor.tau[j] = s.cons.tau[j] - hdt * L.rate(L.H, F_tau, G_tau, j);
        predictor.Z[j] = s.cons.Z[j] - hdt * L.rate(L.H, F_Z, G_Z, j);
        phi_half[j] = s.phi[j] + hdt * s.phidot[j];
    }
    next.prim = s.prim;  // the solver starts from T, P, v at t
    primitive_variables::from_conserved(V, predictor, phi_half, next.prim, N);

    // 2. Field from t to t + dt: phidot in one step with phi(t + dt/2) in the predictor's plasma, but
    //    d_r phi still at t (as in run.py); phi in two half steps.
    field_step(L, V, phi_half, s.phidot, psi, next.prim, eta, next.phidot);
    L.gradient(phi_half, next.psi);
    for (int j = 0; j < N; ++j) {
        phidot_mean[j] = (next.phidot[j] + s.phidot[j]) / 2;
        next.phi[j] = phi_half[j] + hdt * next.phidot[j];
    }

    // 3. Fluid from t to t + dt with the low-order fluxes and the sources at t. run.py solves for
    //    T, P, v at t once more, which can move them by an ulp.
    start = s.prim;
    primitive_variables::from_conserved(V, s.cons, s.phi, start, N);
    L.gradient(start.P, dP);
    L.upwind_matrix(start.v, K);
    sources(L, V, s.phi, s.phidot, psi, start, dP, eta, G0_tau, G0_Z);
    // run.py takes d_r phi = 0 in the low-order tau source at r = 0
    G0_tau[0] = -L.vol[0] * field_source(V.dVTdphi(s.phi[0], start.T[0]), s.phidot[0], 0.0, start.v[0], eta).tau;
    for (int j = 0; j < N; ++j) F0_tau[j] = s.cons.tau[j] + start.P[j];  // the velocity is in K
#pragma omp parallel for schedule(dynamic, 256) if (N > 2048)
    for (int j = 0; j < N; ++j) {  // in two half steps with the same rate, as in run.py
        const double tau_rate = L.rate(K, F0_tau, G0_tau, j), Z_rate = L.rate(K, s.cons.Z, G0_Z, j);
        low_order.tau[j] = s.cons.tau[j] - hdt * tau_rate - hdt * tau_rate;
        low_order.Z[j] = s.cons.Z[j] - hdt * Z_rate - hdt * Z_rate;
        if (!scheme.implicit_source) continue;
        // c of the node's source (plasma at t, field of the source at t + dt/2), and the stiff mode of the
        // low-order step stopped at the balance of its source and fluxes
        const double phidot = j == N - 1 ? 0.0 : phidot_mean[j], psi_m = next.psi[j];
        const TauZ c =
            source_gradient(V.T_derivatives(s.phi[j], start.T[j]), start.T[j], start.v[j], phidot, psi_m, eta);
        c_tau[j] = c.tau;
        c_Z[j] = c.Z;
        sigma_lo[j] = -(c.tau * tau_rate + c.Z * Z_rate);
        if (scheme.sigma_vacuum) sigma_lo[j] -= c.tau * (V.V0(next.phi[j]) - V.V0(s.phi[j])) / dt;
        const double z = stiff_z(c, phidot, psi_m, dt);
        if (z < -1) {
            const double k = low_order_damping(z, sigma_lo[j], dt);
            low_order.tau[j] += k * phidot;
            low_order.Z[j] -= k * psi_m;
        }
    }

    // 4. Fix B: replace the sources at t by sources with phi(t + dt/2), the mean phidot, and T, P, v
    //    averaged over the low-order step; with implicit_source, stepped L-stably.
    end = start;
    primitive_variables::from_conserved(V, low_order, next.phi, end, N);
    for (int j = 0; j < N; ++j) {
        mid.T[j] = 0.5 * (start.T[j] + end.T[j]);
        mid.P[j] = 0.5 * (start.P[j] + end.P[j]);
        mid.v[j] = 0.5 * (start.v[j] + end.v[j]);
    }
    L.gradient(mid.P, dP);
    sources(L, V, phi_half, phidot_mean, next.psi, mid, dP, eta, Gm_tau, Gm_Z);
    for (int j = 0; j < N; ++j) {
        next.cons.tau[j] = low_order.tau[j] + ((-dt) * (Gm_tau[j] - G0_tau[j])) / L.vol[j];
        next.cons.Z[j] = low_order.Z[j] + ((-dt) * (Gm_Z[j] - G0_Z[j])) / L.vol[j];
        if (!scheme.implicit_source) continue;
        const double phidot = j == N - 1 ? 0.0 : phidot_mean[j], psi_m = next.psi[j];
        const double z = stiff_z({c_tau[j], c_Z[j]}, phidot, psi_m, dt);
        if (!(z < 0)) continue;  // only a damped mode is stiff
        const double sigma0 = -(c_tau[j] * G0_tau[j] + c_Z[j] * G0_Z[j]) / L.vol[j];
        const double sigma_m = -(c_tau[j] * Gm_tau[j] + c_Z[j] * Gm_Z[j]) / L.vol[j];
        const double k = stiff_correction(z, sigma0, sigma_m, sigma_lo[j], dt);
        next.cons.tau[j] += k * phidot;
        next.cons.Z[j] -= k * psi_m;
    }

    // 5. centred_fluxes: the same correction for the fluxes, with tau + P, Z and the advection matrix
    //    averaged over the step. The fluid update becomes a Heun step, which removes the sound-wave
    //    instability of forward-Euler fluxes with centred sources.
    if (scheme.centred_fluxes) {
        for (int j = 0; j < N; ++j) {
            Fm_tau[j] = 0.5 * (F0_tau[j] + (low_order.tau[j] + end.P[j]));
            Fm_Z[j] = 0.5 * (s.cons.Z[j] + low_order.Z[j]);
        }
        L.upwind_matrix(mid.v, Km);
        for (int j = 0; j < N; ++j) {
            next.cons.tau[j] += ((-dt) * (L.apply(Km, Fm_tau, j) - L.apply(K, F0_tau, j))) / L.vol[j];
            next.cons.Z[j] += ((-dt) * (L.apply(Km, Fm_Z, j) - L.apply(K, s.cons.Z, j))) / L.vol[j];
        }
    }

    // 6. fct: the antidiffusive fluxes, limited, on top of the centred low-order step.
    if (scheme.fct.on) correct_fluxes(s);

    // 7. T, P, v at t + dt, starting from the predictor's.
    primitive_variables::from_conserved(V, next.cons, next.phi, next.prim, N);
    std::swap(s, next);
}

// Stage 6 of advance() (run_fct2.py): the antidiffusive fluxes -dt (K_H F_H - K_L F_L) across each edge,
// the high-order fluxes (tau + P) v and Z v less the low-order ones, all averaged over the step, go
// through Zalesak's limiter into tau and Z. With fct.acoustic an acoustic dissipation first smooths the
// low-order solution and comes back with the antidiffusive fluxes; with fct.cap these fluxes are cut
// where the flow expands; with fct.admissible the limited fluxes are cut further where they would leave
// no plasma state. Edge e lies between nodes e and e + 1, at r_{e+1}. Needs centred_fluxes (Km, Fm_tau,
// Fm_Z, mid). The operation order is that of the test port (verification/experiments/fct_port), and with
// fct.admissible that of the prototype in verification/experiments/fct_admissible.
void TimeStep::correct_fluxes(const State& s) {
    const Fct& fct = scheme.fct;
    const int N = L.N;
    const double dt = L.dt;
    if (fct.acoustic > 0) {
        // a Rusanov flux for the largest signal speed (|v| + c) / (1 + |v| c), less the |v| that the
        // upwind step already has, acting on tau and Z at t
        const double c = fct.acoustic;
        for (int e = 0; e < N - 1; ++e) {
            const double d = acoustic_coefficient(c, start.v[e], start.v[e + 1], L.r[e + 1]);
            ac_tau[e] = dt * d * (s.cons.tau[e + 1] - s.cons.tau[e]);
            ac_Z[e] = dt * d * (s.cons.Z[e + 1] - s.cons.Z[e]);
        }
        for (int j = 0; j < N; ++j) {  // edge j adds to node j, then edge j - 1 takes from it
            if (j < N - 1) {
                next.cons.tau[j] += ac_tau[j] / L.vol[j];
                next.cons.Z[j] += ac_Z[j] / L.vol[j];
            }
            if (j > 0) {
                next.cons.tau[j] -= ac_tau[j - 1] / L.vol[j];
                next.cons.Z[j] -= ac_Z[j - 1] / L.vol[j];
            }
        }
    }
    for (int e = 0; e < N - 1; ++e) {
        // antidiffusive_matrix of cpp/: H with the high-order fluxes F v of the averaged state, the
        // low-order matrix Km of this step with the averaged fluxes F
        const auto antidiffusive = [&](const Vec& F) {
            return -dt * (L.H[e].up * (F[e + 1] * mid.v[e + 1]) - L.H[e + 1].down * (F[e] * mid.v[e]) -
                          Km[e].up * F[e + 1] + Km[e + 1].down * F[e]);
        };
        double ft = antidiffusive(Fm_tau), fz = antidiffusive(Fm_Z);
        if (fct.cap > 0) {  // expansion cap: times max(0, 1 - dv / cap) where the averaged v rises by dv
            const double cap = expansion_cap(fct.cap, mid.v[e], mid.v[e + 1]);
            ft *= cap;
            fz *= cap;
        }
        if (fct.acoustic > 0) {  // give back the acoustic dissipation
            ft -= ac_tau[e];
            fz -= ac_Z[e];
        }
        // prelimiting: no antidiffusion down the gradient of the low-order solution
        f_tau[e] = prelimit(ft, next.cons.tau[e], next.cons.tau[e + 1]);
        f_Z[e] = prelimit(fz, next.cons.Z[e], next.cons.Z[e + 1]);
    }
    zalesak_limit(L, f_tau, next.cons.tau, R_plus, R_minus);
    zalesak_limit(L, f_Z, next.cons.Z, R_plus, R_minus);
    if (fct.admissible > 0) keep_admissible();
    add_fluxes(L, f_tau, next.cons.tau);
    add_fluxes(L, f_Z, next.cons.Z);
}

// The admissibility limiter (fct.admissible = kappa; admissible_factor in step_formulas.hpp), on the
// limited fluxes f_tau, f_Z before they are added to the low-order solution next.cons.tau, next.cons.Z.
void TimeStep::keep_admissible() {
    const int N = L.N;
#pragma omp parallel for schedule(dynamic, 256) if (N > 2048)
    for (int j = 0; j < N; ++j) vac[j] = V.V0(next.phi[j]);
    // In parallel, unlike the rest of the flux correction: on one thread this loop and the one above
    // made the step on 20 threads up to 1.6 times slower (13 Dec 2026). Each edge changes only its own
    // fluxes, so the results do not depend on the threads.
    long long cuts = 0;
#pragma omp parallel for schedule(dynamic, 256) reduction(+ : cuts) if (N > 2048)
    for (int e = 0; e < N - 1; ++e) {
        const double a = admissible_factor(scheme.fct.admissible, e, N, next.cons.tau.data(), next.cons.Z.data(), vac.data(),
                                           L.vol.data(), f_tau[e], f_Z[e]);
        if (a < 1.) {
            f_tau[e] *= a;
            f_Z[e] *= a;
            ++cuts;
        }
    }
    admissible_cuts_ += cuts;
}
