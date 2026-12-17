#include "evolution.hpp"

#include <algorithm>
#include <cmath>

namespace ff {

void evaluate_psi(const Lattice& L, const Vec& phi, Vec& psi) {
    const int N = L.N;
    const Vec& r = L.r;
    psi[0] = L.deriv_minus[1] * (phi[1] - phi[0]) * (L.rp[0] - r[0]) / (r[1] - r[0]);
    for (int j = 1; j < N - 1; ++j) {
        psi[j] = (L.deriv_plus[j] * (phi[j] - phi[j - 1]) * (r[j + 1] - L.rp[j]) / (r[j + 1] - r[j]) +
                  L.deriv_minus[j + 1] * (phi[j + 1] - phi[j]) * (L.rp[j] - r[j]) / (r[j + 1] - r[j]));
    }
    psi[N - 1] = L.deriv_plus[N - 1] * (phi[N - 1] - phi[N - 2]) * (r[N] - L.rp[N - 1]) / (r[N] - r[N - 1]);
}

void evaluate_fluxes(const Lattice& L, const Vec& tau, const Vec& Z, const Vec& P, const Vec& v, Vec& Ftau, Vec& FZ) {
    for (int j = 0; j < L.N; ++j) {
        Ftau[j] = (tau[j] + P[j]) * v[j];
        FZ[j] = Z[j] * v[j];
    }
}

void ho_update_taudot(const Lattice& L, const Thermo& th, const Vec& phi, const Vec& phidot, const Vec& psi,
                      const Vec& T, const Vec& v, const Vec& Ftau, Vec& taudot, Vec& Gtau) {
    const int N = L.N;
    const Mat3& a = L.adv;
    Gtau[0] = L.sources[0] * th.Gf_tau(phi[0], phidot[0], psi[0], T[0], v[0]);
    taudot[0] = (a[0][kDiag] * Ftau[0] + a[0][kUp] * Ftau[1] + Gtau[0]) / L.mass[0];
#pragma omp parallel for schedule(dynamic, 256) if (N > 4096)
    for (int j = 1; j < N - 1; ++j) {
        Gtau[j] = L.sources[j] * th.Gf_tau(phi[j], phidot[j], psi[j], T[j], v[j]);
        taudot[j] = (a[j][kDown] * Ftau[j - 1] + a[j][kDiag] * Ftau[j] + a[j][kUp] * Ftau[j + 1] + Gtau[j]) / L.mass[j];
    }
    Gtau[N - 1] = L.sources[N - 1] * th.Gf_tau(phi[N - 1], 0, psi[N - 1], T[N - 1], v[N - 1]);
    taudot[N - 1] = (a[N - 1][kDown] * Ftau[N - 2] + a[N - 1][kDiag] * Ftau[N - 1] + Gtau[N - 1]) / L.mass[N - 1];
}

void ho_update_Zdot(const Lattice& L, const Thermo& th, const Vec& phi, const Vec& phidot, const Vec& psi,
                    const Vec& T, const Vec& /*P*/, const Vec& v, const Vec& q, const Vec& FZ, Vec& Zdot, Vec& GZ) {
    const int N = L.N;
    const Mat3& a = L.adv;
    GZ[0] = L.sources[0] * (th.Gf_Z(phi[0], phidot[0], psi[0], T[0], v[0]) - q[0]);
    Zdot[0] = ((a[0][kDiag] * FZ[0] + a[0][kUp] * FZ[1] + GZ[0]) / L.mass[0]);
#pragma omp parallel for schedule(dynamic, 256) if (N > 4096)
    for (int j = 1; j < N - 1; ++j) {
        GZ[j] = L.sources[j] * (th.Gf_Z(phi[j], phidot[j], psi[j], T[j], v[j]) - q[j]);
        Zdot[j] = ((a[j][kDown] * FZ[j - 1] + a[j][kDiag] * FZ[j] + a[j][kUp] * FZ[j + 1] + GZ[j]) / L.mass[j]);
    }
    GZ[N - 1] = L.sources[N - 1] * (th.Gf_Z(phi[N - 1], 0, psi[N - 1], T[N - 1], v[N - 1]) - q[N - 1]);
    Zdot[N - 1] = ((a[N - 1][kDown] * FZ[N - 2] + a[N - 1][kDiag] * FZ[N - 1] + GZ[N - 1]) / L.mass[N - 1]);
}

void lo_update_taudot(const Lattice& L, const Thermo& th, const Vec& phi, const Vec& phidot, const Vec& psi,
                      const Vec& T, const Vec& v, const Vec& Ftau, const Mat3& KL, Vec& taudot, Vec& Gtau) {
    const int N = L.N;
    Gtau[0] = L.sources[0] * th.Gf_tau(phi[0], phidot[0], 0, T[0], v[0]);
    taudot[0] = (KL[0][kDiag] * Ftau[0] + KL[0][kUp] * Ftau[1] + Gtau[0]) / L.mass[0];
#pragma omp parallel for schedule(dynamic, 256) if (N > 4096)
    for (int j = 1; j < N - 1; ++j) {
        Gtau[j] = L.sources[j] * th.Gf_tau(phi[j], phidot[j], psi[j], T[j], v[j]);
        taudot[j] = (KL[j][kDown] * Ftau[j - 1] + KL[j][kDiag] * Ftau[j] + KL[j][kUp] * Ftau[j + 1] + Gtau[j]) / L.mass[j];
    }
    Gtau[N - 1] = L.sources[N - 1] * th.Gf_tau(phi[N - 1], 0, psi[N - 1], T[N - 1], v[N - 1]);
    taudot[N - 1] = (KL[N - 1][kDown] * Ftau[N - 2] + KL[N - 1][kDiag] * Ftau[N - 1] + Gtau[N - 1]) / L.mass[N - 1];
}

void lo_update_Zdot(const Lattice& L, const Thermo& th, const Vec& phi, const Vec& phidot, const Vec& psi,
                    const Vec& T, const Vec& /*P*/, const Vec& v, const Vec& q, const Vec& FZ, const Mat3& KL, Vec& Zdot,
                    Vec& GZ) {
    const int N = L.N;
    GZ[0] = L.sources[0] * (th.Gf_Z(phi[0], phidot[0], psi[0], T[0], v[0]) - q[0]);
    Zdot[0] = (KL[0][kDiag] * FZ[0] + KL[0][kUp] * FZ[1] + GZ[0]) / L.mass[0];
#pragma omp parallel for schedule(dynamic, 256) if (N > 4096)
    for (int j = 1; j < N - 1; ++j) {
        GZ[j] = L.sources[j] * (th.Gf_Z(phi[j], phidot[j], psi[j], T[j], v[j]) - q[j]);
        Zdot[j] = (KL[j][kDown] * FZ[j - 1] + KL[j][kDiag] * FZ[j] + KL[j][kUp] * FZ[j + 1] + GZ[j]) / L.mass[j];
    }
    GZ[N - 1] = L.sources[N - 1] * (th.Gf_Z(phi[N - 1], 0, psi[N - 1], T[N - 1], v[N - 1]) - q[N - 1]);
    Zdot[N - 1] = (KL[N - 1][kDown] * FZ[N - 2] + KL[N - 1][kDiag] * FZ[N - 1] + GZ[N - 1]) / L.mass[N - 1];
}

void update_phidot(const Lattice& L, const Thermo& th, const Vec& phi, Vec& phidot, const Vec& psi, const Vec& v,
                   const Vec& T) {
    const int N = L.N;
    const double dt = L.dt;
    const double eta = th.eta();
    const Potential& V = th.potential();
    const Mat3& lap = L.lap;
    const Vec& kin = L.kinetic;
    phidot[0] = (std::pow(1 + 0.5 * dt * eta * gam(v[0]), -1) *
                 ((1 - 0.5 * dt * eta * gam(v[0])) * phidot[0] -
                  dt * (V.dVTdphi(phi[0], T[0]) -
                        (lap[0][kUp] * (phi[1] - phi[0]) - eta * gam(v[0]) * v[0] * kin[0] * psi[0]) / kin[0])));
#pragma omp parallel for schedule(dynamic, 256) if (N > 4096)
    for (int j = 1; j < N - 1; ++j) {
        phidot[j] = (std::pow(1 + 0.5 * dt * eta * gam(v[j]), -1) *
                     ((1 - 0.5 * dt * eta * gam(v[j])) * phidot[j] -
                      dt * (V.dVTdphi(phi[j], T[j]) -
                            (lap[j][kUp] * (phi[j + 1] - phi[j]) + lap[j][kDown] * (phi[j] - phi[j - 1]) -
                             eta * gam(v[j]) * v[j] * kin[j] * psi[j]) /
                                kin[j])));
    }
    phidot[N - 1] = (std::pow(1 + 0.5 * dt * eta * gam(v[N - 1]), -1) *
                     ((1 - 0.5 * dt * eta * gam(v[N - 1])) * phidot[N - 1] -
                      dt * (V.dVTdphi(phi[N - 1], T[N - 1]) -
                            (lap[N - 1][kDown] * (phi[N - 1] - phi[N - 2]) -
                             eta * gam(v[N - 1]) * v[N - 1] * kin[N - 1] * psi[N - 1]) /
                                kin[N - 1])));
}

void update_Tpv(const Lattice& L, const Potential& V, Vec& T, Vec& P, Vec& v, const Vec& phi, const Vec& tau,
                const Vec& Z) {
    const int N = L.N;
#pragma omp parallel for schedule(dynamic, 128) if (N > 2048)
    for (int j = 0; j < N; ++j) tauZphi2Tpv(V, tau[j], Z[j], phi[j], T[j], P[j], v[j]);
}

void low_order_advection(const Lattice& L, const Vec& velocity, Mat3& KL) {
    const int N = L.N;
    const Mat3& H = L.adv;
    // KH: high-order advection matrix times the velocity of the neighbouring node
    Mat3 KH(N + 1, {0.0, 0.0, 0.0});
    KH[0][kDiag] = -H[0][kDiag] * velocity[0];
    KH[0][kUp] = -H[0][kUp] * velocity[1];
    for (int j = 1; j < N - 1; ++j) {
        KH[j][kDown] = -H[j][kDown] * velocity[j - 1];
        KH[j][kDiag] = -H[j][kDiag] * velocity[j];
        KH[j][kUp] = -H[j][kUp] * velocity[j + 1];
    }
    KH[N - 1][kDown] = -H[N - 1][kDown] * velocity[N - 2];
    KH[N - 1][kDiag] = -H[N - 1][kDiag] * velocity[N - 1];
    // D: smallest diffusion making the off-diagonal entries of KH + D non-positive
    Mat3 D(N + 1, {0.0, 0.0, 0.0});
    D[0][kUp] = std::max({0.0, -KH[0][kUp], -KH[1][kDown]});
    D[0][kDiag] = -D[0][kUp];
    for (int j = 1; j < N - 1; ++j) {
        D[j][kDown] = std::max({0.0, -KH[j][kDown], -KH[j - 1][kUp]});
        D[j][kUp] = std::max({0.0, -KH[j][kUp], -KH[j + 1][kDown]});
    }
    for (int j = 1; j < N - 1; ++j) D[j][kDiag] = -D[j][kDown] - D[j][kUp];
    D[N - 1][kDown] = std::max({0.0, -KH[N - 1][kDown], -KH[N - 2][kUp]});
    D[N - 1][kDiag] = -D[N - 1][kDown];
    KL.assign(N + 1, {0.0, 0.0, 0.0});
    for (int j = 0; j <= N; ++j)
        for (int c = 0; c < 3; ++c) KL[j][c] = -(KH[j][c] + D[j][c]);
}

void antidiffusive_matrix(const Lattice& L, const Mat3& KL, const Vec& FH, const Vec& FL, double dt, Mat3& A) {
    const int N = L.N;
    const Mat3& a = L.adv;
    A[0][kDown] = 0.;
    A[0][kDiag] = 0.;
    A[0][kUp] = -dt * (a[0][kUp] * FH[1] - a[1][kDown] * FH[0] - KL[0][kUp] * FL[1] + KL[1][kDown] * FL[0]);
    for (int j = 1; j < N - 1; ++j) {
        A[j][kDown] = -dt * (a[j][kDown] * FH[j - 1] - a[j - 1][kUp] * FH[j] - KL[j][kDown] * FL[j - 1] +
                             KL[j - 1][kUp] * FL[j]);
        A[j][kDiag] = 0.;
        A[j][kUp] = -dt * (a[j][kUp] * FH[j + 1] - a[j + 1][kDown] * FH[j] - KL[j][kUp] * FL[j + 1] +
                           KL[j + 1][kDown] * FL[j]);
    }
    A[N - 1][kDown] = -dt * (a[N - 1][kDown] * FH[N - 2] - a[N - 2][kUp] * FH[N - 1] - KL[N - 1][kDown] * FL[N - 2] +
                             KL[N - 2][kUp] * FL[N - 1]);
    A[N - 1][kDiag] = 0.;
    A[N - 1][kUp] = 0.;
}

void prelimiting(const Lattice& L, Mat3& A, const Vec& u) {
    const int N = L.N;
    if (A[0][kUp] * (u[0] - u[1]) < 0.) A[0][kUp] = 0.;
    for (int j = 1; j < N - 1; ++j) {
        if (A[j][kDown] * (u[j] - u[j - 1]) < 0.) A[j][kDown] = 0.;
        if (A[j][kUp] * (u[j] - u[j + 1]) < 0.) A[j][kUp] = 0.;
    }
    if (A[N - 1][kDown] * (u[N - 1] - u[N - 2]) < 0.) A[N - 1][kDown] = 0.;
}

}  // namespace ff
