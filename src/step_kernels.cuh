// The device side of a time step of field_fluid_cuda: the lattice and the work arrays as the kernels see them,
// with their places in device memory, the row helpers and the three kernels of every step (step_part1,
// step_part2, step_part3). The kernels of the flux-corrected transport are in fct_kernels.cuh. Included by
// gpu_simulation.cu alone, which describes how the step is divided among the kernels and launches them.
#pragma once

#include "device_physics.cuh"
#include "evolution.hpp"  // Scheme, Fct

namespace ffcuda {

namespace {

// ------------------------------------------------------------------------------------------------
// Device data
// ------------------------------------------------------------------------------------------------

// The lattice arrays in their order in device memory, N + 1 values each (lattice_arrays in gpu_simulation.cu fills
// them, device_lattice points DevLattice at them): r, rp, mass, sources, kinetic, deriv_plus, deriv_minus, the
// advection matrix (diagonal, upper, lower entries) and the Laplacian (upper, lower entries), the matrices of
// matrices_high_order.py and matrices_field.py.
enum LatticeArray {
    kR, kRp, kMass, kSources, kKinetic, kDerivPlus, kDerivMinus,
    kAdvDiag, kAdvUp, kAdvDown,
    kLaplUp, kLaplDown,
    kLatticeArrays
};

struct DevLattice {
    int N = 0;
    double dt = 0, hdt = 0;   // hdt = 0.5 * dt, as in the C++ loop
    const double* r = nullptr;
    const double* rp = nullptr;    // evaluate_psi weights
    const double* mass = nullptr;
    const double* src = nullptr;   // sources
    const double* kin = nullptr;   // kinetic
    const double* dp = nullptr;    // deriv_plus
    const double* dm = nullptr;    // deriv_minus
    const double* ad = nullptr;    // advection matrix: diagonal, upper (j+1), lower (j-1)
    const double* au = nullptr;
    const double* al = nullptr;
    const double* lu = nullptr;    // Laplacian: upper, lower
    const double* ll = nullptr;
};

struct DevWork {
    // state after the last completed step (high order = low order there), in snapshot order
    double *phi, *phidot, *psi, *v, *T, *P, *tau, *Z;
    // high order: field at t + dt/2 and t + dt, new phidot and its average, T, P, v at t + dt/2
    double *phi_half, *phi_end, *phidot_new, *phidot_mean, *TH, *PH, *vH;
    // low order: T, P, v at t; tau, Z at t + dt; sources
    double *TL, *PL, *vL, *tauL, *ZL, *GtL, *GzL;
    // source correction: T, P, v averaged over t and t + dt
    double *Tmid, *Pmid, *vmid;
    // flux correction (centred_fluxes only): rows of KL times the fluxes tau + P and Z at t, and
    // these fluxes averaged over t and t + dt
    double *advTL, *advZL, *Ftm, *FZm;
    // fct: tau, Z of the low-order step; per edge e (nodes e, e + 1): acoustic dissipation and the
    // antidiffusive fluxes; per node: Zalesak's ratios R+, R-; V_vacuum(phi) at t + dt (admissibility
    // limiter); per edge: the limited fluxes
    double *tauH, *ZH, *gacT, *gacZ, *fT, *fZ, *RpT, *RmT, *RpZ, *RmZ, *vacH, *LT, *LZ;
    double *cT, *cZ, *sigL;    // implicit_source: the gradient c of each node's source, c . low-order rate
    unsigned long long* fail;  // smallest (step, field, node) key of a non-finite value
    long long* step;           // number of the step being computed
    unsigned long long* cuts;  // edges cut by the admissibility limiter until the first failed step
};

// The work arrays in their order in device memory, N + 1 values each after the lattice arrays (device_work in
// gpu_simulation.cu points DevWork at them). The first kSnapshotArrays hold the state in snapshot order, which the
// host copies back in one piece (snapshot_fields in gpu_simulation.cu).
constexpr double* DevWork::*kWorkMembers[] = {
    &DevWork::phi,    &DevWork::phidot, &DevWork::psi,      &DevWork::v,       &DevWork::T,          &DevWork::P,
    &DevWork::tau,    &DevWork::Z,      &DevWork::phi_half, &DevWork::phi_end, &DevWork::phidot_new, &DevWork::phidot_mean,
    &DevWork::TH,     &DevWork::PH,     &DevWork::vH,       &DevWork::TL,      &DevWork::PL,         &DevWork::vL,
    &DevWork::tauL,   &DevWork::ZL,     &DevWork::GtL,      &DevWork::GzL,     &DevWork::Tmid,       &DevWork::Pmid,
    &DevWork::vmid,   &DevWork::advTL,  &DevWork::advZL,    &DevWork::Ftm,     &DevWork::FZm,        &DevWork::tauH,
    &DevWork::ZH,     &DevWork::gacT,   &DevWork::gacZ,     &DevWork::fT,      &DevWork::fZ,         &DevWork::RpT,
    &DevWork::RmT,    &DevWork::RpZ,    &DevWork::RmZ,      &DevWork::vacH,    &DevWork::LT,         &DevWork::LZ,
    &DevWork::cT,     &DevWork::cZ,     &DevWork::sigL};
constexpr int kWorkArrays = static_cast<int>(sizeof(kWorkMembers) / sizeof(kWorkMembers[0]));
constexpr int kSnapshotArrays = 8;

// Whether kWorkMembers names each work array of DevWork once: no member twice, and as many as DevWork has
// besides its three control words (fail, step, cuts)
constexpr bool each_work_array_once() {
    for (int a = 0; a < kWorkArrays; ++a)
        for (int b = 0; b < a; ++b)
            if (kWorkMembers[a] == kWorkMembers[b]) return false;
    return sizeof(DevWork) == (kWorkArrays + 3) * sizeof(double*);
}
static_assert(each_work_array_once(), "kWorkMembers must name each work array of DevWork once");
static_assert(kWorkMembers[0] == &DevWork::phi && kWorkMembers[1] == &DevWork::phidot &&
                  kWorkMembers[2] == &DevWork::psi && kWorkMembers[3] == &DevWork::v && kWorkMembers[4] == &DevWork::T &&
                  kWorkMembers[5] == &DevWork::P && kWorkMembers[6] == &DevWork::tau && kWorkMembers[7] == &DevWork::Z,
              "the state first, in the order of snapshot_fields (gpu_simulation.cu)");

constexpr unsigned long long kNoFailure = ~0ULL;

// ------------------------------------------------------------------------------------------------
// Row helpers (the loop bodies of cpp/src/evolution.cpp for one node j, 0 <= j <= N-1)
// ------------------------------------------------------------------------------------------------

struct Arr {
    const double* a;
    __device__ double operator()(int i) const { return a[i]; }
};

// evaluate_psi: finite-element derivative of f at node j
template <class F>
__device__ __forceinline__ double psi_row(const DevLattice& L, const F& f, int j) {
    const int N = L.N;
    const double* r = L.r;
    if (j == 0) return L.dm[1] * (f(1) - f(0)) * (L.rp[0] - r[0]) / (r[1] - r[0]);
    if (j == N - 1) return L.dp[N - 1] * (f(N - 1) - f(N - 2)) * (r[N] - L.rp[N - 1]) / (r[N] - r[N - 1]);
    return (L.dp[j] * (f(j) - f(j - 1)) * (r[j + 1] - L.rp[j]) / (r[j + 1] - r[j]) +
            L.dm[j + 1] * (f(j + 1) - f(j)) * (L.rp[j] - r[j]) / (r[j + 1] - r[j]));
}

// update_phidot: new phidot at node j (field phi(i), friction treated implicitly)
template <class Pot, class F>
__device__ double phidot_row(const DevLattice& L, const Pot& V, double eta, int j, const F& phi, double phidot,
                             double psi, double v, double T) {
    const int N = L.N;
    const double dt = L.dt;
    double lapl;
    if (j == 0)
        lapl = (L.lu[0] * (phi(1) - phi(0)) - eta * gam(v) * v * L.kin[0] * psi) / L.kin[0];
    else if (j == N - 1)
        lapl = (L.ll[j] * (phi(j) - phi(j - 1)) - eta * gam(v) * v * L.kin[j] * psi) / L.kin[j];
    else
        lapl = (L.lu[j] * (phi(j + 1) - phi(j)) + L.ll[j] * (phi(j) - phi(j - 1)) - eta * gam(v) * v * L.kin[j] * psi) /
               L.kin[j];
    return (ipow(1 + 0.5 * dt * eta * gam(v), -1) *
            ((1 - 0.5 * dt * eta * gam(v)) * phidot - dt * (V.dVTdphi(phi(j), T) - lapl)));
}

// low_order_advection: row j of KL = -(KH + D) for the velocity v
__device__ __forceinline__ void low_order_row(const DevLattice& L, const double* v, int j, double& KLl, double& KLd,
                                              double& KLu) {
    const int N = L.N;
    // KH: high-order advection matrix times the velocity of the neighbouring node (0 where unset)
    auto KHl = [&](int i) { return (i >= 1 && i <= N - 1) ? -L.al[i] * v[i - 1] : 0.0; };
    auto KHd = [&](int i) { return (i <= N - 1) ? -L.ad[i] * v[i] : 0.0; };
    auto KHu = [&](int i) { return (i <= N - 2) ? -L.au[i] * v[i + 1] : 0.0; };
    // std::max({a, b, c}): the first of the largest
    auto max3 = [](double a, double b, double c) {
        double m = a;
        if (m < b) m = b;
        if (m < c) m = c;
        return m;
    };
    double Dl = 0.0, Dd, Du = 0.0;
    if (j == 0) {
        Du = max3(0.0, -KHu(0), -KHl(1));
        Dd = -Du;
    } else if (j == N - 1) {
        Dl = max3(0.0, -KHl(N - 1), -KHu(N - 2));
        Dd = -Dl;
    } else {
        Dl = max3(0.0, -KHl(j), -KHu(j - 1));
        Du = max3(0.0, -KHu(j), -KHl(j + 1));
        Dd = -Dl - Du;
    }
    KLl = -(KHl(j) + Dl);
    KLd = -(KHd(j) + Dd);
    KLu = -(KHu(j) + Du);
}

// ------------------------------------------------------------------------------------------------
// Kernels
// ------------------------------------------------------------------------------------------------

// Kernel 1, 2 (N + 1) threads. Threads 0..N: low-order T, P, v at t (update_Tpv of the low-order
// solution). Threads N+1..2N+1, node j: the high-order part of the C++ step up to phi at t + dt.
template <class Pot>
__global__ void step_part1(DevLattice L, DevWork W, Pot V, double eta) {
    const int N = L.N;
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t == 0) *W.step += 1;
    if (t <= N) {
        const int j = t;
        double T = W.T[j], P = W.P[j], v = W.v[j];
        if (j < N) tauZphi2Tpv(V, W.tau[j], W.Z[j], W.phi[j], T, P, v);
        W.TL[j] = T;
        W.PL[j] = P;
        W.vL[j] = v;
        return;
    }
    const int j = t - (N + 1);
    if (j > N) return;
    const double hdt = L.hdt;
    const double phi_j = W.phi[j];
    const double phidot_j = W.phidot[j];
    const double phi_half = phi_j + hdt * phidot_j;  // phi_H += hdt * phidot_H
    double TH = W.T[j], PH = W.P[j], vH = W.v[j];
    double phidot_new = phidot_j;
    if (j < N) {
        // psi_H, q_H, fluxes (evaluate_psi, evaluate_fluxes) and ho_update_taudot / ho_update_Zdot
        const double psi = psi_row(L, Arr{W.phi}, j);
        const double q = psi_row(L, Arr{W.P}, j);
        auto Ftau = [&](int i) { return (W.tau[i] + W.P[i]) * W.v[i]; };
        auto FZ = [&](int i) { return W.Z[i] * W.v[i]; };
        const double v = W.v[j];
        const double dV = V.dVTdphi(phi_j, W.T[j]);
        const double dphidt = (j == N - 1) ? 0.0 : phidot_j;  // the last row uses phidot = 0
        const double Gt = L.src[j] * Gf_tau(dV, eta, dphidt, psi, v);
        const double Gz = L.src[j] * (Gf_Z(dV, eta, dphidt, psi, v) - q);
        double taudot, Zdot;
        if (j == 0) {
            taudot = (L.ad[0] * Ftau(0) + L.au[0] * Ftau(1) + Gt) / L.mass[0];
            Zdot = ((L.ad[0] * FZ(0) + L.au[0] * FZ(1) + Gz) / L.mass[0]);
        } else if (j == N - 1) {
            taudot = (L.al[j] * Ftau(j - 1) + L.ad[j] * Ftau(j) + Gt) / L.mass[j];
            Zdot = ((L.al[j] * FZ(j - 1) + L.ad[j] * FZ(j) + Gz) / L.mass[j]);
        } else {
            taudot = (L.al[j] * Ftau(j - 1) + L.ad[j] * Ftau(j) + L.au[j] * Ftau(j + 1) + Gt) / L.mass[j];
            Zdot = ((L.al[j] * FZ(j - 1) + L.ad[j] * FZ(j) + L.au[j] * FZ(j + 1) + Gz) / L.mass[j]);
        }
        // tau, Z at the half step (temporary) and T, P, v there
        const double tau_temp = W.tau[j] - hdt * taudot;
        const double Z_temp = W.Z[j] - hdt * Zdot;
        tauZphi2Tpv(V, tau_temp, Z_temp, phi_half, TH, PH, vH);
        // update_phidot with the field at the half step, then psi of that field
        auto phi_h = [&](int i) { return W.phi[i] + hdt * W.phidot[i]; };
        phidot_new = phidot_row(L, V, eta, j, phi_h, phidot_j, psi, vH, TH);
        W.psi[j] = psi_row(L, phi_h, j);
    }
    W.phi_half[j] = phi_half;
    W.phidot_new[j] = phidot_new;
    W.phidot_mean[j] = (phidot_new + phidot_j) / 2;
    W.phi_end[j] = phi_half + hdt * phidot_new;  // phi_H += hdt * phidot_H
    W.TH[j] = TH;
    W.PH[j] = PH;
    W.vH[j] = vH;
}

// Kernel 2, N + 1 threads: low-order tau, Z derivatives with the up-winded matrix, two half steps
// of tau and Z, and T, P, v of that solution at t + dt (first part of the source correction and,
// with centred_fluxes, of the flux correction). With implicit_source the gradient c of the node's
// source, and the stiff mode of the low-order step stopped at the balance of its source and fluxes
// (with sigma_vacuum, sigma_lo includes the change of V_vacuum(phi), as in evolution.cpp).
template <class Pot>
__global__ void step_part2(DevLattice L, DevWork W, Pot V, double eta, Scheme S) {
    const int N = L.N;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j > N) return;
    const double hdt = L.hdt;
    const double TL = W.TL[j], PL = W.PL[j], vL = W.vL[j];
    double Gt = 0.0, Gz = 0.0, taudot = 0.0, Zdot = 0.0;  // node N: never set in the C++ code
    double aT = 0.0, aZ = 0.0;  // row j of KL times Ftau_L and FZ_L
    if (j < N) {
        const double q = psi_row(L, Arr{W.PL}, j);       // q_L
        const double psi = psi_row(L, Arr{W.phi}, j);    // psi_L
        auto Ftau = [&](int i) { return W.tau[i] + W.PL[i]; };  // Ftau_L = tau_L + P_L
        auto FZ = [&](int i) { return W.Z[i]; };                // FZ_L = Z_L
        double KLl, KLd, KLu;
        low_order_row(L, W.vL, j, KLl, KLd, KLu);
        const double phi_j = W.phi[j];
        const double phidot_j = W.phidot[j];
        const double dV = V.dVTdphi(phi_j, TL);
        if (j == 0) {  // lo_update_taudot uses psi = 0 in the first row
            Gt = L.src[0] * Gf_tau(dV, eta, phidot_j, 0, vL);
            Gz = L.src[0] * (Gf_Z(dV, eta, phidot_j, psi, vL) - q);
            aT = KLd * Ftau(0) + KLu * Ftau(1);
            aZ = KLd * FZ(0) + KLu * FZ(1);
        } else if (j == N - 1) {
            Gt = L.src[j] * Gf_tau(dV, eta, 0, psi, vL);
            Gz = L.src[j] * (Gf_Z(dV, eta, 0, psi, vL) - q);
            aT = KLl * Ftau(j - 1) + KLd * Ftau(j);
            aZ = KLl * FZ(j - 1) + KLd * FZ(j);
        } else {
            Gt = L.src[j] * Gf_tau(dV, eta, phidot_j, psi, vL);
            Gz = L.src[j] * (Gf_Z(dV, eta, phidot_j, psi, vL) - q);
            aT = KLl * Ftau(j - 1) + KLd * Ftau(j) + KLu * Ftau(j + 1);
            aZ = KLl * FZ(j - 1) + KLd * FZ(j) + KLu * FZ(j + 1);
        }
        // ((a + b) + c) + G, the operation order of lo_update_taudot and lo_update_Zdot
        taudot = (aT + Gt) / L.mass[j];
        Zdot = (aZ + Gz) / L.mass[j];
    }
    // tau_L -= hdt * taudot_L, twice
    double tau = W.tau[j] - hdt * taudot;
    tau = tau - hdt * taudot;
    double Z = W.Z[j] - hdt * Zdot;
    Z = Z - hdt * Zdot;
    if (S.implicit_source && j < N) {  // c with the plasma at t and the field of the corrected sources (kernel 3)
        const double dphidt = (j == N - 1) ? 0.0 : W.phidot_mean[j];
        const double psi_m = W.psi[j];
        double d[4];
        V.T_derivatives(W.phi[j], TL, d);
        const TauZ c = source_gradient(potential::TemperatureDerivatives{d[0], d[1], d[2], d[3]}, TL, vL, dphidt, psi_m, eta);
        W.cT[j] = c.tau;
        W.cZ[j] = c.Z;
        double sigma_lo = -(c.tau * taudot + c.Z * Zdot);
        if (S.sigma_vacuum) sigma_lo -= c.tau * (V.V_vacuum(W.phi_end[j]) - V.V_vacuum(W.phi[j])) / L.dt;
        W.sigL[j] = sigma_lo;
        const double z = stiff_z(c, dphidt, psi_m, L.dt);
        if (z < -1) {
            const double k = low_order_damping(z, sigma_lo, L.dt);
            tau += k * dphidt;
            Z -= k * psi_m;
        }
    }
    // T, P, v of the low-order solution at t + dt (field at t + dt), started from T_L
    double Tn = TL, Pn = PL, vn = vL;
    if (j < N) tauZphi2Tpv(V, tau, Z, W.phi_end[j], Tn, Pn, vn);
    if (S.centred_fluxes) {
        W.advTL[j] = aT;
        W.advZL[j] = aZ;
        W.Ftm[j] = 0.5 * ((W.tau[j] + PL) + (tau + Pn));  // Ftau_mid = (Ftau_L + (tau_L + P_new)) / 2
        W.FZm[j] = 0.5 * (W.Z[j] + Z);                    // FZ_mid = (FZ_L + Z_L) / 2
    }
    W.tauL[j] = tau;
    W.ZL[j] = Z;
    W.GtL[j] = Gt;
    W.GzL[j] = Gz;
    W.Tmid[j] = 0.5 * (TL + Tn);
    W.Pmid[j] = 0.5 * (PL + Pn);
    W.vmid[j] = 0.5 * (vL + vn);
}

// The end of a step at node j < N: T, P, v at t + dt from tau, Z and the new field, the new state,
// and the non-finite check.
template <class Pot>
__device__ void finish_node(const DevLattice& L, DevWork& W, const Pot& V, int j, double tau, double Z) {
    const int N = L.N;
    const double phi = W.phi_end[j];
    double T = W.TH[j], P = W.PH[j], v = W.vH[j];
    tauZphi2Tpv(V, tau, Z, phi, T, P, v);
    const double phidot = W.phidot_new[j];
    W.phi[j] = phi;
    W.phidot[j] = phidot;
    W.tau[j] = tau;
    W.Z[j] = Z;
    W.T[j] = T;
    W.P[j] = P;
    W.v[j] = v;
    // the C++ loop stops on the first non-finite tau, Z, phi, phidot, T or v (in this order)
    int field = -1;
    if (!isfinite(tau))
        field = 0;
    else if (!isfinite(Z))
        field = 1;
    else if (!isfinite(phi))
        field = 2;
    else if (!isfinite(phidot))
        field = 3;
    else if (!isfinite(T))
        field = 4;
    else if (!isfinite(v))
        field = 5;
    if (field >= 0) {
        const unsigned long long key =
            (static_cast<unsigned long long>(*W.step) * 6ULL + static_cast<unsigned long long>(field)) *
                static_cast<unsigned long long>(N) +
            static_cast<unsigned long long>(j);
        atomicMin(W.fail, key);
    }
}

// The fields that finish_node checks, in its order (field 0..5 of the failure key), for the host's message
const char* const kCheckedFields[6] = {"tau", "Z", "phi", "phidot", "T", "v"};

// fct: acoustic dissipation flux of edge e (nodes e, e + 1) for u at t: a Rusanov flux for the largest
// signal speed (|v| + c) / (1 + |v| c), less the |v| of the low-order step (v at t)
__device__ __forceinline__ double acoustic_flux(const DevLattice& L, const DevWork& W, double c, int e,
                                                const double* u) {
    const double d_ac = acoustic_coefficient(c, W.vL[e], W.vL[e + 1], L.r[e + 1]);
    return L.dt * d_ac * (u[e + 1] - u[e]);
}

// Kernel 3, N + 1 threads: corrected sources (field at t + dt/2, averaged phidot, averaged T, v, p
// and d_r p), stepped L-stably with implicit_source, with centred_fluxes also corrected fluxes (KL of
// the averaged velocity times the averaged fluxes), corrected tau and Z, T, P, v at t + dt; the new
// state; non-finite check. With fct, tau and Z with the acoustic dissipation instead, for fct_flux,
// fct_ratio, fct_limit and fct_apply.
template <class Pot>
__global__ void step_part3(DevLattice L, DevWork W, Pot V, double eta, Scheme S) {
    const Fct& F = S.fct;
    const int N = L.N;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j > N) return;
    if (j == N) {  // never evolved: the identity updates of the C++ loop
        W.phi[N] = W.phi_end[N];
        W.phidot[N] = W.phidot_new[N];
        W.tau[N] = W.tauL[N];
        W.Z[N] = W.ZL[N];
        return;
    }
    const double q = psi_row(L, Arr{W.Pmid}, j);  // q_mid
    const double phi_half = W.phi_half[j];
    const double dphidt = (j == N - 1) ? 0.0 : W.phidot_mean[j];
    const double psi = W.psi[j];
    const double Tm = W.Tmid[j], vm = W.vmid[j];
    const double dV = V.dVTdphi(phi_half, Tm);
    const double GtB = L.src[j] * Gf_tau(dV, eta, dphidt, psi, vm);
    const double GzB = L.src[j] * (Gf_Z(dV, eta, dphidt, psi, vm) - q);
    double tau = W.tauL[j] + ((-L.dt) * (GtB - W.GtL[j])) / L.mass[j];
    double Z = W.ZL[j] + ((-L.dt) * (GzB - W.GzL[j])) / L.mass[j];
    if (S.implicit_source) {
        const double cT = W.cT[j], cZ = W.cZ[j];
        const double z = stiff_z({cT, cZ}, dphidt, psi, L.dt);
        if (z < 0) {  // only a damped mode is stiff
            const double sigma0 = -(cT * W.GtL[j] + cZ * W.GzL[j]) / L.mass[j];
            const double sigma_m = -(cT * GtB + cZ * GzB) / L.mass[j];
            const double k = stiff_correction(z, sigma0, sigma_m, W.sigL[j], L.dt);
            tau += k * dphidt;
            Z -= k * psi;
        }
    }
    if (S.centred_fluxes) {
        double KLl, KLd, KLu;
        low_order_row(L, W.vmid, j, KLl, KLd, KLu);  // KL_mid
        double aT, aZ;                                 // row j of KL_mid times Ftau_mid and FZ_mid
        if (j == 0) {
            aT = KLd * W.Ftm[0] + KLu * W.Ftm[1];
            aZ = KLd * W.FZm[0] + KLu * W.FZm[1];
        } else if (j == N - 1) {
            aT = KLl * W.Ftm[j - 1] + KLd * W.Ftm[j];
            aZ = KLl * W.FZm[j - 1] + KLd * W.FZm[j];
        } else {
            aT = KLl * W.Ftm[j - 1] + KLd * W.Ftm[j] + KLu * W.Ftm[j + 1];
            aZ = KLl * W.FZm[j - 1] + KLd * W.FZm[j] + KLu * W.FZm[j + 1];
        }
        tau = tau + ((-L.dt) * (aT - W.advTL[j])) / L.mass[j];
        Z = Z + ((-L.dt) * (aZ - W.advZL[j])) / L.mass[j];
    }
    if (F.on) {
        // fct: the acoustic dissipation of edges j (added) and j - 1 (subtracted), as the two
        // passes of the C++ loop; tau, Z at t are still in W.tau, W.Z (the new state is written by
        // fct_apply). The limited fluxes follow in fct_flux, fct_ratio, fct_limit, fct_apply.
        if (F.acoustic > 0) {
            if (j < N - 1) {
                const double gT = acoustic_flux(L, W, F.acoustic, j, W.tau), gZ = acoustic_flux(L, W, F.acoustic, j, W.Z);
                W.gacT[j] = gT;
                W.gacZ[j] = gZ;
                tau += gT / L.mass[j];
                Z += gZ / L.mass[j];
            }
            if (j > 0) {
                tau -= acoustic_flux(L, W, F.acoustic, j - 1, W.tau) / L.mass[j];
                Z -= acoustic_flux(L, W, F.acoustic, j - 1, W.Z) / L.mass[j];
            }
        }
        W.tauH[j] = tau;
        W.ZH[j] = Z;
        if (F.admissible > 0) W.vacH[j] = V.V_vacuum(W.phi_end[j]);
        return;
    }
    finish_node(L, W, V, j, tau, Z);
}

}  // namespace

}  // namespace ffcuda
