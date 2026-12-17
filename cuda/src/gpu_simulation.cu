// Time loop of run.py on the GPU: one thread per lattice node, three kernels per time step.
//
// The C++ loop (cpp/src/simulation.cpp) calls a sequence of lattice-wide routines. Here they are
// regrouped so that a kernel boundary (the only global synchronisation) falls only where a node
// needs a quantity that another node obtains from the expensive T, P, v solver:
//
//   kernel 1   low order:  T, P, v at t from tau, Z, phi                      (solver)
//              high order: psi, q, fluxes, tau/Z time derivatives, half step,
//                          T, P, v at t + dt/2                                (solver)
//                          phidot update, psi at t + dt/2, phi at t + dt
//   kernel 2   low order:  q, fluxes, up-winded advection matrix KL, sources, tau and Z at t + dt
//              source correction: T, P, v of the low-order solution at t + dt  (solver)
//              [centred_fluxes: KL times the fluxes, fluxes averaged over t and t + dt]
//   kernel 3   source correction: q of the averaged pressure, corrected sources, tau and Z at
//              t + dt; T, P, v at t + dt                                       (solver)
//              [centred_fluxes: KL of the averaged velocity times the averaged fluxes replaces
//              KL times the fluxes at t, before the solver call]
//
// Cheap neighbour values (fluxes, the half-step field, the advection matrix rows) are recomputed
// by each thread from the same inputs with the same expressions, which gives the same numbers as
// the C++ arrays. Quantities the C++ loop computes but never uses (the second high-order tau/Z
// derivatives, the low-order field and phidot updates that are overwritten at the end of the step,
// q of the final pressure) are not computed. Node N is never evolved, as in the C++ code.
#include "gpu_simulation.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "device_physics.cuh"
#include "npy.hpp"

namespace ffcuda {

namespace {

void cuda_check(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) +
                                 ") in " + what + " (gpu_simulation.cu:" + std::to_string(line) + ")");
}
#define CK(call) cuda_check((call), #call, __LINE__)

// ------------------------------------------------------------------------------------------------
// Device data
// ------------------------------------------------------------------------------------------------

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
constexpr int kLatticeArrays = 12;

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
    unsigned long long* fail;  // smallest (step, field, node) key of a non-finite value
    long long* step;           // number of the step being computed
};
constexpr int kSnapshotArrays = 8;
constexpr int kWorkArrays = 29;
constexpr unsigned long long kNoFailure = ~0ULL;
const char* const kSnapshotNames[kSnapshotArrays] = {"phi", "phidot", "psi", "v", "T", "P", "tau", "Z"};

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
// with centred_fluxes, of the flux correction).
template <class Pot>
__global__ void step_part2(DevLattice L, DevWork W, Pot V, double eta, bool centred) {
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
    // T, P, v of the low-order solution at t + dt (field at t + dt), started from T_L
    double Tn = TL, Pn = PL, vn = vL;
    if (j < N) tauZphi2Tpv(V, tau, Z, W.phi_end[j], Tn, Pn, vn);
    if (centred) {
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

// Kernel 3, N + 1 threads: corrected sources (field at t + dt/2, averaged phidot, averaged T, v, p
// and d_r p), with centred_fluxes also corrected fluxes (KL of the averaged velocity times the
// averaged fluxes), corrected tau and Z, T, P, v at t + dt; the new state; non-finite check.
template <class Pot>
__global__ void step_part3(DevLattice L, DevWork W, Pot V, double eta, bool centred) {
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
    if (centred) {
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

// ------------------------------------------------------------------------------------------------
// Host side
// ------------------------------------------------------------------------------------------------

PolynomialDevice polynomial_device(const ModelParams& m) {
    PolynomialDevice p;
    p.g = m.g;
    p.T0sq = m.T0sq;
    p.dl = m.dl;
    p.lam = m.lam;
    p.a_rad = m.a_rad;
    return p;
}

ConformalDevice conformal_device(const ModelParams& m, const double* table_device) {
    ConformalDevice c;
    c.nZp = m.nZp;
    c.log_s = m.log_s;
    c.nb = m.nb;
    c.nf = m.nf;
    c.kPi2 = m.kPi2;
    c.kPi4 = m.kPi4;
    c.c_MZ = m.c_MZ;
    c.c_dMZ = m.c_dMZ;
    c.c_V0 = m.c_V0;
    c.c_dV0 = m.c_dV0;
    c.consistent = m.consistent_eos;
    c.Jt.table = table_device;
    c.Jt.zmin = m.zmin;
    c.Jt.zmax = m.zmax;
    c.Jt.rescaling_total = m.rescaling_total;
    c.Jt.C0 = m.C0;
    c.Jt.C1 = m.C1;
    c.Jt.C2 = m.C2;
    c.Jt.C3 = m.C3;
    c.Jt.logAb = m.logAb;
    return c;
}

// CUDA objects of one run, released in any case
struct Resources {
    double* dev = nullptr;          // lattice, work arrays, thermal table
    void* ctl = nullptr;            // fail key and step counter
    double* host = nullptr;         // pinned: two snapshot slots
    unsigned long long* hfail = nullptr;  // pinned: fail key per slot
    cudaStream_t stream = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr};                            // snapshot slot copied
    cudaEvent_t seg_begin[2] = {nullptr, nullptr}, seg_end[2] = {nullptr, nullptr};  // kernels of a segment
    cudaGraphExec_t exec = nullptr;
    ~Resources() {
        if (stream) cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        for (cudaEvent_t e : {ready[0], ready[1], seg_begin[0], seg_begin[1], seg_end[0], seg_end[1]})
            if (e) cudaEventDestroy(e);
        if (stream) cudaStreamDestroy(stream);
        if (host) cudaFreeHost(host);
        if (hfail) cudaFreeHost(hfail);
        if (dev) cudaFree(dev);
        if (ctl) cudaFree(ctl);
    }
};

void write_snapshot(const std::string& path, const std::vector<double>& r, double t, const double* state,
                    std::size_t n) {
    std::vector<double> xi(n), ones(n, 1.0);
    for (std::size_t j = 0; j < n; ++j) xi[j] = r[j] / t;
    ff::NpzWriter w(path);
    w.add("r", r);
    w.add("xi", xi);
    for (int k = 0; k < kSnapshotArrays; ++k)
        w.add(kSnapshotNames[k], std::vector<double>(state + k * n, state + (k + 1) * n));
    // run.py saves its flux-limiter coefficients, which stay 1 (the limiter loop is disabled)
    for (const char* name : {"limiter1_m", "limiter1_0", "limiter1_p", "limiter2_m", "limiter2_0", "limiter2_p"})
        w.add(name, ones);
    w.close();
}

template <class Pot>
ff::RunStats run_with(const ff::Lattice& L, const Pot& V, double eta, const ff::InitialState& init,
                      const ff::RunSettings& rs, const GpuSettings& gs, Resources& res, double* dev_arrays,
                      GpuInfo& info) {
    const int N = L.N;
    const std::size_t n = static_cast<std::size_t>(N) + 1;
    const int bs = gs.block_size;

    // ---- lattice and initial state ----
    std::vector<double> h((kLatticeArrays + kWorkArrays) * n, 0.0);
    auto put = [&](int k, const std::vector<double>& a) { std::copy(a.begin(), a.end(), h.begin() + k * n); };
    put(0, L.r);
    put(1, L.rp);
    put(2, L.mass);
    put(3, L.sources);
    put(4, L.kinetic);
    put(5, L.deriv_plus);
    put(6, L.deriv_minus);
    for (std::size_t j = 0; j < n; ++j) {
        h[7 * n + j] = L.adv[j][ff::kDiag];
        h[8 * n + j] = L.adv[j][ff::kUp];
        h[9 * n + j] = L.adv[j][ff::kDown];
        h[10 * n + j] = L.lap[j][ff::kUp];
        h[11 * n + j] = L.lap[j][ff::kDown];
    }
    const int s0 = kLatticeArrays;  // snapshot arrays: phi, phidot, psi, v, T, P, tau, Z
    put(s0 + 0, init.phi);
    put(s0 + 3, init.v);
    put(s0 + 4, init.T);
    put(s0 + 5, init.P);
    put(s0 + 6, init.tau);
    put(s0 + 7, init.Z);
    CK(cudaMemcpy(dev_arrays, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice));

    DevLattice dl;
    dl.N = N;
    dl.dt = L.dt;
    dl.hdt = 0.5 * L.dt;
    const double* lat[kLatticeArrays];
    for (int k = 0; k < kLatticeArrays; ++k) lat[k] = dev_arrays + k * n;
    dl.r = lat[0];
    dl.rp = lat[1];
    dl.mass = lat[2];
    dl.src = lat[3];
    dl.kin = lat[4];
    dl.dp = lat[5];
    dl.dm = lat[6];
    dl.ad = lat[7];
    dl.au = lat[8];
    dl.al = lat[9];
    dl.lu = lat[10];
    dl.ll = lat[11];

    double* wk[kWorkArrays];
    for (int k = 0; k < kWorkArrays; ++k) wk[k] = dev_arrays + (kLatticeArrays + k) * n;
    DevWork W;
    double** slots[kWorkArrays] = {&W.phi,  &W.phidot, &W.psi,  &W.v,   &W.T,    &W.P,         &W.tau,
                                   &W.Z,    &W.phi_half, &W.phi_end, &W.phidot_new, &W.phidot_mean, &W.TH,
                                   &W.PH,   &W.vH,     &W.TL,   &W.PL,  &W.vL,   &W.tauL,      &W.ZL,
                                   &W.GtL,  &W.GzL,    &W.Tmid, &W.Pmid, &W.vmid, &W.advTL,    &W.advZL,
                                   &W.Ftm,  &W.FZm};
    for (int k = 0; k < kWorkArrays; ++k) *slots[k] = wk[k];
    W.fail = static_cast<unsigned long long*>(res.ctl);
    W.step = reinterpret_cast<long long*>(static_cast<char*>(res.ctl) + 8);
    const unsigned long long ctl_init[2] = {kNoFailure, 0ULL};
    CK(cudaMemcpy(res.ctl, ctl_init, sizeof(ctl_init), cudaMemcpyHostToDevice));

    // ---- one time step: three kernels ----
    const int grid1 = static_cast<int>((2 * n + bs - 1) / bs);
    const int grid = static_cast<int>((n + bs - 1) / bs);
    cudaStream_t stream = res.stream;
    const bool centred = rs.centred_fluxes;
    // eta is a kernel argument; eta_schedule changes it between steps (step() uses the current value)
    auto step = [&]() {
        step_part1<Pot><<<grid1, bs, 0, stream>>>(dl, W, V, eta);
        step_part2<Pot><<<grid, bs, 0, stream>>>(dl, W, V, eta, centred);
        step_part3<Pot><<<grid, bs, 0, stream>>>(dl, W, V, eta, centred);
    };
    // eta_schedule: apply the switches due at the start of step `at`; true if eta changed
    std::size_t next_switch = 0;
    auto apply_switches = [&](long long at) {
        const double before = eta;
        while (next_switch < rs.eta_switches.size() && rs.eta_switches[next_switch].step <= at)
            eta = rs.eta_switches[next_switch++].eta;
        return eta != before;
    };
    apply_switches(0);
    // a CUDA graph of graph_steps steps (fewer launches through the driver). The graph holds eta, so
    // it is captured again after each change of eta.
    const long long nsteps = rs.nsteps;
    const long long gsteps = gs.graph_steps;
    auto build_graph = [&]() {
        if (res.exec) {
            CK(cudaStreamSynchronize(stream));
            CK(cudaGraphExecDestroy(res.exec));
            res.exec = nullptr;
        }
        if (gsteps > 0 && nsteps >= gsteps) {
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            for (long long k = 0; k < gsteps; ++k) step();
            CK(cudaStreamEndCapture(stream, &graph));
            const cudaError_t e = cudaGraphInstantiate(&res.exec, graph, 0);
            cudaGraphDestroy(graph);
            CK(e);
        }
    };
    build_graph();
    auto launch = [&](long long count) {
        while (res.exec && count >= gsteps) {
            CK(cudaGraphLaunch(res.exec, stream));
            count -= gsteps;
        }
        for (; count > 0; --count) step();
        CK(cudaGetLastError());
    };

    // ---- time loop: segments between snapshots; the host writes snapshot k while the GPU computes
    // segment k + 1 ----
    const long long ps = rs.psteps;
    const long long report = rs.progress_every > 0 ? rs.progress_every : std::max(1LL, nsteps / 10);
    std::filesystem::create_directories(rs.output_dir);
    ff::RunStats st;
    const auto t0 = std::chrono::steady_clock::now();
    auto elapsed = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
    struct Pending {
        int slot;
        long long step;
        bool snapshot;
    };
    std::optional<Pending> pending;
    long long next_report = report;
    double kernel_ms = 0;  // GPU time of the kernels alone (the GPU may wait for snapshot output)
    // false when the run has failed by p.step
    auto finish = [&](const Pending& p) {
        CK(cudaEventSynchronize(res.ready[p.slot]));
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, res.seg_begin[p.slot], res.seg_end[p.slot]));
        kernel_ms += ms;
        const unsigned long long key = res.hfail[p.slot];
        if (key != kNoFailure) {
            const unsigned long long node = key % static_cast<unsigned long long>(N);
            const long long k = static_cast<long long>(key / static_cast<unsigned long long>(N) / 6ULL);
            if (k <= p.step) {
                st.ok = false;
                st.steps = k;
                st.error = "non-finite value at node " + std::to_string(node) + " in step " + std::to_string(k);
                return false;
            }
        }
        st.steps = p.step;
        if (p.snapshot) {
            const std::string path = (std::filesystem::path(rs.output_dir) /
                                      ("profiles_step_new" + std::to_string(p.step) + ".npz"))
                                         .string();
            // C++ loop: t = k * dt at the start of the step that ends here
            write_snapshot(path, L.r, static_cast<double>(p.step - 1) * L.dt,
                           res.host + static_cast<std::size_t>(p.slot) * kSnapshotArrays * n, n);
            ++st.snapshots;
        }
        if (p.step >= next_report && p.step < nsteps) {
            const double el = elapsed();
            std::printf("[field_fluid_cuda] step %lld/%lld  %.1f s elapsed, ~%.0f s left\n", p.step, nsteps, el,
                        el / static_cast<double>(p.step) * static_cast<double>(nsteps - p.step));
            std::fflush(stdout);
            while (next_report <= p.step) next_report += report;
        }
        return true;
    };

    // last_snapshots = K: the last K steps run one at a time, each followed by a snapshot
    const long long last_from = nsteps - std::max(0LL, rs.last_snapshots);
    long long launched = 0;
    int slot = 0;
    bool failed = false;
    while (launched < nsteps) {
        if (apply_switches(launched)) build_graph();
        long long target = std::min(nsteps, (launched / ps + 1) * ps);
        if (launched >= last_from)
            target = launched + 1;
        else if (target > last_from)
            target = last_from;
        // a segment ends where eta changes (the remaining switches are all after `launched`)
        if (next_switch < rs.eta_switches.size()) target = std::min(target, rs.eta_switches[next_switch].step);
        CK(cudaEventRecord(res.seg_begin[slot], stream));
        launch(target - launched);
        CK(cudaEventRecord(res.seg_end[slot], stream));
        launched = target;
        const bool snap = launched % ps == 0 || launched > last_from;
        CK(cudaMemcpyAsync(res.hfail + slot, W.fail, sizeof(unsigned long long), cudaMemcpyDeviceToHost, stream));
        if (snap)
            CK(cudaMemcpyAsync(res.host + static_cast<std::size_t>(slot) * kSnapshotArrays * n, W.phi,
                               kSnapshotArrays * n * sizeof(double), cudaMemcpyDeviceToHost, stream));
        CK(cudaEventRecord(res.ready[slot], stream));
        if (pending && !finish(*pending)) {
            failed = true;
            break;
        }
        pending = Pending{slot, launched, snap};
        slot ^= 1;
    }
    if (!failed && pending) finish(*pending);
    CK(cudaStreamSynchronize(stream));
    st.seconds = elapsed();
    info.kernel_seconds = 1e-3 * kernel_ms;
    return st;
}

// ---- device evaluation of the function tables (dump_functions_gpu) ----

template <class Pot>
__global__ void eval_potential(Pot V, const double* phi, const double* T, int m, double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    out[i] = V.VT(phi[i], T[i]);
    out[m + i] = V.dVTdphi(phi[i], T[i]);
    out[2 * m + i] = V.dVTdT(phi[i], T[i]);
    out[3 * m + i] = V.d2VTdphidT(phi[i], T[i]);
    out[4 * m + i] = V.d2VTdT2(phi[i], T[i]);
    out[5 * m + i] = V.d3VTdT3(phi[i], T[i]);
}

template <class Pot>
__global__ void eval_solver(Pot V, const double* phi, const double* tau, const double* Z, const double* Tguess, int m,
                            double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double T = Tguess[i], P = 0, v = 0;
    tauZphi2Tpv(V, tau[i], Z[i], phi[i], T, P, v);
    out[i] = T;
    out[m + i] = P;
    out[2 * m + i] = v;
}

__global__ void eval_thermal(ThermalTables J, const double* z, int m, double* out) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= m) return;
    double o[4];
    J.J(z[i], 3, o);
    for (int k = 0; k < 4; ++k) out[k * m + i] = o[k];
}

// copies `parts` to the device, runs `kernel(device pointers..., out)` and returns `outputs` x m values
std::vector<double> to_device(const std::vector<double>& a, double** d) {
    CK(cudaMalloc(d, std::max<std::size_t>(1, a.size()) * sizeof(double)));
    if (!a.empty()) CK(cudaMemcpy(*d, a.data(), a.size() * sizeof(double), cudaMemcpyHostToDevice));
    return a;
}

template <class Pot>
void dump_with(const ff::Potential& Vh, const Pot& V, const ff::Config& cfg, const std::string& path,
               const ThermalTables* J) {
    // same points as ff::dump_functions (cpp/src/diagnostics.cpp)
    const double Tn = cfg.get_double("Tn");
    double vt = 0;
    const double phi_default = Vh.true_vacuum(Tn, vt) ? 2.0 * vt : cfg.get_double("vt_scan_max", 20000.);
    const double phi_max = cfg.get_double("dump_phi_max", phi_default);
    const int n_phi = static_cast<int>(cfg.get_int("dump_n_phi", 41));
    const double T_min = cfg.get_double("dump_T_min", 0.5 * Tn);
    const double T_max = cfg.get_double("dump_T_max", 1.5 * Tn);
    const int n_T = static_cast<int>(cfg.get_int("dump_n_T", 11));
    std::vector<double> phis;
    for (double f : {1e-9, 1e-6, 1e-4, 1e-3}) phis.push_back(f * phi_max);
    for (int i = 0; i < n_phi; ++i) phis.push_back(phi_max * i / (n_phi - 1));
    std::vector<double> Ts;
    for (int i = 0; i < n_T; ++i) Ts.push_back(T_min + (T_max - T_min) * i / (n_T - 1));

    std::vector<double> phi, T;
    for (double t : Ts)
        for (double p : phis) {
            phi.push_back(p);
            T.push_back(t);
        }
    std::vector<double> s_phi, s_tau, s_Z, s_Tguess, s_T0, s_v0;
    const double vels[] = {0.0, 0.3, -0.6, 0.95};
    int count = 0;
    for (double t : Ts)
        for (double p : phis)
            for (double vel : vels) {
                // states made with the host potential, as in the C++ dump
                const double w = Vh.VT(p, t) - t * Vh.dVTdT(p, t) + (-Vh.VT(p, t));
                const double P = -Vh.VT(p, t);
                const double g2 = std::pow(ff::gam(vel), 2);
                s_phi.push_back(p);
                s_tau.push_back(w * g2 - P);
                s_Z.push_back(w * g2 * vel);
                s_Tguess.push_back(t * ((count++ % 2 == 0) ? 1.03 : 0.97));
                s_T0.push_back(t);
                s_v0.push_back(vel);
            }

    const int m = static_cast<int>(phi.size());
    const int ms = static_cast<int>(s_phi.size());
    std::vector<double*> owned;
    auto dev = [&](const std::vector<double>& a) {
        double* d = nullptr;
        to_device(a, &d);
        owned.push_back(d);
        return d;
    };
    auto out_buf = [&](std::size_t count_) {
        double* d = nullptr;
        CK(cudaMalloc(&d, std::max<std::size_t>(1, count_) * sizeof(double)));
        owned.push_back(d);
        return d;
    };
    std::vector<double> pot(6 * static_cast<std::size_t>(m)), sol(3 * static_cast<std::size_t>(ms));
    try {
        double* d_pot = out_buf(pot.size());
        eval_potential<Pot><<<(m + 127) / 128, 128>>>(V, dev(phi), dev(T), m, d_pot);
        CK(cudaGetLastError());
        CK(cudaMemcpy(pot.data(), d_pot, pot.size() * sizeof(double), cudaMemcpyDeviceToHost));
        double* d_sol = out_buf(sol.size());
        eval_solver<Pot><<<(ms + 127) / 128, 128>>>(V, dev(s_phi), dev(s_tau), dev(s_Z), dev(s_Tguess), ms, d_sol);
        CK(cudaGetLastError());
        CK(cudaMemcpy(sol.data(), d_sol, sol.size() * sizeof(double), cudaMemcpyDeviceToHost));
    } catch (...) {
        for (double* d : owned) cudaFree(d);
        throw;
    }

    ff::NpzWriter out(path);
    auto part = [](const std::vector<double>& a, int k, int len) {
        return std::vector<double>(a.begin() + static_cast<std::size_t>(k) * len,
                                   a.begin() + static_cast<std::size_t>(k + 1) * len);
    };
    out.add("phi", phi);
    out.add("T", T);
    const char* fn[6] = {"VT", "dVTdphi", "dVTdT", "d2VTdphidT", "d2VTdT2", "d3VTdT3"};
    for (int k = 0; k < 6; ++k) out.add(fn[k], part(pot, k, m));
    out.add("s_phi", s_phi);
    out.add("s_tau", s_tau);
    out.add("s_Z", s_Z);
    out.add("s_Tguess", s_Tguess);
    out.add("s_T0", s_T0);
    out.add("s_v0", s_v0);
    out.add("s_T", part(sol, 0, ms));
    out.add("s_P", part(sol, 1, ms));
    out.add("s_v", part(sol, 2, ms));
    if (J) {
        std::vector<double> z;
        for (int i = 0; i <= 1200; ++i) z.push_back(std::pow(10.0, -6.0 + 12.0 * i / 1200));
        for (double b : {1e-3, 1e3, 0.12 / 120, 1.2e5 / 120}) z.push_back(b);
        const int mz = static_cast<int>(z.size());
        std::vector<double> jv(4 * static_cast<std::size_t>(mz));
        try {
            double* d_j = out_buf(jv.size());
            eval_thermal<<<(mz + 127) / 128, 128>>>(*J, dev(z), mz, d_j);
            CK(cudaGetLastError());
            CK(cudaMemcpy(jv.data(), d_j, jv.size() * sizeof(double), cudaMemcpyDeviceToHost));
        } catch (...) {
            for (double* d : owned) cudaFree(d);
            throw;
        }
        out.add("z", z);
        for (int k = 0; k < 4; ++k) out.add("J" + std::to_string(k), part(jv, k, mz));
    }
    out.close();
    for (double* d : owned) cudaFree(d);
    std::printf("[dump, GPU] %d potential points, %d solver states -> %s\n", m, ms, path.c_str());
}

}  // namespace

GpuInfo describe_device(int device) {
    GpuInfo g;
    int count = 0;
    CK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count)
        throw std::runtime_error("CUDA device " + std::to_string(device) + " not found (" + std::to_string(count) +
                                 " device(s))");
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, device));
    g.name = p.name;
    g.cc_major = p.major;
    g.cc_minor = p.minor;
    g.multiprocessors = p.multiProcessorCount;
    g.memory_gb = static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    g.driver = std::to_string(drv / 1000) + "." + std::to_string((drv % 1000) / 10);
    g.runtime = std::to_string(rt / 1000) + "." + std::to_string((rt % 1000) / 10);
    return g;
}

ff::RunStats run_simulation_gpu(const ff::Lattice& L, const ModelParams& model, double eta,
                                const ff::InitialState& init, const ff::RunSettings& rs, const GpuSettings& gs,
                                GpuInfo& info) {
    if (rs.psteps < 1) throw std::runtime_error("psteps must be positive");
    if (gs.block_size < 32 || gs.block_size > 1024 || gs.block_size % 32 != 0)
        throw std::runtime_error("block_size must be a multiple of 32 between 32 and 1024");
    info = describe_device(gs.device);
    CK(cudaSetDevice(gs.device));
    const std::size_t n = static_cast<std::size_t>(L.N) + 1;
    Resources res;
    const std::size_t table = model.table.size();
    CK(cudaMalloc(&res.dev, ((kLatticeArrays + kWorkArrays) * n + table) * sizeof(double)));
    CK(cudaMalloc(&res.ctl, 16));
    CK(cudaMallocHost(&res.host, 2 * kSnapshotArrays * n * sizeof(double)));
    CK(cudaMallocHost(&res.hfail, 2 * sizeof(unsigned long long)));
    CK(cudaStreamCreateWithFlags(&res.stream, cudaStreamNonBlocking));
    for (cudaEvent_t* e : {&res.ready[0], &res.ready[1], &res.seg_begin[0], &res.seg_begin[1], &res.seg_end[0],
                           &res.seg_end[1]})
        CK(cudaEventCreate(e));
    double* table_device = res.dev + (kLatticeArrays + kWorkArrays) * n;
    if (table)
        CK(cudaMemcpy(table_device, model.table.data(), table * sizeof(double), cudaMemcpyHostToDevice));
    if (model.kind == ModelParams::kPolynomial)
        return run_with(L, polynomial_device(model), eta, init, rs, gs, res, res.dev, info);
    return run_with(L, conformal_device(model, table_device), eta, init, rs, gs, res, res.dev, info);
}

void dump_functions_gpu(const ff::Potential& V, const ModelParams& model, const ff::Config& cfg,
                        const std::string& path, const GpuSettings& gs) {
    describe_device(gs.device);
    CK(cudaSetDevice(gs.device));
    if (model.kind == ModelParams::kPolynomial) {
        dump_with(V, polynomial_device(model), cfg, path, nullptr);
        return;
    }
    double* table_device = nullptr;
    CK(cudaMalloc(&table_device, model.table.size() * sizeof(double)));
    try {
        CK(cudaMemcpy(table_device, model.table.data(), model.table.size() * sizeof(double), cudaMemcpyHostToDevice));
        const ConformalDevice c = conformal_device(model, table_device);
        dump_with(V, c, cfg, path, &c.Jt);
    } catch (...) {
        cudaFree(table_device);
        throw;
    }
    cudaFree(table_device);
}

}  // namespace ffcuda
