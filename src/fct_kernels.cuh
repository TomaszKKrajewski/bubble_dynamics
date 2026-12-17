// The four kernels of the flux-corrected transport of field_fluid_cuda (fct = 1), launched after step_part3 of
// step_kernels.cuh: the antidiffusive fluxes of each edge (fct_flux), Zalesak's ratios of each node (fct_ratio),
// the limited fluxes with the admissibility limiter (fct_limit) and the end of the step with them (fct_apply).
// Included by gpu_simulation.cu alone.
#pragma once

#include "step_kernels.cuh"

namespace ffcuda {

namespace {

// fct, N - 1 threads, edge e between nodes e and e + 1: antidiffusive fluxes
// -dt (K_H F_H - K_L F_L) with the centred low-order fluxes (KL of the averaged velocity, averaged
// fluxes) and the high-order fluxes F_mid v_mid; expansion cap; less the acoustic dissipation;
// prelimiting against the low-order solution.
__global__ void fct_flux(DevLattice L, DevWork W, Fct F) {
    const int N = L.N;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N - 1) return;
    double KLl0, KLd0, KLu0, KLl1, KLd1, KLu1;
    low_order_row(L, W.vmid, e, KLl0, KLd0, KLu0);
    low_order_row(L, W.vmid, e + 1, KLl1, KLd1, KLu1);
    const double FHt0 = W.Ftm[e] * W.vmid[e], FHt1 = W.Ftm[e + 1] * W.vmid[e + 1];
    const double FHz0 = W.FZm[e] * W.vmid[e], FHz1 = W.FZm[e + 1] * W.vmid[e + 1];
    double ft = -L.dt * (L.au[e] * FHt1 - L.al[e + 1] * FHt0 - KLu0 * W.Ftm[e + 1] + KLl1 * W.Ftm[e]);
    double fz = -L.dt * (L.au[e] * FHz1 - L.al[e + 1] * FHz0 - KLu0 * W.FZm[e + 1] + KLl1 * W.FZm[e]);
    if (F.cap > 0) {
        const double cap = expansion_cap(F.cap, W.vmid[e], W.vmid[e + 1]);
        ft *= cap;
        fz *= cap;
    }
    if (F.acoustic > 0) {
        ft -= W.gacT[e];
        fz -= W.gacZ[e];
    }
    ft = prelimit(ft, W.tauH[e], W.tauH[e + 1]);
    fz = prelimit(fz, W.ZH[e], W.ZH[e + 1]);
    W.fT[e] = ft;
    W.fZ[e] = fz;
}

// fct, N threads: Zalesak's ratios of each node for tau and Z
__global__ void fct_ratio(DevLattice L, DevWork W) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= L.N) return;
    const Ratios rt = zalesak_ratios(W.fT, W.tauH, L.mass, i, L.N);
    W.RpT[i] = rt.plus;
    W.RmT[i] = rt.minus;
    const Ratios rz = zalesak_ratios(W.fZ, W.ZH, L.mass, i, L.N);
    W.RpZ[i] = rz.plus;
    W.RmZ[i] = rz.minus;
}

__device__ __forceinline__ double limited_flux(const double* f, const double* Rp, const double* Rm, int e) {
    return zalesak_factor(f[e], Rp, Rm, e) * f[e];
}

// fct, N - 1 threads, edge e between nodes e and e + 1: the fluxes limited by Zalesak's ratios. With
// F.admissible = kappa > 0 both are then multiplied by one factor, so that q = tau - V_vacuum(phi) - |Z|
// of each of the two nodes keeps at least kappa times its low-order value (admissible_factor in
// src/step_formulas.hpp, which explains the factor). A cut is counted only before the first failed step.
__global__ void fct_limit(DevLattice L, DevWork W, Fct F) {
    const int N = L.N;
    const int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= N - 1) return;
    double lt = limited_flux(W.fT, W.RpT, W.RmT, e), lz = limited_flux(W.fZ, W.RpZ, W.RmZ, e);
    if (F.admissible > 0) {
        const double a = admissible_factor(F.admissible, e, N, W.tauH, W.ZH, W.vacH, L.mass, lt, lz);
        if (a < 1.) {
            lt *= a;
            lz *= a;
            if (*W.fail == kNoFailure) atomicAdd(W.cuts, 1ULL);
        }
    }
    W.LT[e] = lt;
    W.LZ[e] = lz;
}

// fct, N threads: the limited fluxes of edges j (added) and j - 1 (subtracted) added to tau, Z of node
// j, then the end of the step
template <class Pot>
__global__ void fct_apply(DevLattice L, DevWork W, Pot V) {
    const int N = L.N;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= N) return;
    double dT = 0.0, dZ = 0.0;
    if (j < N - 1) {
        dT += W.LT[j];
        dZ += W.LZ[j];
    }
    if (j > 0) {
        dT -= W.LT[j - 1];
        dZ -= W.LZ[j - 1];
    }
    finish_node(L, W, V, j, W.tauH[j] + dT / L.mass[j], W.ZH[j] + dZ / L.mass[j]);
}

}  // namespace

}  // namespace ffcuda
