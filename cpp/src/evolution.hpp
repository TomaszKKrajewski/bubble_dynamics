// Evolution kernels of the time loop (Cevolution_functions.pyx, matrices_low_order_dynamically.py,
// Cflux_corrected_transport.pyx). Arrays have N + 1 entries unless noted; loop ranges, boundary rows
// and argument conventions follow the Python/Cython code (e.g. node N is never updated).
#pragma once

#include "lattice.hpp"
#include "thermo.hpp"

namespace ff {

// psi = d_r phi on the nodes 0..N-1 (finite-element derivative); psi[N] untouched.
void evaluate_psi(const Lattice& L, const Vec& phi, Vec& psi);

// Ftau = (tau + P) v, FZ = Z v on the nodes 0..N-1 (Ftau, FZ have N entries).
void evaluate_fluxes(const Lattice& L, const Vec& tau, const Vec& Z, const Vec& P, const Vec& v, Vec& Ftau, Vec& FZ);

// High-order time derivatives (code convention: tau_new = tau - dt * taudot) and sources G.
void ho_update_taudot(const Lattice& L, const Thermo& th, const Vec& phi, const Vec& phidot, const Vec& psi,
                      const Vec& T, const Vec& v, const Vec& Ftau, Vec& taudot, Vec& Gtau);
void ho_update_Zdot(const Lattice& L, const Thermo& th, const Vec& phi, const Vec& phidot, const Vec& psi,
                    const Vec& T, const Vec& P, const Vec& v, const Vec& q, const Vec& FZ, Vec& Zdot, Vec& GZ);

// Low-order counterparts with the up-winded advection matrix KL.
void lo_update_taudot(const Lattice& L, const Thermo& th, const Vec& phi, const Vec& phidot, const Vec& psi,
                      const Vec& T, const Vec& v, const Vec& Ftau, const Mat3& KL, Vec& taudot, Vec& Gtau);
void lo_update_Zdot(const Lattice& L, const Thermo& th, const Vec& phi, const Vec& phidot, const Vec& psi,
                    const Vec& T, const Vec& P, const Vec& v, const Vec& q, const Vec& FZ, const Mat3& KL, Vec& Zdot,
                    Vec& GZ);

// Field momentum update with the friction term treated implicitly (exact for its linear form).
void update_phidot(const Lattice& L, const Thermo& th, const Vec& phi, Vec& phidot, const Vec& psi, const Vec& v,
                   const Vec& T);

// Primitive variables T, P, v from tau, Z, phi on the nodes 0..N-1 (T is the initial guess).
void update_Tpv(const Lattice& L, const Potential& V, Vec& T, Vec& P, Vec& v, const Vec& phi, const Vec& tau,
                const Vec& Z);

// Low-order (algebraically up-winded) advection matrix for velocity v
// (matrices_low_order_dynamically.advection; returns -(K + D)).
void low_order_advection(const Lattice& L, const Vec& v, Mat3& KL);

// Antidiffusive fluxes and their prelimiting (Cflux_corrected_transport.pyx). run.py computes them
// but, with its limiter loop disabled, never applies them.
void antidiffusive_matrix(const Lattice& L, const Mat3& KL, const Vec& FH, const Vec& FL, double dt, Mat3& A);
void prelimiting(const Lattice& L, Mat3& A, const Vec& u);

}  // namespace ff
