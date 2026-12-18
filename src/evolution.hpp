// The time step of run.py: the scalar field coupled to the plasma, in spherical symmetry.
#pragma once

#include "lattice.hpp"
#include "potential/potential.hpp"
#include "primitive_variables/primitive_variables.hpp"

struct State {
    Vec phi, phidot;                       // the field
    primitive_variables::Conserved cons;   // the fluid's conserved densities tau, Z
    primitive_variables::Primitives prim;  // and its T, P, v
    Vec psi;  // d_r phi at the middle of the last step (written to the snapshots)
};

// initialization.py: plasma at rest at temperature Tn around the field phi.
State initial_state(const potential::cpu::Potential& V, const Vec& phi, double Tn);

// Flux-corrected transport of the fluid (keys fct, fct_acoustic, fct_exp_pre, fct_admissible): the
// antidiffusive fluxes that run.py switches off, added to the centred low-order step through Zalesak's
// limiter, as in verification/experiments/run_fct.py; with acoustic > 0 and cap > 0 the redesign of
// run_fct2.py; with admissible > 0 the admissibility limiter of verification/experiments/fct_admissible.
struct Fct {
    bool on = false;
    double acoustic = 0;    // c of the acoustic (Rusanov) dissipation added to the low-order step (0: off)
    double cap = 0;         // delta of the expansion cap on the advective antidiffusion (0: off)
    double admissible = 0;  // kappa of the admissibility limiter: q = tau - V0(phi) - |Z| of a node
                            // keeps at least kappa times its value before the antidiffusive fluxes (0: off)
};

// The fluid step's options (README.md: Fluid step); read_scheme (run.cpp) sets them, with the defaults that
// follow fct. Plain data: the GPU kernels take it by value.
struct Scheme {
    bool centred_fluxes = false;   // Heun step for the fluxes
    Fct fct;                       // flux-corrected transport
    bool implicit_source = false;  // the field source of the fluid stepped L-stably
    bool sigma_vacuum = false;     // with it: sigma_lo includes the change of V0(phi)
};

// One step t -> t + dt of run.py's scheme for nodes 0..N-1; node N keeps its initial values. The
// fluid moves by the low-order (upwind) part of its flux-corrected transport, with the sources at t
// replaced at the end of the step by their values at t + dt/2 ("fix B"; with centred_fluxes the fluxes
// too), and with fct.on by the limited antidiffusive part as well. With implicit_source the field
// source of the fluid is stepped L-stably (key implicit_source, README.md: Fluid step). The field moves
// with the plasma of a high-order predictor.
class TimeStep {
public:
    TimeStep(const Lattice& L, const potential::cpu::Potential& V, const State& initial, const Scheme& scheme)
        : L(L), V(V), scheme(scheme), next(initial) {}

    // s: the initial state, advanced by the earlier calls; eta: the friction (GeV) during the step.
    // Throws primitive_variables::ConversionError where T, P, v of a node cannot be found (s is then
    // part of the way through the step).
    void advance(State& s, double eta);

    // edge-steps so far whose antidiffusive fluxes the admissibility limiter scaled down
    long long admissible_cuts() const { return admissible_cuts_; }

private:
    Vec zeros() const { return Vec(L.N + 1, 0.0); }
    // stage 6 of advance(): the limited antidiffusive fluxes, added to next.cons
    void correct_fluxes(const State& s);
    // part of stage 6: the admissibility limiter on f_tau and f_Z
    void keep_admissible();

    const Lattice& L;
    const potential::cpu::Potential& V;
    const Scheme scheme;
    State next;  // the state at t + dt; s and next swap at the end of each step
    // scratch, by the stages of advance()
    Vec psi = zeros(), dP = zeros();  // d_r phi at t, d_r P
    Vec F_tau = zeros(), F_Z = zeros(), G_tau = zeros(), G_Z = zeros();
    primitive_variables::Conserved predictor{zeros(), zeros()};  // the fluid at t + dt/2 (stage 1)
    Vec phi_half = zeros(), phidot_mean = zeros();
    Vec F0_tau = zeros(), G0_tau = zeros(), G0_Z = zeros();
    primitive_variables::Conserved low_order{zeros(), zeros()};  // the fluid after the low-order step (stage 3)
    Vec Fm_tau = zeros(), Fm_Z = zeros(), Gm_tau = zeros(), Gm_Z = zeros();
    primitive_variables::Primitives start{zeros(), zeros(), zeros()}, end{zeros(), zeros(), zeros()},
        mid{zeros(), zeros(), zeros()};
    // implicit_source (evolution.cpp): the gradient c of each node's source, and c . the low-order rate
    Vec c_tau = zeros(), c_Z = zeros(), sigma_lo = zeros();
    Tridiag K = Tridiag(L.N + 1), Km = Tridiag(L.N + 1);  // low-order advection matrices
    // fct, per edge e between nodes e and e + 1: acoustic dissipation and antidiffusive fluxes of tau and
    // Z (limited in place); per node: Zalesak's ratios, and V0(phi) for the admissibility limiter
    Vec ac_tau = zeros(), ac_Z = zeros(), f_tau = zeros(), f_Z = zeros(), R_plus = zeros(), R_minus = zeros();
    Vec vac = zeros();
    long long admissible_cuts_ = 0;
};
