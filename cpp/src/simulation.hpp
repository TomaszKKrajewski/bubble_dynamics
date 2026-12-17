// Initial state (initialization.py) and the time loop of run.py, including the end-of-step source
// correction ("fix B") and, optionally (centred_fluxes), the same correction for the fluxes.
#pragma once

#include <string>
#include <vector>

#include "lattice.hpp"
#include "thermo.hpp"

namespace ff {

struct InitialState {
    Vec phi, T, P, v, tau, Z;
};

// initialization.py: T = Tn, v = 0, P = p(phi, T), tau = w gamma^2 - P, Z = w gamma^2 v.
InitialState make_initial_state(const Thermo& th, const Vec& phi, double Tn);

// A change of the friction during the run: from the step with index `step` (time step * dt at its
// start) on, eta = `eta` (GeV).
struct EtaSwitch {
    long long step = 0;
    double eta = 0;
};

// The key eta_schedule = "t1:eta1, t2:eta2, ..." (t in GeV^-1, eta in GeV; separated by commas or
// blanks): eta is piecewise constant, the configured eta until t1, eta1 from step llround(t1 / dt)
// on, and so on. Times must not decrease and must lie in [0, nsteps * dt]; of several switches in
// the same step the last one counts.
std::vector<EtaSwitch> parse_eta_schedule(const std::string& text, double dt, long long nsteps);
// one line for the log: the number of switches, the first ones and the last one
std::string describe_eta_schedule(const std::vector<EtaSwitch>& sw, double dt);

struct RunSettings {
    long long nsteps = 100000;      // run.py: nsteps = 100000
    long long psteps = 500;         // run.py: psteps = 500 (snapshot interval)
    long long last_snapshots = 0;   // also a snapshot after each of the last steps of the run (0: none)
    std::string output_dir = ".";   // profiles_step_new<k>.npz go here
    long long progress_every = 0;   // steps between progress lines (0: nsteps / 10)
    bool centred_fluxes = false;    // also average the low-order fluxes over t and t + dt (Heun step)
    std::vector<EtaSwitch> eta_switches;  // eta_schedule (steps not decreasing); empty: eta fixed
};

struct RunStats {
    long long steps = 0;     // completed time steps
    double seconds = 0;      // wall time of the time loop
    int snapshots = 0;
    bool ok = true;
    std::string error;
};

RunStats run_simulation(const Lattice& L, const Thermo& th, const InitialState& init, const RunSettings& rs);

}  // namespace ff
