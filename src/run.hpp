// A run as field_fluid and field_fluid_cuda share it: the settings, the initial state, the time loop on
// the CPU, the snapshots and run_info.json, and the steps of main() that both take (Run). README.md lists
// the keys and the outputs.
#pragma once

#include <chrono>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "evolution.hpp"
#include "lattice.hpp"
#include "potential/potential.hpp"

class Config;

// From time step `step` on (the step that starts at t = step dt) the friction is eta (GeV).
struct EtaSwitch {
    long long step;
    double eta;
};

// What the run takes from the configuration besides the potential.
struct Settings {
    double Tn = 0;                        // GeV: the bubble and the plasma start at Tn
    double eta = 0;                       // GeV: friction until the first switch
    std::vector<EtaSwitch> eta_schedule;
    double R = 0, dr = 0, dt = 0;         // GeV^-1: lattice
    long long nsteps = 0, psteps = 0, last_snapshots = 0, progress_every = 0;
    Scheme scheme;                        // the fluid step (read_scheme)
    std::string initial_profile;          // empty: start from the critical bubble
    double vt_scan_max = 0;               // grid for the broken minimum of the bounce
    long long vt_scan_points = 0;
    std::string output_dir, run_info;
    int threads = 0;                      // 0: OpenMP's default
};

Settings read_settings(const Config& cfg);

// The fluid step's keys, with their defaults: fct = 1 brings the redesign, the admissibility limiter, centred
// fluxes and the L-stable source step; implicit_source brings sigma_vacuum (README.md: Fluid step).
Scheme read_scheme(const Config& cfg);

// The fluid step in words, for the log: "flux-corrected transport (acoustic c = 1, expansion cap 0.02,
// admissibility limiter 0.5)", "upwind, centred fluxes" or "upwind".
std::string describe_fluid_step(const Scheme& scheme);

// Sets the number of OpenMP threads (settings.threads; 0: OpenMP's default) and returns it.
int set_threads(const Settings& settings);

// Steps between progress lines: progress_every, or a tenth of the run.
long long progress_interval(const Settings& settings);

// Whether a snapshot follows step `step` (counted from 1): every psteps steps and after each of the
// last last_snapshots.
bool snapshot_after(const Settings& settings, long long step);

// run_info.json: an object is a list of keys with their values as JSON text.
using JsonObject = std::vector<std::pair<std::string, std::string>>;
std::string json_string(const std::string& s);
std::string json_number(double x);
std::string json_text(const JsonObject& object, int level = 0);

// The field at t = 0 (the critical bubble at Tn, or initial_profile), and what it is for run_info.json.
struct InitialField {
    Vec phi;
    JsonObject about;
};
InitialField initial_field(const Settings& settings, const potential::cpu::Potential& V, const Lattice& L);

// critical_bubble.npz (r, phi) and critical_plasma.npz (r, P, tau, Z), as bubble.py and
// initialization.py save them.
void write_initial_state(const Settings& settings, const Lattice& L, const State& s);

// profiles_step_new<step>.npz: the state after `step` steps, with the keys of run.py; xi = r / t with
// t = (step - 1) dt, the time at the start of the last step, as there.
void write_snapshot(const Settings& settings, const Lattice& L, long long step, const State& s);

struct RunResult {
    long long steps = 0;  // completed time steps
    double seconds = 0;   // wall time of the time loop
    int snapshots = 0;
    std::string error;    // why the run stopped early; empty if it did not
    long long admissible_cuts = 0;  // edge-steps whose fluxes the admissibility limiter scaled down
};

double ms_per_step(const RunResult& res);

// The time loop on the CPU: nsteps steps with the friction of the schedule, snapshots, progress lines.
// It stops at the first non-finite value (run.py stops at the first floating-point warning).
RunResult evolve(const Settings& settings, const Lattice& L, const potential::cpu::Potential& V, State& s);

// What ran and how it ended. `program` describes the executable (name, threads, ...), `start` the
// initial field; the configuration is recorded as given (relative input paths in it start at the
// folder of config_file).
void write_run_info(const Config& cfg, const Settings& settings, const potential::cpu::Potential& V, const Lattice& L,
                    const JsonObject& program, const JsonObject& start, const RunResult& res, double elapsed);

// The steps of a run that field_fluid and field_fluid_cuda share, in their order. A program reads its own keys
// between the constructor and start() (which warns of the keys that nothing read), and runs the time loop on
// settings(), lattice(), potential() and state() between log_time_loop() and finish().
class Run {
public:
    // The potential and the settings of the configuration; tag: the program's name in the log
    Run(const Config& cfg, std::string tag);
    // Warns of each key not used, sets the OpenMP threads (threads()), sets up the lattice and output_dir, logs the
    // potential, Tn, eta, the lattice and the power throttling (if any), and makes the initial state (written to
    // output_dir)
    void start(const std::string& throttling);
    // The time loop in the log: the steps, t_max, the snapshot interval and `where` it runs, the fluid step and the
    // eta schedule
    void log_time_loop(const std::string& where) const;
    // The end: the admissibility limiter's cuts in the log, run_info.json (with `program` and the wall time since
    // t_start), and the last line, the seconds with `decimals` decimals and ms/step with decimals + 2. Returns the
    // exit code: 0, or 1 if the run failed.
    int finish(const JsonObject& program, const RunResult& res, int decimals,
               std::chrono::steady_clock::time_point t_start) const;

    const ::potential::cpu::Potential& potential() const { return *V_; }
    const Settings& settings() const { return settings_; }
    int threads() const { return threads_; }
    const Lattice& lattice() const { return *L_; }  // after start()
    State& state() { return s_; }                    // after start(): the initial state, which the time loop advances

private:
    const Config& cfg_;
    const std::string tag_;
    const std::unique_ptr<::potential::cpu::Potential> V_;
    const Settings settings_;
    int threads_ = 0;
    std::optional<Lattice> L_;
    InitialField field_;
    State s_;
};
