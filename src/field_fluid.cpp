// field_fluid: the scalar field and the plasma of run.py in spherical symmetry (lean C++ version).
//
//   field_fluid CONFIG [key=value ...]
//
// The field starts as the critical bubble at Tn (bubble.py) or as initial_profile, in plasma at rest at
// Tn (initialization.py); both then evolve with run.py's scheme, by default with the flux-corrected
// transport that run.py switches off (fct). README.md lists the keys and outputs.
#include <chrono>
#include <cstdio>
#include <exception>
#include <string>
#include <vector>

#include "config.hpp"
#include "power_throttling.hpp"
#include "run.hpp"

namespace {

const char* const kUsage =
    "field_fluid - scalar field + perfect fluid in spherical symmetry (lean C++ version of run.py)\n"
    "\n"
    "usage: field_fluid CONFIG [key=value ...]     (key=value arguments override the config file)\n"
    "\n"
    "keys (README.md): model and its parameters, Tn, eta or eta_over_Tc, eta_schedule, R, dr, dt,\n"
    "nsteps or t_max, psteps, last_snapshots, progress_every, fct, fct_acoustic, fct_exp_pre,\n"
    "fct_admissible, centred_fluxes, implicit_source, sigma_vacuum, initial_profile, vt_scan_max,\n"
    "vt_scan_points, output_dir, run_info, threads\n"
    "\n"
    "fluid step: flux-corrected transport with acoustic dissipation, expansion cap and admissibility\n"
    "limiter, and the L-stable source step, by default; fct=0 gives the upwind step and the source step\n"
    "of run.py\n";

}  // namespace

int main(int argc, char** argv) {
    const auto t_start = std::chrono::steady_clock::now();
    try {
        const std::string throttling = disable_power_throttling();  // first, for full speed from the start
        const std::vector<std::string> args(argv + 1, argv + argc);
        if (args.empty() || args[0] == "--help" || args[0] == "-h") {
            std::fputs(kUsage, args.empty() ? stderr : stdout);
            return args.empty() ? 1 : 0;
        }
        const Config cfg(args[0], std::vector<std::string>(args.begin() + 1, args.end()));
        Run run(cfg, "field_fluid");
        run.start(throttling);
        run.log_time_loop(std::to_string(run.threads()) + " thread(s)");
        const RunResult res = evolve(run.settings(), run.lattice(), run.potential(), run.state());
        JsonObject program{{"program", json_string("field_fluid (C++, human_redable)")},
                           {"threads", json_number(run.threads())}};
        if (!throttling.empty()) program.emplace_back("power_throttling", json_string(throttling));
        return run.finish(program, res, 1, t_start);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "field_fluid: error: %s\n", e.what());
        return 2;
    }
}
