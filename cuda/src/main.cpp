// field_fluid_cuda: the C++ port of run.py (cpp/) with the time loop on an NVIDIA GPU.
//
// Set-up (configuration, lattice and finite-element matrices, critical bubble, initial state) is
// the C++ port's code in cpp/src, built by the host compiler; the time loop runs on the GPU
// (gpu_simulation.cu). Same configuration files, keys, output files and run_info.json as
// field_fluid, plus the GPU keys device, block_size and graph_steps, and backend = gpu | cpu
// (cpu: the C++ time loop of cpp/src, for checks on machines without a GPU).
//
//   field_fluid_cuda CONFIG [key=value ...]                       critical bubble + time evolution
//   field_fluid_cuda --bounce-only CONFIG [key=value ...]         critical bubble and initial state only
//   field_fluid_cuda --dump-functions CONFIG OUT.npz [key=value ...]       function tables, GPU
//   field_fluid_cuda --dump-functions-host CONFIG OUT.npz [key=value ...]  the same, host (C++ code)
//   field_fluid_cuda --device-info [device=K]
#include <chrono>
#include <cmath>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include "bounce.hpp"
#include "config.hpp"
#include "diagnostics.hpp"
#include "gpu_model.hpp"
#include "gpu_simulation.hpp"
#include "io.hpp"
#include "lattice.hpp"
#include "npy.hpp"
#include "potential.hpp"
#include "power_throttling.hpp"
#include "simulation.hpp"
#include "thermo.hpp"

namespace fs = std::filesystem;
using namespace ff;

namespace {

const char* kUsage =
    "field_fluid_cuda - scalar field + perfect fluid in spherical symmetry, time loop on the GPU\n"
    "\n"
    "usage:\n"
    "  field_fluid_cuda CONFIG [key=value ...]                 critical bubble (or initial_profile) + evolution\n"
    "  field_fluid_cuda --bounce-only CONFIG [key=value ...]   critical bubble and initial state only\n"
    "  field_fluid_cuda --dump-functions CONFIG OUT.npz [key=value ...]\n"
    "                                    V_T, J_b and T,p,v-solver tables evaluated on the GPU (validation)\n"
    "  field_fluid_cuda --dump-functions-host CONFIG OUT.npz [key=value ...]\n"
    "                                    the same tables from the host (C++) code\n"
    "  field_fluid_cuda --device-info [device=K]\n"
    "  field_fluid_cuda --help\n"
    "\n"
    "Configuration keys as for field_fluid (cpp/README.md), plus\n"
    "  backend = gpu | cpu      cpu: the C++ time loop (threads = OpenMP threads)\n"
    "  device = 0               CUDA device index\n"
    "  block_size = 32          threads per block\n"
    "  graph_steps = 250        time steps per CUDA graph launch (0: no graph)\n"
    "  eta_schedule = t1:eta1, t2:eta2, ...   eta changes during the run (GeV^-1:GeV; also field_fluid)\n";

ffcuda::GpuSettings gpu_settings(const Config& cfg) {
    ffcuda::GpuSettings g;
    g.device = static_cast<int>(cfg.get_int("device", 0));
    g.block_size = static_cast<int>(cfg.get_int("block_size", 32));
    g.graph_steps = static_cast<int>(cfg.get_int("graph_steps", 250));
    return g;
}

void print_device(const ffcuda::GpuInfo& g, int device) {
    std::printf("[field_fluid_cuda] GPU %d: %s, compute capability %d.%d, %d multiprocessors, %.1f GB; "
                "driver %s, runtime %s\n",
                device, g.name.c_str(), g.cc_major, g.cc_minor, g.multiprocessors, g.memory_gb, g.driver.c_str(),
                g.runtime.c_str());
}

}  // namespace

int main(int argc, char** argv) {
    const auto t_start = std::chrono::steady_clock::now();
    try {
        // before anything else: full speed even when Windows rates this process as background work
        const std::string throttling = disable_power_throttling();
        std::vector<std::string> args(argv + 1, argv + argc);
        if (args.empty() || args[0] == "--help" || args[0] == "-h") {
            std::fputs(kUsage, args.empty() ? stderr : stdout);
            return args.empty() ? 1 : 0;
        }
        if (args[0] == "--device-info") {
            Config cfg;
            for (std::size_t i = 1; i < args.size(); ++i) {
                const std::size_t eq = args[i].find('=');
                if (eq == std::string::npos) throw std::runtime_error("expected key=value, got '" + args[i] + "'");
                cfg.set(args[i].substr(0, eq), args[i].substr(eq + 1));
            }
            const int device = static_cast<int>(cfg.get_int("device", 0));
            print_device(ffcuda::describe_device(device), device);
            return 0;
        }
        enum class Mode { kRun, kBounce, kDump, kDumpHost } mode = Mode::kRun;
        std::size_t pos = 0;
        if (args[0] == "--bounce-only") {
            mode = Mode::kBounce;
            pos = 1;
        } else if (args[0] == "--dump-functions") {
            mode = Mode::kDump;
            pos = 1;
        } else if (args[0] == "--dump-functions-host") {
            mode = Mode::kDumpHost;
            pos = 1;
        }
        if (pos >= args.size()) throw std::runtime_error("missing CONFIG argument (see --help)");
        const std::string cfg_path = args[pos++];
        std::string dump_out;
        if (mode == Mode::kDump || mode == Mode::kDumpHost) {
            if (pos >= args.size()) throw std::runtime_error("--dump-functions needs an output file");
            dump_out = args[pos++];
        }

        Config cfg;
        cfg.load_file(cfg_path);
        // input files named in the config file are relative to the config file's folder
        const fs::path cfg_dir = fs::path(cfg_path).parent_path();
        for (const char* key : {"bosonic_table", "initial_profile"}) {
            if (!cfg.has(key)) continue;
            const fs::path p = cfg.get_string(key);
            if (p.is_relative()) cfg.set(key, (cfg_dir / p).lexically_normal().string());
        }
        for (; pos < args.size(); ++pos) {
            const std::size_t eq = args[pos].find('=');
            if (eq == std::string::npos || eq == 0)
                throw std::runtime_error("expected key=value, got '" + args[pos] + "'");
            cfg.set(args[pos].substr(0, eq), args[pos].substr(eq + 1));
        }

        const std::string backend = cfg.get_string("backend", "gpu");
        if (backend != "gpu" && backend != "cpu") throw std::runtime_error("backend must be gpu or cpu");
        const ffcuda::GpuSettings gs = gpu_settings(cfg);
#ifdef _OPENMP
        if (cfg.get_int("threads", 0) > 0) omp_set_num_threads(static_cast<int>(cfg.get_int("threads")));
        const int threads = backend == "cpu" ? omp_get_max_threads() : 1;
#else
        const int threads = 1;
#endif

        std::unique_ptr<Potential> V = make_potential(cfg);  // also fills in the M1/M2 preset values
        const ffcuda::ModelParams model = ffcuda::make_model_params(cfg);
        if (mode == Mode::kDumpHost) {
            dump_functions(*V, cfg, dump_out);
            return 0;
        }
        if (mode == Mode::kDump) {
            ffcuda::dump_functions_gpu(*V, model, cfg, dump_out, gs);
            return 0;
        }

        const double Tn = cfg.get_double("Tn");
        if (cfg.has("eta") && cfg.has("eta_over_Tc")) throw std::runtime_error("give either eta or eta_over_Tc");
        // parameters.py: eta = 0.0 * Tc (friction in GeV)
        const double eta = cfg.has("eta_over_Tc") ? cfg.get_double("eta_over_Tc") * cfg.get_double("Tc")
                                                  : cfg.get_double("eta", 0.0);
        const Lattice L(cfg.get_double("R"), cfg.get_double("dr"), cfg.get_double("dt"));
        const std::string out_dir = cfg.get_string("output_dir", "output");
        fs::create_directories(out_dir);
        auto out_path = [&](const std::string& name) { return (fs::path(out_dir) / name).string(); };

        std::printf("[field_fluid_cuda] %s\n", V->describe().c_str());
        std::printf("[field_fluid_cuda] Tn = %g GeV, eta = %g GeV, lattice: N = %d, dr = %g, dt = %g, R = %g GeV^-1\n",
                    Tn, eta, L.N, L.dr, L.dt, L.r[L.N]);
        if (!throttling.empty()) std::printf("[field_fluid_cuda] Windows power throttling: %s\n", throttling.c_str());
        std::fflush(stdout);

        // ---- initial field: critical bubble (bubble.py) or a given profile ----
        Vec phi;
        JsonObject init_json;
        if (cfg.has("initial_profile")) {
            phi = load_profile(cfg.get_string("initial_profile"), L.r);
            init_json.add("source", "initial_profile");
            init_json.add("file", cfg.get_string("initial_profile"));
            std::printf("[field_fluid_cuda] initial profile from %s: phi(0) = %.12g\n",
                        cfg.get_string("initial_profile").c_str(), phi[0]);
        } else {
            const BounceResult b = solve_bounce(*V, Tn, L.r, bounce_options(cfg));
            phi = b.phi;
            NpzWriter w(out_path("bounce_profile.npz"));
            w.add("R", b.R);
            w.add("Phi", b.Phi);
            w.add("dPhi", b.dPhi);
            for (const auto& [name, value] :
                 std::vector<std::pair<const char*, double>>{{"T", b.T},           {"vt", b.vt},
                                                            {"vt_grid", b.vt_grid}, {"phi_top", b.phi_top},
                                                            {"phi_bar", b.phi_bar}, {"rscale", b.rscale},
                                                            {"phi0", b.phi0},       {"S3", b.S3},
                                                            {"virial", b.virial},   {"r_match", b.r_match},
                                                            {"m_false", b.m_false}}) {
                w.add(name, Vec{value});
                init_json.add(name, value);
            }
            w.close();
            init_json.add("source", "bounce");
            init_json.add("S3_over_T", b.S3 / Tn);
            init_json.add("bisections", b.bisections);
        }

        const Thermo th(*V, eta);
        const InitialState init = make_initial_state(th, phi, Tn);
        {   // same files as bubble.py and initialization.py
            NpzWriter w(out_path("critical_bubble.npz"));
            w.add("r", L.r);
            w.add("phi", init.phi);
            w.close();
            NpzWriter p(out_path("critical_plasma.npz"));
            p.add("r", L.r);
            p.add("P", init.P);
            p.add("tau", init.tau);
            p.add("Z", init.Z);
            p.close();
        }
        if (mode == Mode::kBounce) {
            std::printf("[field_fluid_cuda] critical bubble and initial state written to %s\n", out_dir.c_str());
            return 0;
        }

        RunSettings rs;
        // t_max (GeV^-1) wins over nsteps; "t_max=" on the command line unsets it
        rs.nsteps = !cfg.get_string("t_max", "").empty() ? std::llround(cfg.get_double("t_max") / L.dt)
                                                         : cfg.get_int("nsteps", 100000);
        rs.psteps = cfg.get_int("psteps", 500);
        if (rs.psteps < 1) throw std::runtime_error("psteps must be positive");
        rs.last_snapshots = cfg.get_int("last_snapshots", 0);
        if (rs.last_snapshots < 0) throw std::runtime_error("last_snapshots must not be negative");
        rs.output_dir = out_dir;
        rs.progress_every = cfg.get_int("progress_every", 0);
        rs.centred_fluxes = cfg.get_int("centred_fluxes", 0) != 0;
        const char* scheme = rs.centred_fluxes ? ", centred fluxes" : "";
        if (!cfg.get_string("eta_schedule", "").empty()) {
            rs.eta_switches = parse_eta_schedule(cfg.get_string("eta_schedule"), L.dt, rs.nsteps);
            std::printf("[field_fluid_cuda] eta schedule, %s\n", describe_eta_schedule(rs.eta_switches, L.dt).c_str());
        }

        RunStats st;
        ffcuda::GpuInfo gpu;
        if (backend == "gpu") {
            gpu = ffcuda::describe_device(gs.device);
            print_device(gpu, gs.device);
            std::printf("[field_fluid_cuda] %lld steps (t_max = %g GeV^-1), snapshot every %lld steps, GPU, "
                        "%d threads per block, %d steps per graph%s\n",
                        rs.nsteps, static_cast<double>(rs.nsteps) * L.dt, rs.psteps, gs.block_size, gs.graph_steps,
                        scheme);
            std::fflush(stdout);
            st = ffcuda::run_simulation_gpu(L, model, eta, init, rs, gs, gpu);
        } else {
            std::printf("[field_fluid_cuda] %lld steps (t_max = %g GeV^-1), snapshot every %lld steps, CPU, %d thread(s)%s\n",
                        rs.nsteps, static_cast<double>(rs.nsteps) * L.dt, rs.psteps, threads, scheme);
            std::fflush(stdout);
            st = run_simulation(L, th, init, rs);
        }
        const double total = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();

        JsonObject info, config_json, loop, gpu_json;
        info.add("status", st.ok ? "ok" : "failed");
        if (!st.ok) info.add("error", st.error);
        info.add("program", "field_fluid_cuda (CUDA)");
        info.add("backend", backend);
        info.add("potential", V->describe());
        for (const auto& [k, v] : cfg.entries()) config_json.add(k, v);
        info.add_object("config", config_json);
        info.add("eta", eta);
        if (!rs.eta_switches.empty()) {
            info.add("eta_switches", static_cast<long long>(rs.eta_switches.size()));
            info.add("eta_final", rs.eta_switches.back().eta);
        }
        info.add("N", L.N);
        info.add("nsteps", rs.nsteps);
        info.add("threads", threads);
        if (!throttling.empty()) info.add("power_throttling", throttling);
        if (backend == "gpu") {
            gpu_json.add("name", gpu.name);
            gpu_json.add("compute_capability", std::to_string(gpu.cc_major) + "." + std::to_string(gpu.cc_minor));
            gpu_json.add("multiprocessors", gpu.multiprocessors);
            gpu_json.add("memory_gb", gpu.memory_gb);
            gpu_json.add("driver", gpu.driver);
            gpu_json.add("runtime", gpu.runtime);
            gpu_json.add("device", gs.device);
            gpu_json.add("block_size", gs.block_size);
            gpu_json.add("graph_steps", gs.graph_steps);
            gpu_json.add("kernel_seconds", gpu.kernel_seconds);
            gpu_json.add("kernel_ms_per_step",
                         st.steps > 0 ? 1e3 * gpu.kernel_seconds / static_cast<double>(st.steps) : 0.0);
            info.add_object("gpu", gpu_json);
        }
        info.add_object("initial_state", init_json);
        info.add("elapsed_s", total);
        loop.add("centred_fluxes", rs.centred_fluxes);
        loop.add("steps", st.steps);
        loop.add("seconds", st.seconds);
        loop.add("ms_per_step", st.steps > 0 ? 1e3 * st.seconds / static_cast<double>(st.steps) : 0.0);
        info.add_object("time_loop", loop);
        info.add("snapshots", st.snapshots);
        info.write(cfg.get_string("run_info", out_path("run_info.json")));

        std::printf("[field_fluid_cuda] %s: %lld steps in %.2f s (%.4f ms/step), %d snapshot(s) in %s%s%s\n",
                    st.ok ? "done" : "FAILED", st.steps, st.seconds,
                    st.steps > 0 ? 1e3 * st.seconds / static_cast<double>(st.steps) : 0.0, st.snapshots,
                    out_dir.c_str(), st.ok ? "" : ": ", st.ok ? "" : st.error.c_str());
        return st.ok ? 0 : 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "field_fluid_cuda: error: %s\n", e.what());
        return 2;
    }
}
