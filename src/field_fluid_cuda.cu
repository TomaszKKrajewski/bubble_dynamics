// field_fluid_cuda: field_fluid (src/main.cpp) with the time loop on an NVIDIA GPU.
//
//   field_fluid_cuda CONFIG [key=value ...]
//   field_fluid_cuda --device-info [device=K]
//
// Configuration, initial state and outputs are those of field_fluid (src/run.hpp); the time loop runs on
// the GPU (gpu_simulation.cu) or, with backend = cpu, on the CPU as in field_fluid.
#include <chrono>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#include "config.hpp"
#include "gpu_simulation.cuh"
#include "power_throttling.hpp"
#include "run.hpp"

namespace {

const char* const kUsage =
    "field_fluid_cuda - scalar field + perfect fluid in spherical symmetry, time loop on an NVIDIA GPU\n"
    "\n"
    "usage: field_fluid_cuda CONFIG [key=value ...]   (key=value arguments override the config file)\n"
    "       field_fluid_cuda --device-info [device=K]\n"
    "\n"
    "keys of field_fluid (README.md; fct=0 for the upwind fluid step and the source step of run.py), and\n"
    "  backend = gpu | cpu      cpu: the time loop of field_fluid (threads = OpenMP threads)\n"
    "  device = 0               CUDA device index\n"
    "  block_size = 32          threads per block (a multiple of 32)\n"
    "  graph_steps = 250        time steps per CUDA graph launch (0: no graph)\n";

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
        const std::string throttling = disable_power_throttling();  // first, for full speed from the start
        const std::vector<std::string> args(argv + 1, argv + argc);
        if (args.empty() || args[0] == "--help" || args[0] == "-h") {
            std::fputs(kUsage, args.empty() ? stderr : stdout);
            return args.empty() ? 1 : 0;
        }
        if (args[0] == "--device-info") {
            const int device = args.size() > 1 && args[1].rfind("device=", 0) == 0 ? std::stoi(args[1].substr(7)) : 0;
            print_device(ffcuda::describe_device(device), device);
            return 0;
        }
        const Config cfg(args[0], std::vector<std::string>(args.begin() + 1, args.end()));
        Run run(cfg, "field_fluid_cuda");
        const std::string backend = cfg.text("backend", "gpu");
        if (backend != "gpu" && backend != "cpu") throw std::runtime_error("backend must be gpu or cpu");
        ffcuda::GpuSettings gs;
        gs.device = static_cast<int>(cfg.integer("device", 0));
        gs.block_size = static_cast<int>(cfg.integer("block_size", 32));
        gs.graph_steps = static_cast<int>(cfg.integer("graph_steps", 250));
        run.start(throttling);  // OpenMP threads with either backend: the host code before the time loop uses them
        const bool gpu_loop = backend == "gpu";
        const int threads = gpu_loop ? 1 : run.threads();
        ffcuda::GpuInfo gpu;
        if (gpu_loop) {
            gpu = ffcuda::describe_device(gs.device);
            print_device(gpu, gs.device);
        }
        run.log_time_loop(gpu_loop ? "GPU, " + std::to_string(gs.block_size) + " threads per block, " +
                                         std::to_string(gs.graph_steps) + " steps per graph"
                                   : "CPU, " + std::to_string(threads) + " thread(s)");
        const RunResult res =
            gpu_loop ? ffcuda::evolve_gpu(run.settings(), run.lattice(), run.potential(), run.state(), gs, gpu)
                     : evolve(run.settings(), run.lattice(), run.potential(), run.state());
        JsonObject program{{"program", json_string("field_fluid_cuda (CUDA, human_redable)")},
                           {"backend", json_string(backend)},
                           {"threads", json_number(threads)}};
        if (!throttling.empty()) program.emplace_back("power_throttling", json_string(throttling));
        if (gpu_loop) {
            const double kernel_ms = res.steps > 0 ? 1e3 * gpu.kernel_seconds / static_cast<double>(res.steps) : 0.0;
            program.emplace_back(
                "gpu", json_text({{"name", json_string(gpu.name)},
                                  {"compute_capability", json_string(std::to_string(gpu.cc_major) + "." +
                                                                     std::to_string(gpu.cc_minor))},
                                  {"multiprocessors", json_number(gpu.multiprocessors)},
                                  {"memory_gb", json_number(gpu.memory_gb)},
                                  {"driver", json_string(gpu.driver)},
                                  {"runtime", json_string(gpu.runtime)},
                                  {"device", json_number(gs.device)},
                                  {"block_size", json_number(gs.block_size)},
                                  {"graph_steps", json_number(gs.graph_steps)},
                                  {"kernel_seconds", json_number(gpu.kernel_seconds)},
                                  {"kernel_ms_per_step", json_number(kernel_ms)}},
                                 1));
        }
        return run.finish(program, res, 2, t_start);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "field_fluid_cuda: error: %s\n", e.what());
        return 2;
    }
}
