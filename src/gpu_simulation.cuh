// The time loop on an NVIDIA GPU (gpu_simulation.cu). Plain C++ interface, so that main.cpp is built
// by the host compiler alone.
#pragma once

#include <string>

#include "run.hpp"

namespace ffcuda {

struct GpuSettings {
    int device = 0;         // CUDA device index
    int block_size = 32;    // threads per block (small blocks spread the FP64 work over all multiprocessors)
    int graph_steps = 250;  // time steps per CUDA graph launch (0: launch the kernels one by one)
};

struct GpuInfo {
    std::string name;
    int cc_major = 0, cc_minor = 0, multiprocessors = 0;
    double memory_gb = 0;
    std::string driver, runtime;
    double kernel_seconds = 0;  // GPU time of the time-step kernels (CUDA events; without snapshot output)
};

GpuInfo describe_device(int device);

// evolve() of run.hpp on the GPU, from the state s: the same steps, snapshots, progress lines and stop at
// the first non-finite value, with the GPU's copy of the potential V. Sets info.kernel_seconds.
RunResult evolve_gpu(const Settings& settings, const Lattice& L, const potential::cpu::Potential& V, const State& s,
                     const GpuSettings& gs, GpuInfo& info);

}  // namespace ffcuda
