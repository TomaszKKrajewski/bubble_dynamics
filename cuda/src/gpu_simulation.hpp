// Time evolution of run.py on an NVIDIA GPU (gpu_simulation.cu), and device evaluation of the
// model functions for validation. Plain C++ interface, so that main.cpp is built by the host
// compiler like the C++ port.
#pragma once

#include <string>

#include "config.hpp"
#include "gpu_model.hpp"
#include "lattice.hpp"
#include "potential.hpp"
#include "simulation.hpp"

namespace ffcuda {

struct GpuSettings {
    int device = 0;          // CUDA device index
    int block_size = 32;     // threads per block (small blocks spread the FP64 work over all multiprocessors)
    int graph_steps = 250;   // time steps per CUDA graph launch (0: launch the kernels one by one)
};

struct GpuInfo {
    std::string name;
    int cc_major = 0, cc_minor = 0, multiprocessors = 0;
    double memory_gb = 0;
    std::string driver, runtime;
    double kernel_seconds = 0;  // GPU time of the time-step kernels (CUDA events; without snapshot output)
};

GpuInfo describe_device(int device);

// The time loop of ff::run_simulation (run.py, including the end-of-step source correction) on the
// GPU. Same snapshots (profiles_step_new<k>.npz every rs.psteps steps) and the same stop on the
// first non-finite value.
ff::RunStats run_simulation_gpu(const ff::Lattice& L, const ModelParams& model, double eta,
                                const ff::InitialState& init, const ff::RunSettings& rs, const GpuSettings& gs,
                                GpuInfo& info);

// The tables of ff::dump_functions (same points and keys), evaluated on the GPU. The solver states
// (tau, Z) are made with the host potential V, as in the C++ dump, and solved on the GPU.
void dump_functions_gpu(const ff::Potential& V, const ModelParams& model, const ff::Config& cfg,
                        const std::string& path, const GpuSettings& gs);

}  // namespace ffcuda
