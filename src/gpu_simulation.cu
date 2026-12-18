// The time loop of evolve() (src/run.cpp) on the GPU: one thread per lattice node, three kernels per
// time step, and four more for the flux-corrected transport (fct).
//
// TimeStep::advance (src/evolution.cpp) is a sequence of lattice-wide stages. Here they are regrouped
// so that a kernel boundary (the only global synchronisation) falls only where a node needs a quantity
// that another node obtains from the expensive T, P, v solver:
//
//   kernel 1   low order:  T, P, v at t from tau, Z, phi                      (solver)
//              high order: psi, q, fluxes, tau/Z time derivatives, half step,
//                          T, P, v at t + dt/2                                (solver)
//                          phidot update, psi at t + dt/2, phi at t + dt
//   kernel 2   low order:  q, fluxes, up-winded advection matrix KL, sources, tau and Z at t + dt
//              [implicit_source: gradient of the source, stiff mode stopped at the balance of
//              the source and the fluxes]
//              source correction: T, P, v of the low-order solution at t + dt  (solver)
//              [centred_fluxes: KL times the fluxes, fluxes averaged over t and t + dt]
//   kernel 3   source correction: q of the averaged pressure, corrected sources, tau and Z at
//              t + dt [implicit_source: stepped L-stably]; T, P, v at t + dt   (solver)
//              [centred_fluxes: KL of the averaged velocity times the averaged fluxes replaces
//              KL times the fluxes at t, before the solver call]
//              [fct: the acoustic dissipation instead of the solver call]
//   fct_flux   antidiffusive fluxes of each edge, expansion cap, prelimiting
//   fct_ratio  Zalesak's ratios of each node
//   fct_limit  the limited fluxes of each edge, with the admissibility limiter
//   fct_apply  the limited fluxes added; T, P, v at t + dt                     (solver)
//
// Cheap neighbour values (fluxes, the half-step field, the advection matrix rows) are recomputed
// by each thread from the same inputs with the same expressions, which gives the same numbers as
// the host's arrays. Node N is never evolved, as on the host. The kernels (step_kernels.cuh: kernels 1
// to 3; fct_kernels.cuh) are those of the retired cuda/src/gpu_simulation.cu, the fct kernels those of
// the test port in verification/experiments/fct_port (the admissibility limiter: of the prototype in
// verification/experiments/fct_admissible); their comments name the routines of cpp/src (and of the
// Cython code) that each piece follows.
//
// This file is the host side: the arrays on the GPU and the time loop (TimeLoop), which launches the
// kernels in segments between snapshots and reads each segment back while the GPU computes the next.
#include "gpu_simulation.cuh"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "fct_kernels.cuh"
#include "step_kernels.cuh"

namespace ffcuda {

namespace {

void cuda_check(cudaError_t e, const char* what, int line) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("CUDA error ") + cudaGetErrorName(e) + " (" + cudaGetErrorString(e) +
                                 ") in " + what + " (gpu_simulation.cu:" + std::to_string(line) + ")");
}
#define CK(call) cuda_check((call), #call, __LINE__)

// ------------------------------------------------------------------------------------------------
// The arrays on the GPU, in one allocation: the lattice arrays (LatticeArray), the work arrays
// (kWorkMembers) and the table of J_b (conformal model)
// ------------------------------------------------------------------------------------------------

// The lattice arrays, in the order of LatticeArray
std::vector<double> lattice_arrays(const Lattice& L) {
    const int N = L.N;
    const std::size_t n = static_cast<std::size_t>(N) + 1;
    std::vector<double> a(kLatticeArrays * n, 0.0);
    const auto at = [&](LatticeArray k, std::size_t j) -> double& { return a[k * n + j]; };
    for (std::size_t j = 0; j < n; ++j) {
        at(kR, j) = L.r[j];
        at(kRp, j) = L.rp[j];
        at(kMass, j) = L.vol[j];
        at(kKinetic, j) = L.vol[j];  // the field's mass matrix is the fluid's
        at(kDerivPlus, j) = L.deriv_plus[j];
        at(kDerivMinus, j) = L.deriv_minus[j];
        at(kAdvDiag, j) = L.H[j].diag;
        at(kAdvUp, j) = L.H[j].up;
    }
    for (int j = 1; j <= N; ++j) at(kAdvDown, j) = L.H[j].down;  // row 0 has no j - 1 (H[0].down is -0.0)
    for (int j = 0; j < N; ++j) at(kSources, j) = -L.vol[j];
    for (int j = 0; j < N - 1; ++j) at(kLaplUp, j) = L.stiff[j];
    for (int j = 1; j < N; ++j) at(kLaplDown, j) = -L.stiff[j - 1];
    return a;
}

// The lattice as the kernels see it, its arrays at dev
DevLattice device_lattice(const Lattice& L, const double* dev) {
    const std::size_t n = static_cast<std::size_t>(L.N) + 1;
    const auto array = [&](LatticeArray k) { return dev + k * n; };
    DevLattice dl;
    dl.N = L.N;
    dl.dt = L.dt;
    dl.hdt = 0.5 * L.dt;
    dl.r = array(kR);
    dl.rp = array(kRp);
    dl.mass = array(kMass);
    dl.src = array(kSources);
    dl.kin = array(kKinetic);
    dl.dp = array(kDerivPlus);
    dl.dm = array(kDerivMinus);
    dl.ad = array(kAdvDiag);
    dl.au = array(kAdvUp);
    dl.al = array(kAdvDown);
    dl.lu = array(kLaplUp);
    dl.ll = array(kLaplDown);
    return dl;
}

// The work arrays as the kernels see them, after the lattice arrays at dev, and the control words at ctl
DevWork device_work(double* dev, std::size_t n, void* ctl) {
    DevWork W{};
    for (int k = 0; k < kWorkArrays; ++k) W.*kWorkMembers[k] = dev + (kLatticeArrays + k) * n;
    W.fail = static_cast<unsigned long long*>(ctl);
    W.step = reinterpret_cast<long long*>(static_cast<char*>(ctl) + 8);
    W.cuts = reinterpret_cast<unsigned long long*>(static_cast<char*>(ctl) + 16);
    return W;
}

// The arrays of a state in snapshot order, that of the first kSnapshotArrays work arrays (kWorkMembers)
std::array<Vec*, kSnapshotArrays> snapshot_fields(State& s) {
    return {&s.phi, &s.phidot, &s.psi, &s.prim.v, &s.prim.T, &s.prim.P, &s.cons.tau, &s.cons.Z};
}

// CUDA objects of one run, released in any case
struct Resources {
    double* dev = nullptr;          // lattice, work arrays, thermal table
    void* ctl = nullptr;            // fail key, step counter, cuts of the admissibility limiter
    double* host = nullptr;         // pinned: two snapshot slots
    unsigned long long* hfail = nullptr;  // pinned: fail key per slot
    cudaStream_t stream = nullptr;
    cudaEvent_t ready[2] = {nullptr, nullptr};                            // snapshot slot copied
    cudaEvent_t seg_begin[2] = {nullptr, nullptr}, seg_end[2] = {nullptr, nullptr};  // kernels of a segment
    cudaGraphExec_t exec = nullptr;
    ~Resources() {
        if (stream) cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        for (cudaEvent_t e : {ready[0], ready[1], seg_begin[0], seg_begin[1], seg_end[0], seg_end[1]})
            if (e) cudaEventDestroy(e);
        if (stream) cudaStreamDestroy(stream);
        if (host) cudaFreeHost(host);
        if (hfail) cudaFreeHost(hfail);
        if (dev) cudaFree(dev);
        if (ctl) cudaFree(ctl);
    }
};

// ------------------------------------------------------------------------------------------------
// The time loop
// ------------------------------------------------------------------------------------------------

// The time loop of one run with the device potential Pot: segments of steps between snapshots, launched as CUDA
// graphs of graph_steps steps where they fit; the host reads segment k back (its failure key and snapshot) while
// the GPU computes segment k + 1, in two slots of pinned memory.
template <class Pot>
class TimeLoop {
public:
    // Copies the lattice and the initial state s to the GPU
    TimeLoop(const Settings& settings, const Lattice& L, const Pot& V, const State& s, const GpuSettings& gs,
             Resources& res);
    // Runs the nsteps steps; sets info.kernel_seconds
    RunResult run(GpuInfo& info);

private:
    struct Segment {     // launched, not yet read back
        int slot;        // of its failure key and snapshot
        long long step;  // its last step
        bool snapshot;
    };
    void step();                        // one time step: three kernels, seven with fct
    bool apply_switches(long long at);  // the eta switches due at the start of step `at`; true if eta changed
    void build_graph();                 // a CUDA graph of graph_steps steps, captured again after each change of eta
    void launch(long long count);       // count steps, as graphs as far as they go
    long long segment_end(long long start) const;
    bool read_back(const Segment& seg);  // false when the run has failed by the end of seg
    double elapsed() const { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count(); }

    const Settings& settings_;
    const Lattice& L_;
    const Pot V_;
    const Scheme& S_;  // checked by read_scheme
    Resources& res_;
    const std::size_t n_;
    const int bs_, grid1_, grid_;
    const long long nsteps_, gsteps_, report_;
    const DevLattice dl_;
    const DevWork W_;
    double eta_;  // a kernel argument; eta_schedule changes it between steps (step() uses the current value)
    std::size_t next_switch_ = 0;
    State snapshot_;  // the state read back, for write_snapshot
    RunResult result_;
    long long next_report_;
    double kernel_ms_ = 0;  // GPU time of the kernels alone (the GPU may wait for snapshot output)
    std::chrono::steady_clock::time_point t0_;
};

template <class Pot>
TimeLoop<Pot>::TimeLoop(const Settings& settings, const Lattice& L, const Pot& V, const State& s,
                        const GpuSettings& gs, Resources& res)
    : settings_(settings),
      L_(L),
      V_(V),
      S_(settings.scheme),
      res_(res),
      n_(static_cast<std::size_t>(L.N) + 1),
      bs_(gs.block_size),
      grid1_(static_cast<int>((2 * n_ + bs_ - 1) / bs_)),  // step_part1: two threads per node
      grid_(static_cast<int>((n_ + bs_ - 1) / bs_)),
      nsteps_(settings.nsteps),
      gsteps_(gs.graph_steps),
      report_(progress_interval(settings)),
      dl_(device_lattice(L, res.dev)),
      W_(device_work(res.dev, n_, res.ctl)),
      eta_(settings.eta),
      snapshot_(s),
      next_report_(report_) {
    std::vector<double> h = lattice_arrays(L);
    h.resize((kLatticeArrays + kWorkArrays) * n_, 0.0);
    const std::array<Vec*, kSnapshotArrays> fields = snapshot_fields(snapshot_);  // the initial state
    for (int k = 0; k < kSnapshotArrays; ++k)
        std::copy(fields[k]->begin(), fields[k]->end(), h.begin() + (kLatticeArrays + k) * n_);
    CK(cudaMemcpy(res.dev, h.data(), h.size() * sizeof(double), cudaMemcpyHostToDevice));
    const unsigned long long ctl_init[3] = {kNoFailure, 0ULL, 0ULL};
    CK(cudaMemcpy(res.ctl, ctl_init, sizeof(ctl_init), cudaMemcpyHostToDevice));
}

template <class Pot>
void TimeLoop<Pot>::step() {
    cudaStream_t stream = res_.stream;
    step_part1<Pot><<<grid1_, bs_, 0, stream>>>(dl_, W_, V_, eta_);
    step_part2<Pot><<<grid_, bs_, 0, stream>>>(dl_, W_, V_, eta_, S_);
    step_part3<Pot><<<grid_, bs_, 0, stream>>>(dl_, W_, V_, eta_, S_);
    if (S_.fct.on) {
        fct_flux<<<grid_, bs_, 0, stream>>>(dl_, W_, S_.fct);
        fct_ratio<<<grid_, bs_, 0, stream>>>(dl_, W_);
        fct_limit<<<grid_, bs_, 0, stream>>>(dl_, W_, S_.fct);
        fct_apply<Pot><<<grid_, bs_, 0, stream>>>(dl_, W_, V_);
    }
}

template <class Pot>
bool TimeLoop<Pot>::apply_switches(long long at) {
    const std::vector<EtaSwitch>& switches = settings_.eta_schedule;
    const double before = eta_;
    while (next_switch_ < switches.size() && switches[next_switch_].step <= at) eta_ = switches[next_switch_++].eta;
    return eta_ != before;
}

// The graph holds eta, so it is captured again after each change of eta
template <class Pot>
void TimeLoop<Pot>::build_graph() {
    if (res_.exec) {
        CK(cudaStreamSynchronize(res_.stream));
        CK(cudaGraphExecDestroy(res_.exec));
        res_.exec = nullptr;
    }
    if (gsteps_ > 0 && nsteps_ >= gsteps_) {
        cudaGraph_t graph;
        CK(cudaStreamBeginCapture(res_.stream, cudaStreamCaptureModeThreadLocal));
        for (long long k = 0; k < gsteps_; ++k) step();
        CK(cudaStreamEndCapture(res_.stream, &graph));
        const cudaError_t e = cudaGraphInstantiate(&res_.exec, graph, 0);
        cudaGraphDestroy(graph);
        CK(e);
    }
}

template <class Pot>
void TimeLoop<Pot>::launch(long long count) {
    while (res_.exec && count >= gsteps_) {
        CK(cudaGraphLaunch(res_.exec, res_.stream));
        count -= gsteps_;
    }
    for (; count > 0; --count) step();
    CK(cudaGetLastError());
}

// The end of the segment after step `start`: the next multiple of psteps, but not past nsteps - last_snapshots, from
// where the steps run one at a time (each followed by a snapshot), nor past the next change of eta
template <class Pot>
long long TimeLoop<Pot>::segment_end(long long start) const {
    const long long ps = settings_.psteps;
    const long long last_from = nsteps_ - settings_.last_snapshots;
    long long end = std::min(nsteps_, (start / ps + 1) * ps);
    if (start >= last_from)
        end = start + 1;
    else if (end > last_from)
        end = last_from;
    const std::vector<EtaSwitch>& switches = settings_.eta_schedule;  // those left are all after `start`
    if (next_switch_ < switches.size()) end = std::min(end, switches[next_switch_].step);
    return end;
}

template <class Pot>
RunResult TimeLoop<Pot>::run(GpuInfo& info) {
    apply_switches(0);
    build_graph();
    t0_ = std::chrono::steady_clock::now();
    std::optional<Segment> pending;
    long long launched = 0;
    int slot = 0;
    bool failed = false;
    while (launched < nsteps_) {
        if (apply_switches(launched)) build_graph();
        const long long end = segment_end(launched);
        CK(cudaEventRecord(res_.seg_begin[slot], res_.stream));
        launch(end - launched);
        CK(cudaEventRecord(res_.seg_end[slot], res_.stream));
        launched = end;
        const bool snap = snapshot_after(settings_, launched);
        CK(cudaMemcpyAsync(res_.hfail + slot, W_.fail, sizeof(unsigned long long), cudaMemcpyDeviceToHost,
                           res_.stream));
        if (snap)  // the state, the first kSnapshotArrays work arrays
            CK(cudaMemcpyAsync(res_.host + static_cast<std::size_t>(slot) * kSnapshotArrays * n_, W_.phi,
                               kSnapshotArrays * n_ * sizeof(double), cudaMemcpyDeviceToHost, res_.stream));
        CK(cudaEventRecord(res_.ready[slot], res_.stream));
        if (pending && !read_back(*pending)) {
            failed = true;
            break;
        }
        pending = Segment{slot, launched, snap};
        slot ^= 1;
    }
    if (!failed && pending) read_back(*pending);
    CK(cudaStreamSynchronize(res_.stream));
    result_.seconds = elapsed();
    unsigned long long cuts = 0;
    CK(cudaMemcpy(&cuts, W_.cuts, sizeof cuts, cudaMemcpyDeviceToHost));
    result_.admissible_cuts = static_cast<long long>(cuts);
    info.kernel_seconds = 1e-3 * kernel_ms_;
    return result_;
}

// Waits for segment seg, adds its kernel time, and stops the run at its first non-finite value if that came by
// the end of seg; otherwise writes its snapshot and the progress line
template <class Pot>
bool TimeLoop<Pot>::read_back(const Segment& seg) {
    CK(cudaEventSynchronize(res_.ready[seg.slot]));
    float ms = 0;
    CK(cudaEventElapsedTime(&ms, res_.seg_begin[seg.slot], res_.seg_end[seg.slot]));
    kernel_ms_ += ms;
    const unsigned long long key = res_.hfail[seg.slot];  // (step * 6 + field) * N + node (finish_node)
    if (key != kNoFailure) {
        const unsigned long long N = static_cast<unsigned long long>(L_.N);
        const unsigned long long node = key % N;
        const unsigned long long field = key / N % 6ULL;
        const long long k = static_cast<long long>(key / N / 6ULL);
        if (k <= seg.step) {
            result_.steps = k;
            result_.error = "non-finite " + std::string(kCheckedFields[field]) + "[" + std::to_string(node) +
                            "] in step " + std::to_string(k);
            return false;
        }
    }
    result_.steps = seg.step;
    if (seg.snapshot) {
        const double* slot = res_.host + static_cast<std::size_t>(seg.slot) * kSnapshotArrays * n_;
        const std::array<Vec*, kSnapshotArrays> fields = snapshot_fields(snapshot_);
        for (int k = 0; k < kSnapshotArrays; ++k) std::copy(slot + k * n_, slot + (k + 1) * n_, fields[k]->begin());
        write_snapshot(settings_, L_, seg.step, snapshot_);
        ++result_.snapshots;
    }
    if (seg.step >= next_report_ && seg.step < nsteps_) {
        const double el = elapsed();
        std::printf("[field_fluid_cuda] step %lld/%lld  %.1f s elapsed, ~%.0f s left\n", seg.step, nsteps_, el,
                    el / static_cast<double>(seg.step) * static_cast<double>(nsteps_ - seg.step));
        std::fflush(stdout);
        while (next_report_ <= seg.step) next_report_ += report_;
    }
    return true;
}

}  // namespace

GpuInfo describe_device(int device) {
    GpuInfo g;
    int count = 0;
    CK(cudaGetDeviceCount(&count));
    if (device < 0 || device >= count)
        throw std::runtime_error("CUDA device " + std::to_string(device) + " not found (" + std::to_string(count) +
                                 " device(s))");
    cudaDeviceProp p;
    CK(cudaGetDeviceProperties(&p, device));
    g.name = p.name;
    g.cc_major = p.major;
    g.cc_minor = p.minor;
    g.multiprocessors = p.multiProcessorCount;
    g.memory_gb = static_cast<double>(p.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0);
    int drv = 0, rt = 0;
    cudaDriverGetVersion(&drv);
    cudaRuntimeGetVersion(&rt);
    g.driver = std::to_string(drv / 1000) + "." + std::to_string((drv % 1000) / 10);
    g.runtime = std::to_string(rt / 1000) + "." + std::to_string((rt % 1000) / 10);
    return g;
}

RunResult evolve_gpu(const Settings& settings, const Lattice& L, const potential::cpu::Potential& V, const State& s,
                     const GpuSettings& gs, GpuInfo& info) {
    if (gs.block_size < 32 || gs.block_size > 1024 || gs.block_size % 32 != 0)
        throw std::runtime_error("block_size must be a multiple of 32 between 32 and 1024");
    CK(cudaSetDevice(gs.device));
    const std::size_t n = static_cast<std::size_t>(L.N) + 1;
    Resources res;
    CK(cudaMalloc(&res.dev, (kLatticeArrays + kWorkArrays) * n * sizeof(double)));
    CK(cudaMalloc(&res.ctl, 24));
    CK(cudaMallocHost(&res.host, 2 * kSnapshotArrays * n * sizeof(double)));
    CK(cudaMallocHost(&res.hfail, 2 * sizeof(unsigned long long)));
    CK(cudaStreamCreateWithFlags(&res.stream, cudaStreamNonBlocking));
    for (cudaEvent_t* e : {&res.ready[0], &res.ready[1], &res.seg_begin[0], &res.seg_begin[1], &res.seg_end[0],
                           &res.seg_end[1]})
        CK(cudaEventCreate(e));
    // the potential on the GPU, made from the host's (the conformal one copies the table of J_b to the device)
    if (const auto* polynomial = dynamic_cast<const potential::cpu::PolynomialPotential*>(&V)) {
        const potential::gpu::PolynomialPotential device_potential(*polynomial);
        return TimeLoop<potential::gpu::PolynomialPotential::View>(settings, L, device_potential.view(), s, gs, res)
            .run(info);
    }
    if (const auto* conformal = dynamic_cast<const potential::cpu::ConformalPotential*>(&V)) {
        const potential::gpu::ConformalPotential device_potential(*conformal);
        return TimeLoop<potential::gpu::ConformalPotential::View>(settings, L, device_potential.view(), s, gs, res)
            .run(info);
    }
    throw std::runtime_error("this potential has no GPU version");
}

}  // namespace ffcuda
