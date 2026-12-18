/*!
 * \file test_from_conserved_gpu.cu
 *
 * \brief primitive_variables::from_conserved on the GPU against the CPU: with pure radiation the same values;
 * with the view of the conformal potential those of the CPU potential up to the last bits of CUDA's log, exp and
 * asinh (relative 1e-12); the same status for a node that fails.
 */
#include <limits>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "check.hpp"
#include "potential/conformal/conformal_potential.cuh"
#include "primitive_variables/from_conserved.hpp"
#include "thermodynamics/radiation.hpp"

namespace
{

using primitive_variables::PrimitiveVariables;
using primitive_variables::Status;
using thermodynamics::EquationOfState;

/*!
 * \brief The conversion of the nodes with the equation of state of a potential.
 * \tparam Potential the class of the potential on the device
 * \param potential the potential
 * \param tau the nodes' tau
 * \param Z the nodes' Z
 * \param phi the nodes' fields (GeV)
 * \param start the temperatures to start from (GeV)
 * \param n the number of nodes
 * \param x the primitive variables of the nodes
 * \param status how their conversions ended
 */
template<class Potential>
__global__ void convert(Potential potential, const double* tau, const double* Z, const double* phi,
                        const double* start, int n, PrimitiveVariables* x, Status* status)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        const EquationOfState<Potential> eos(potential);
        PrimitiveVariables y{start[i], 0., 0.};
        status[i] = primitive_variables::from_conserved(eos, tau[i], Z[i], phi[i], y);
        x[i] = y;
    }
}

/*!
 * \brief Checks the conversion with a potential on the GPU against that with a potential on the CPU.
 * \tparam DevicePotential the class of the potential on the device
 * \tparam HostPotential the class of the potential on the host
 * \param name the potential, for the messages
 * \param device the potential on the device
 * \param host the potential on the host
 * \param tau the nodes' tau
 * \param Z the nodes' Z
 * \param phi the nodes' fields (GeV)
 * \param start the temperatures to start from (GeV)
 * \param tolerance the relative tolerance (0: the same values)
 */
template<class DevicePotential, class HostPotential>
void check_gpu(const std::string& name, const DevicePotential& device, const HostPotential& host,
               const std::vector<double>& tau, const std::vector<double>& Z, const std::vector<double>& phi,
               const std::vector<double>& start, double tolerance)
{
    const int n = static_cast<int>(tau.size());
    const std::vector<const std::vector<double>*> inputs = {&tau, &Z, &phi, &start};
    double* in_device[4] = {nullptr, nullptr, nullptr, nullptr};
    for(int k = 0; k < 4; ++k)
    {
        cudaMalloc(&in_device[k], n * sizeof(double));
        cudaMemcpy(in_device[k], inputs[k]->data(), n * sizeof(double), cudaMemcpyHostToDevice);
    }
    PrimitiveVariables* x_device = nullptr;
    Status* status_device = nullptr;
    cudaMalloc(&x_device, n * sizeof(PrimitiveVariables));
    cudaMalloc(&status_device, n * sizeof(Status));
    convert<<<(n + 63) / 64, 64>>>(device, in_device[0], in_device[1], in_device[2], in_device[3], n, x_device,
                                    status_device);
    if(!check::that(name + ": the kernel", cudaDeviceSynchronize() == cudaSuccess))
    {
        return;
    }
    std::vector<PrimitiveVariables> x(n);
    std::vector<Status> status(n);
    cudaMemcpy(x.data(), x_device, n * sizeof(PrimitiveVariables), cudaMemcpyDeviceToHost);
    cudaMemcpy(status.data(), status_device, n * sizeof(Status), cudaMemcpyDeviceToHost);
    for(double* p : in_device)
    {
        cudaFree(p);
    }
    cudaFree(x_device);
    cudaFree(status_device);

    const EquationOfState<HostPotential> eos(host);
    for(int i = 0; i < n; ++i)
    {
        PrimitiveVariables y{start[i], 0., 0.};
        const Status expected = primitive_variables::from_conserved(eos, tau[i], Z[i], phi[i], y);
        const std::string at = " on the GPU (" + name + ", node " + std::to_string(i) + ")";
        check::that(std::string("status ") + primitive_variables::reason(expected) + at, status[i] == expected);
        if(expected == Status::converged)
        {
            check::close("T" + at, x[i].T, y.T, tolerance);
            check::close("p" + at, x[i].p, y.p, tolerance);
            check::close("v" + at, x[i].v, y.v, tolerance, tolerance);
        }
    }
}

}  /* namespace */

int main()
{
    const double kPi = 3.14159265358979323846;
    const potential::cpu::ConformalPotential cpu(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    const EquationOfState<potential::cpu::ConformalPotential> eos(cpu);
    std::vector<double> tau, Z, phi, start;
    for(const double T : {500., 1140., 2000.})
    {
        for(const double f : {0., 1000., 3000.})
        {
            for(const double v : {0., 0.5, -0.95})
            {
                const thermodynamics::Quantities q = eos(f, T);
                const double gamma2 = 1 / (1 - v * v);
                tau.push_back(q.w * gamma2 - q.p);
                Z.push_back(q.w * gamma2 * v);
                phi.push_back(f);
                start.push_back(0.8 * T);
            }
        }
    }
    /* a node that fails: tau not a number */
    tau.push_back(std::numeric_limits<double>::quiet_NaN());
    Z.push_back(0.);
    phi.push_back(0.);
    start.push_back(1000.);

    /* pure radiation: only +, -, *, / and sqrt, correctly rounded on both */
    const check::Radiation radiation{kPi * kPi / 90 * 106.75};
    check_gpu("radiation", radiation, radiation, tau, Z, phi, start, 0.);

    /* the conformal model: the view of the GPU potential against the CPU potential */
    const potential::gpu::ConformalPotential gpu(cpu);
    check_gpu("conformal", gpu.view(), cpu, tau, Z, phi, start, 1e-12);
    return (check::result());
}
