/*!
 * \file test_conserved_to_primitive_gpu.cu
 *
 * \brief primitive_variables::ConservedToPrimitive on the GPU against the CPU: with pure radiation the same values
 * and reports; with the view of the conformal potential those of the CPU potential up to the last bits of CUDA's
 * log, exp and asinh (relative 1e-12); the same status for a node that fails.
 */
#include <limits>
#include <string>
#include <vector>

#include <cuda_runtime.h>

#include "check.hpp"
#include "potential/conformal/conformal_potential.cuh"
#include "primitive_variables/conserved_to_primitive.hpp"
#include "primitive_variables/variables.hpp"
#include "thermodynamics/radiation.hpp"

namespace
{

using primitive_variables::ConservedToPrimitive;
using primitive_variables::ConservedVariables;
using primitive_variables::ConversionReport;
using primitive_variables::PrimitiveVariables;
using primitive_variables::Status;

/*!
 * \brief The conversion of the nodes with a potential.
 * \tparam Potential the class of the potential on the device
 * \param V the potential
 * \param u the nodes' conserved variables
 * \param phi the nodes' fields (GeV)
 * \param start the temperatures to start from (GeV)
 * \param n the number of nodes
 * \param x the primitive variables of the nodes
 * \param report the reports of their conversions
 */
template<class Potential>
__global__ void convert(Potential V, const ConservedVariables* u, const double* phi, const double* start, int n,
                        PrimitiveVariables* x, ConversionReport* report)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if(i < n)
    {
        const ConservedToPrimitive<Potential> to_primitive(V);
        PrimitiveVariables y{start[i], 0., 0.};
        to_primitive(y, u[i], phi[i], report[i]);
        x[i] = y;
    }
}

/*!
 * \brief A copy of an array on the device.
 * \tparam Value the type of the values
 * \param values the values
 * \return the copy (to be freed with cudaFree)
 */
template<class Value>
Value* on_device(const std::vector<Value>& values)
{
    Value* copy = nullptr;
    cudaMalloc(&copy, values.size() * sizeof(Value));
    cudaMemcpy(copy, values.data(), values.size() * sizeof(Value), cudaMemcpyHostToDevice);
    return (copy);
}

/*!
 * \brief Checks the conversion with a potential on the GPU against that with a potential on the CPU.
 * \tparam DevicePotential the class of the potential on the device
 * \tparam HostPotential the class of the potential on the host
 * \param name the potential, for the messages
 * \param device the potential on the device
 * \param host the potential on the host
 * \param u the nodes' conserved variables
 * \param phi the nodes' fields (GeV)
 * \param start the temperatures to start from (GeV)
 * \param tolerance the relative tolerance (0: the same values and the same numbers of iterations)
 */
template<class DevicePotential, class HostPotential>
void check_gpu(const std::string& name, const DevicePotential& device, const HostPotential& host,
               const std::vector<ConservedVariables>& u, const std::vector<double>& phi,
               const std::vector<double>& start, double tolerance)
{
    const int n = static_cast<int>(u.size());
    ConservedVariables* u_device = on_device(u);
    double* phi_device = on_device(phi);
    double* start_device = on_device(start);
    PrimitiveVariables* x_device = nullptr;
    ConversionReport* report_device = nullptr;
    cudaMalloc(&x_device, n * sizeof(PrimitiveVariables));
    cudaMalloc(&report_device, n * sizeof(ConversionReport));
    convert<<<(n + 63) / 64, 64>>>(device, u_device, phi_device, start_device, n, x_device, report_device);
    if(!check::that(name + ": the kernel", cudaDeviceSynchronize() == cudaSuccess))
    {
        return;
    }
    std::vector<PrimitiveVariables> x(n);
    std::vector<ConversionReport> report(n);
    cudaMemcpy(x.data(), x_device, n * sizeof(PrimitiveVariables), cudaMemcpyDeviceToHost);
    cudaMemcpy(report.data(), report_device, n * sizeof(ConversionReport), cudaMemcpyDeviceToHost);
    cudaFree(u_device);
    cudaFree(phi_device);
    cudaFree(start_device);
    cudaFree(x_device);
    cudaFree(report_device);

    const ConservedToPrimitive<HostPotential> to_primitive(host);
    for(int i = 0; i < n; ++i)
    {
        PrimitiveVariables y{start[i], 0., 0.};
        ConversionReport expected;
        to_primitive(y, u[i], phi[i], expected);
        const std::string at = " on the GPU (" + name + ", node " + std::to_string(i) + ")";
        check::that(std::string("status ") + primitive_variables::reason(expected.status) + at,
                    report[i].status == expected.status);
        if(tolerance == 0.)
        {
            check::that("iterations" + at, report[i].iterations == expected.iterations);
        }
        if(!expected.failed())
        {
            check::close("T" + at, x[i].T, y.T, tolerance);
            check::close("v" + at, x[i].v, y.v, tolerance, tolerance);
            check::close("p" + at, x[i].p, y.p, tolerance);
        }
    }
}

}  /* namespace */

int main()
{
    const double kPi = 3.14159265358979323846;
    const potential::cpu::ConformalPotential cpu(0.3, 57, 10000, 28, 90, THERMAL_FUNCTIONS_DATA_DIR);
    std::vector<ConservedVariables> u;
    std::vector<double> phi, start;
    for(const double T : {500., 1140., 2000.})
    {
        for(const double f : {0., 1000., 3000.})
        {
            for(const double v : {0., 0.5, -0.95})
            {
                u.push_back(primitive_variables::conserved(cpu, f, T, v));
                phi.push_back(f);
                start.push_back(0.8 * T);
            }
        }
    }
    /* a node that fails: tau not a number */
    u.push_back(ConservedVariables{std::numeric_limits<double>::quiet_NaN(), 0.});
    phi.push_back(0.);
    start.push_back(1000.);

    /* pure radiation: only +, -, *, / and sqrt, correctly rounded on both */
    const check::Radiation radiation{kPi * kPi / 90 * 106.75};
    check_gpu("radiation", radiation, radiation, u, phi, start, 0.);

    /* the conformal model: the view of the GPU potential against the CPU potential */
    const potential::gpu::ConformalPotential gpu(cpu);
    check_gpu("conformal", gpu.view(), cpu, u, phi, start, 1e-12);
    return (check::result());
}
