/*!
 * \file conformal_potential.cuh
 *
 * \brief potential::gpu::ConformalPotential: potential::cpu::ConformalPotential (conformal_potential.hpp) on
 * the GPU, with the table of its bosonic thermal function on the device; kernels take its view(),
 * potential::gpu::ConformalPotentialView, passed by value.
 *
 * Every expression is written as in the host code, with the same operation order; compile with
 * --fmad=false, so that no multiply-adds are fused. pow with an integer exponent is evaluated correctly
 * rounded (thermal_functions::gpu::ipow), as the host library does almost always; log comes from the CUDA
 * math library and can differ from the host's in the last bit. The constants the host computes with its own
 * math library (pi^2, pi^4, the log of the renormalisation scale, powers of gBL) come from
 * cpu::ConformalPotential::constants(), so that they are the same values.
 */
#ifndef POTENTIAL_CONFORMAL_CONFORMAL_POTENTIAL_CUH_
#define POTENTIAL_CONFORMAL_CONFORMAL_POTENTIAL_CUH_

#include <cuda_runtime.h>

#include "bosonic_thermal_functions.cuh"
#include "potential/conformal/conformal_potential.hpp"

namespace potential
{

namespace gpu
{

/*! The bosonic thermal function J_b of the Z' loop on the GPU */
using BosonicThermalFunction =
    thermal_functions::gpu::BosonicThermalFunction<kThermalTableIntervals, kThermalTableDegree>;

/*!
 * \brief What a kernel takes of a gpu::ConformalPotential: its constants and the view of its bosonic thermal
 * function (trivially copyable, passed by value).
 */
struct ConformalPotentialView : ConformalConstants
{
    BosonicThermalFunction::View bosonic;  /*!< J_b of the Z' loop */

    /*!
     * \brief The Z' mass squared.
     * \param phi the field (GeV)
     * \return M_Z'^2
     */
    __device__ double MZp2(double phi) const
    {
        return (c_MZ * thermal_functions::gpu::ipow(phi, 2));
    }

    /*!
     * \brief The field derivative of the Z' mass squared.
     * \param phi the field (GeV)
     * \return d M_Z'^2 / dphi
     */
    __device__ double dMZp2dphi(double phi) const
    {
        return (c_dMZ * phi);
    }

    /*!
     * \brief The Coleman-Weinberg potential of the Z' loop.
     * \param phi the field (GeV)
     * \return V0(phi)
     */
    __device__ double V0(double phi) const
    {
        if(phi > 0.)
        {
            const double a = log(phi);
            const double b = 2.0 * a - log_s - 0.5;
            const double phi2 = phi * phi;
            return (c_V0 * (phi2 * phi2) * b);
        }
        return (0.);
    }

    /*!
     * \brief The vacuum energy, as cpu::ConformalPotential::V_vacuum.
     * \param phi the field (GeV)
     * \return V0(phi)
     */
    __device__ double V_vacuum(double phi) const
    {
        return (V0(phi));
    }

    /*!
     * \brief The field derivative of the Coleman-Weinberg potential.
     * \param phi the field (GeV)
     * \return dV0/dphi
     */
    __device__ double dV0dphi(double phi) const
    {
        if(phi > 0)
        {
            const double phi2 = phi * phi;
            return (c_dV0 * phi2 * phi * (2.0 * log(phi) - log_s));
        }
        return (0.);
    }

    /*!
     * \brief The potential, as cpu::ConformalPotential::V.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \return V_T(phi, T)
     */
    __device__ double VT(double phi, double T) const
    {
        const double T2 = T * T;
        const double T4 = T2 * T2;
        double y = 0;
        y += nZp * bosonic(MZp2(phi) / T2);
        y -= nb * kPi4 / 45.;
        y -= nf * 7 * kPi4 / 360.;
        return (V0(phi) + y * T4 / (2 * kPi * kPi));
    }

    /*!
     * \brief The field derivative of the potential, as cpu::ConformalPotential::dV_dphi.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \return dV_T/dphi
     */
    __device__ double dVTdphi(double phi, double T) const
    {
        const double T2 = T * T;
        double y = 0;
        y += nZp * (T2 / (2 * kPi2)) * dMZp2dphi(phi) * bosonic.derivative<1>(MZp2(phi) / T2);
        return (dV0dphi(phi) + y);
    }

    /*!
     * \brief The potential and its first three temperature derivatives, as
     * cpu::ConformalPotential::T_derivatives, with each J_b evaluated once.
     * \param phi the field (GeV)
     * \param T the temperature (GeV)
     * \param out V_T, dV_T/dT, d^2V_T/dT^2, d^3V_T/dT^3
     */
    __device__ void T_derivatives(double phi, double T, double out[4]) const
    {
        const double T2 = T * T;
        const double T3 = T2 * T;
        const double T4 = T2 * T2;
        const double T5 = T2 * T3;
        const double m2 = MZp2(phi);
        const double z = m2 / T2;
        const bool full = phi > 0 && z > kZTiny;
        double j[4]; /* J_b and its derivatives */
        bosonic.derivatives(z, full ? 3 : 1, j);
        const double J0 = j[0];
        const double J1 = j[1];
        double y;
        y = 0;
        y += nZp * J0;
        y -= nb * kPi4 / 45.;
        y -= nf * 7 * kPi4 / 360.;
        out[0] = V0(phi) + y * T4 / (2 * kPi * kPi);
        y = 0;
        y += nZp * (2 * T3 / kPi2) * J0 - nZp * (T / kPi2) * m2 * J1;
        out[1] = consistent ? y - (4 * T3 * nb * kPi4 / 45. + 4 * T3 * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                            : y - 4 * T3 * nb * kPi4 / 45. - 4 * T3 * nf * 7 * kPi4 / 360.;
        if(full)
        {
            const double J2 = j[2];
            const double J3 = j[3];
            y = 0;
            y += nZp * 6 * (T2 / kPi2) * J0 - nZp * m2 * (5 / kPi2) * J1 +
                 (consistent ? nZp * 2 * thermal_functions::gpu::ipow(m2, 2) / (T2 * kPi2) * J2
                             : nZp * thermal_functions::gpu::ipow(m2, 2) / (2 * T2 * kPi2) * J2);
            out[2] = consistent ? y - (12 * T2 * nb * kPi4 / 45. + 12 * T2 * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                                : y - 12 * T2 * nb * kPi4 / 45. - 12 * T2 * nf * 7 * kPi4 / 360.;
            y = 0;
            y += nZp * 12 * (T / kPi2) * J0 - nZp * (12 / (T * kPi2)) * m2 * J1 +
                 nZp * thermal_functions::gpu::ipow(m2, 2) * ((consistent ? 6 : 9) / (T3 * kPi2)) * J2 -
                 nZp * thermal_functions::gpu::ipow(m2, 3) * ((consistent ? 4 : 1) / (T5 * kPi2)) * J3;
            out[3] = consistent ? y - (24 * T * nb * kPi4 / 45. + 24 * T * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                                : y - 24 * T * nb * kPi4 / 45. - 24 * T * nf * 7 * kPi4 / 360.;
        }
        else
        {
            y = 0;
            y += nZp * 6 * (T2 / kPi2) * J0 - nZp * m2 * (5 / kPi2) * J1;
            out[2] = consistent ? y - (12 * T2 * nb * kPi4 / 45. + 12 * T2 * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                                : y - 12 * T2 * nb * kPi4 / 45. - 12 * T2 * nf * 7 * kPi4 / 360.;
            y = 0;
            y += nZp * 12 * (T / kPi2) * J0 - nZp * (12 / (T * kPi2)) * m2 * J1;
            out[3] = consistent ? y - (24 * T * nb * kPi4 / 45. + 24 * T * nf * 7 * kPi4 / 360.) / (2 * kPi * kPi)
                                : y - 24 * T * nb * kPi4 / 45. - 24 * T * nf * 7 * kPi4 / 360.;
        }
    }

private:
    static constexpr double kPi = 3.14159265358979323846;  /*!< pi */
    /*! as in conformal_potential.cpp: for z <= kZTiny the T derivatives take the phi = 0 expressions */
    static constexpr double kZTiny = 1e-100;
};

/*!
 * \brief cpu::ConformalPotential with the table of its bosonic thermal function on the GPU, which it owns.
 */
class ConformalPotential : public cpu::ConformalPotential
{
public:
    using View = ConformalPotentialView;  /*!< what kernels take */

    /*!
     * \brief The potential of the host, with the table of its bosonic thermal function copied to the current device.
     * \param potential the potential on the CPU
     * \throw std::runtime_error if the table cannot be copied
     */
    explicit ConformalPotential(const cpu::ConformalPotential& potential)
        : cpu::ConformalPotential(potential), bosonic_gpu_(potential.bosonic_thermal_function())
    {
    }

    /*!
     * \brief What kernels take.
     * \return the constants of the potential and the view of its bosonic thermal function (valid while this
     * object lives)
     */
    View view() const
    {
        View v;
        static_cast<ConformalConstants&>(v) = constants();
        v.bosonic = bosonic_gpu_.view();
        return (v);
    }

private:
    BosonicThermalFunction bosonic_gpu_;  /*!< J_b of the Z' loop, with its table on the device */
};

}  /* namespace gpu */

}  /* namespace potential */

#endif /* POTENTIAL_CONFORMAL_CONFORMAL_POTENTIAL_CUH_ */
