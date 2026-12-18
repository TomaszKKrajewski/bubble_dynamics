/*!
 * \file conserved_to_primitive.hpp
 *
 * \brief The conversion of the conserved variables of the plasma at a node to its primitive ones (variables.hpp),
 * on the CPU and the GPU (Csolver.pyx): primitive_variables::ConservedToPrimitive, a class template over the
 * potential, set up once and applied to each node, which tells how each conversion went in a
 * primitive_variables::ConversionReport. The interface follows RePrimAnd's (con2prim_mhd and c2p_mhd_report,
 * github.com/wokast/RePrimAnd).
 *
 * Since tau + p = w gamma^2 and v = Z / (tau + p), the temperature is the root of
 *
 *     f(T) = tau + p(phi, T) - (w + sqrt(w^2 + 4 Z^2)) / 2,
 *
 * found by Halley's method (Newton's step with Halley's correction where it stays small, as
 * scipy.optimize.newton) from the temperature the node had; then p = p(phi, T) and v = Z / (tau + p).
 *
 * Errors: Csolver.pyx dropped them to release the GIL (a vanishing derivative raised RuntimeError there, as no
 * convergence does in scipy); the conversion reports them, on the device too. The CPU conversion of all nodes
 * throws them (primitive_variables.hpp).
 */
#ifndef PRIMITIVE_VARIABLES_CONSERVED_TO_PRIMITIVE_HPP_
#define PRIMITIVE_VARIABLES_CONSERVED_TO_PRIMITIVE_HPP_

#include <math.h>

#include <cstdio>
#include <string>

#include "potential/potential.hpp"
#include "primitive_variables/variables.hpp"
#include "thermodynamics/equation_of_state.hpp"

namespace primitive_variables
{

/*! How a conversion ended */
enum class Status
{
    converged,             /*!< the root, with T > 0 and |v| < 1 */
    vanishing_derivative,  /*!< f'(T) = 0 on the way */
    no_convergence,        /*!< no root to the tolerance in the iterations allowed */
    unphysical             /*!< a root with T <= 0 or |v| >= 1, or values that are not finite */
};

/*!
 * \brief How a conversion ended, for messages.
 * \param status how the conversion ended
 * \return a description
 */
CUDA_HOST_DEVICE inline const char* reason(Status status)
{
    switch(status)
    {
        case Status::converged:
        {
            return ("converged");
        }
        case Status::vanishing_derivative:
        {
            return ("the derivative of the equation for T vanished");
        }
        case Status::no_convergence:
        {
            return ("no convergence");
        }
        default:
        {
            return ("no physical solution (T <= 0, |v| >= 1 or not finite)");
        }
    }
}

/*! How a conversion went, for its caller (RePrimAnd's c2p_mhd_report) */
struct ConversionReport
{
    Status status;         /*!< how it ended */
    int iterations;        /*!< the iterations it took */
    ConservedVariables u;  /*!< the conserved variables it converted */
    double phi;            /*!< the field at the node (GeV) */
    double T_start;        /*!< the temperature it started from (GeV) */

    /*!
     * \brief Whether the conversion failed.
     * \return true unless it converged
     */
    CUDA_HOST_DEVICE bool failed() const
    {
        return (status != Status::converged);
    }

    /*!
     * \brief How the conversion went, for messages (RePrimAnd's debug_message).
     * \return how it ended, after how many iterations, and from what
     */
    std::string message() const
    {
        char text[320];
        std::snprintf(text, sizeof text,
                      "%s after %d iterations (tau = %.17g, Z = %.17g, phi = %.17g, starting from T = %.17g)",
                      reason(status), iterations, u.tau, u.Z, phi, T_start);
        return (text);
    }
};

/*! The most iterations of a conversion, by default (Csolver.pyx) */
constexpr int kMaxIterations = 100;
/*! The absolute tolerance on T by default (Csolver.pyx) */
constexpr double kAbsoluteTolerance = 1.11e-16;
/*! The relative tolerance on T by default (Csolver.pyx) */
constexpr double kRelativeTolerance = 1.48e-8;

/*!
 * \brief The conversion of the conserved variables of a node to its primitive ones (RePrimAnd's con2prim_mhd).
 * \tparam Potential the class of the potential, with VT(phi, T) and T_derivatives(phi, T) (CPU or GPU, as for
 * thermodynamics::energy_density)
 */
template<class Potential>
class ConservedToPrimitive
{
public:
    /*!
     * \brief The conversion with a potential, which it refers to, and its accuracy: the iteration stops when the
     * step |dT| <= absolute_tolerance + relative_tolerance |T|.
     * \param V the potential (it must outlive the conversion)
     * \param max_iterations the most iterations of a conversion
     * \param absolute_tolerance the absolute tolerance on T (GeV)
     * \param relative_tolerance the relative tolerance on T
     */
    CUDA_HOST_DEVICE explicit ConservedToPrimitive(const Potential& V, int max_iterations = kMaxIterations,
                                                   double absolute_tolerance = kAbsoluteTolerance,
                                                   double relative_tolerance = kRelativeTolerance)
        : V_(V), max_iterations_(max_iterations), absolute_tolerance_(absolute_tolerance),
          relative_tolerance_(relative_tolerance)
    {
    }

    /*!
     * \brief The primitive variables of a node from its conserved ones.
     * \param x on entry: the temperature to start from (x.T); on success the primitive variables, else unchanged
     * \param u the conserved variables
     * \param phi the field at the node (GeV)
     * \param report how the conversion went
     */
    NV_EXEC_CHECK_DISABLE
    CUDA_HOST_DEVICE void operator()(PrimitiveVariables& x, const ConservedVariables& u, double phi,
                                     ConversionReport& report) const
    {
        report = ConversionReport{Status::converged, 0, u, phi, x.T};
        double T = x.T, T0 = x.T;
        bool converged = false;
        for(int iteration = 1; iteration <= max_iterations_; ++iteration)
        {
            report.iterations = iteration;
            /* p, w and their derivatives at T0 from one evaluation of V_T and its temperature derivatives */
            const potential::TemperatureDerivatives VT = V_.T_derivatives(phi, T0);
            const double p = thermodynamics::pressure(VT), w = thermodynamics::enthalpy_density(VT, T0);
            const double dp = thermodynamics::dpdT(VT), d2p = thermodynamics::d2pdT2(VT);
            const double dw = thermodynamics::dwdT(VT, T0), d2w = thermodynamics::d2wdT2(VT, T0);
            const double root = sqrt(w * w + 4 * u.Z * u.Z);

            const double f = u.tau + p - 0.5 * (w + root);
            if(f == 0.)
            {
                converged = true;
                break;
            }
            const double f1 = dp - 0.5 * (dw + (w * dw) / root);
            if(f1 == 0)
            {
                report.status = Status::vanishing_derivative;
                return;
            }
            /*
             * f'' as in Csolver.pyx, whose last term has an extra dw (w dw) / root: it only changes Halley's
             * correction, not the root
             */
            const double f2 = d2p - 0.5 * (d2w + ((w * d2w + dw * dw) * root - (dw + (w * dw)) * (w * dw) / root) /
                                                     (w * w + 4 * u.Z * u.Z));
            double step = f / f1;
            /* Halley's correction, only while it is small: otherwise it may send T the other way */
            const double halley = step * f2 / f1 / 2;
            if(fabs(halley) < 1.)
            {
                step /= 1.0 - halley;
            }
            T = T0 - step;
            if(fabs(T - T0) <= absolute_tolerance_ + relative_tolerance_ * fabs(T))
            {
                converged = true;
                break;
            }
            T0 = T;
        }
        if(!converged)
        {
            report.status = Status::no_convergence;
            return;
        }
        const double p = thermodynamics::pressure(V_, phi, T);
        const double v = u.Z / (u.tau + p);
        /* also false for values that are not finite */
        if(!(T > 0 && fabs(v) < 1))
        {
            report.status = Status::unphysical;
            return;
        }
        x = PrimitiveVariables{T, v, p};
    }

private:
    const Potential& V_;         /*!< the potential */
    int max_iterations_;         /*!< the most iterations of a conversion */
    double absolute_tolerance_;  /*!< the absolute tolerance on T (GeV) */
    double relative_tolerance_;  /*!< the relative tolerance on T */
};

}  /* namespace primitive_variables */

#endif /* PRIMITIVE_VARIABLES_CONSERVED_TO_PRIMITIVE_HPP_ */
