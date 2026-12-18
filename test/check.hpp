/*!
 * \file check.hpp
 *
 * \brief Minimal checks for CTest: each failed check prints a line; a test returns check::result().
 * (Not assert: it does nothing in Release builds.)
 */
#ifndef BUBBLE_DYNAMICS_TEST_CHECK_HPP_
#define BUBBLE_DYNAMICS_TEST_CHECK_HPP_

#include <cmath>
#include <cstdio>
#include <string>

namespace check
{

/*! The number of failed checks */
inline int failures = 0;

/*!
 * \brief Checks |actual - expected| <= tolerance * max(|expected|, floor).
 * \param what the check, for the message
 * \param actual the value
 * \param expected the expected value
 * \param tolerance the relative tolerance
 * \param floor the scale below which the tolerance is absolute
 * \return whether the check passed
 */
inline bool close(const std::string& what, double actual, double expected, double tolerance, double floor = 0)
{
    const double scale = std::fmax(std::fabs(expected), floor);
    const bool ok = std::fabs(actual - expected) <= tolerance * scale;
    if(!ok)
    {
        std::printf("FAIL %s: %.17g, expected %.17g (relative difference %.3g, tolerance %.3g)\n", what.c_str(),
                    actual, expected, std::fabs(actual - expected) / scale, tolerance);
        ++failures;
    }
    return (ok);
}

/*!
 * \brief Checks a condition.
 * \param what the check, for the message
 * \param condition the condition
 * \return the condition
 */
inline bool that(const std::string& what, bool condition)
{
    if(!condition)
    {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
    return (condition);
}

/*!
 * \brief The result of a test, for its exit code.
 * \return 0 if every check passed, 1 otherwise
 */
inline int result()
{
    if(failures == 0)
    {
        std::printf("all checks passed\n");
    }
    return (failures == 0 ? 0 : 1);
}

/*!
 * \brief A central difference.
 * \param f the function
 * \param x the point
 * \param h the step
 * \return (f(x + h) - f(x - h)) / (2 h)
 */
template<class F>
double central_difference(F f, double x, double h)
{
    return ((f(x + h) - f(x - h)) / (2 * h));
}

/*!
 * \brief A point, for the messages.
 * \param phi the field (GeV)
 * \param T the temperature (GeV)
 * \return " (phi = ..., T = ...)"
 */
inline std::string at(double phi, double T)
{
    char text[64];
    std::snprintf(text, sizeof text, " (phi = %g, T = %g)", phi, T);
    return (text);
}

}  /* namespace check */

#endif /* BUBBLE_DYNAMICS_TEST_CHECK_HPP_ */
