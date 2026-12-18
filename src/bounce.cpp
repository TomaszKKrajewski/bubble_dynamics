#include "bounce.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {

const double kPi = 3.14159265358979323846;
const double kRtol = 1e-10;     // relative tolerance of the integration
const double kXtol = 1e-14;     // relative tolerance of the bisection in x
const double kMatchTol = 1e-6;  // relative difference of the bracketing shots where the tail takes over

// Dormand-Prince 5(4) tableau and Hairer's dense output (dopri5)
constexpr double c2 = 1. / 5, c3 = 3. / 10, c4 = 4. / 5, c5 = 8. / 9;
constexpr double a21 = 1. / 5;
constexpr double a31 = 3. / 40, a32 = 9. / 40;
constexpr double a41 = 44. / 45, a42 = -56. / 15, a43 = 32. / 9;
constexpr double a51 = 19372. / 6561, a52 = -25360. / 2187, a53 = 64448. / 6561, a54 = -212. / 729;
constexpr double a61 = 9017. / 3168, a62 = -355. / 33, a63 = 46732. / 5247, a64 = 49. / 176, a65 = -5103. / 18656;
constexpr double b1 = 35. / 384, b3 = 500. / 1113, b4 = 125. / 192, b5 = -2187. / 6784, b6 = 11. / 84;
constexpr double e1 = 71. / 57600, e3 = -71. / 16695, e4 = 71. / 1920, e5 = -17253. / 339200, e6 = 22. / 525,
                 e7 = -1. / 40;
constexpr double d1 = -12715105075. / 11282082432., d3 = 87487479700. / 32700410799., d4 = -10690763975. / 1880347072.,
                 d5 = 701980252875. / 199316789632., d6 = -1453857185. / 822651844., d7 = 69997945. / 29380423.;

using Y = std::array<double, 4>;  // phi, phi', K = int r^2 phi'^2/2 dr, U = int r^2 (V - V(0)) dr

// The bounce equation at temperature T, with the integrands of K and U.
struct Equation {
    const potential::cpu::Potential& V;
    double T, V_false;
    double dV(double phi) const { return V.dVTdphi(phi, T); }
    double U(double phi) const { return V.VT(phi, T) - V_false; }
    Y rhs(double r, const Y& y) const {
        return {y[1], dV(y[0]) - 2.0 / r * y[1], 0.5 * r * r * y[1] * y[1], r * r * U(y[0])};
    }
};

// One Dormand-Prince step of size h from (r, y), with k1 = rhs(r, y).
struct Dopri5Step {
    Y y, f;                  // y(r + h) at fifth order, and rhs there
    double err;              // error of phi and phi' in units of the tolerance: accepted if <= 1
    std::array<Y, 5> dense;  // Hairer's dense-output coefficients on [r, r + h]
};

Dopri5Step dopri5_step(const Equation& eq, double r, double h, const Y& y, const Y& k1, const double atol[2]) {
    Y yt;
    for (int n = 0; n < 4; ++n) yt[n] = y[n] + h * a21 * k1[n];
    const Y k2 = eq.rhs(r + c2 * h, yt);
    for (int n = 0; n < 4; ++n) yt[n] = y[n] + h * (a31 * k1[n] + a32 * k2[n]);
    const Y k3 = eq.rhs(r + c3 * h, yt);
    for (int n = 0; n < 4; ++n) yt[n] = y[n] + h * (a41 * k1[n] + a42 * k2[n] + a43 * k3[n]);
    const Y k4 = eq.rhs(r + c4 * h, yt);
    for (int n = 0; n < 4; ++n) yt[n] = y[n] + h * (a51 * k1[n] + a52 * k2[n] + a53 * k3[n] + a54 * k4[n]);
    const Y k5 = eq.rhs(r + c5 * h, yt);
    for (int n = 0; n < 4; ++n)
        yt[n] = y[n] + h * (a61 * k1[n] + a62 * k2[n] + a63 * k3[n] + a64 * k4[n] + a65 * k5[n]);
    const Y k6 = eq.rhs(r + h, yt);

    Dopri5Step s;
    for (int n = 0; n < 4; ++n) s.y[n] = y[n] + h * (b1 * k1[n] + b3 * k3[n] + b4 * k4[n] + b5 * k5[n] + b6 * k6[n]);
    s.f = eq.rhs(r + h, s.y);
    const Y& k7 = s.f;

    double err = 0;
    for (int n = 0; n < 2; ++n) {
        const double e = h * (e1 * k1[n] + e3 * k3[n] + e4 * k4[n] + e5 * k5[n] + e6 * k6[n] + e7 * k7[n]);
        const double scale = atol[n] + kRtol * std::max(std::fabs(y[n]), std::fabs(s.y[n]));
        err += (e / scale) * (e / scale);
    }
    err = std::sqrt(0.5 * err);
    s.err = std::isfinite(err) ? err : 1e10;

    for (int n = 0; n < 4; ++n) {
        const double ydiff = s.y[n] - y[n], bspl = h * k1[n] - ydiff;
        s.dense[0][n] = y[n];
        s.dense[1][n] = ydiff;
        s.dense[2][n] = bspl;
        s.dense[3][n] = ydiff - h * k7[n] - bspl;
        s.dense[4][n] = h * (d1 * k1[n] + d3 * k3[n] + d4 * k4[n] + d5 * k5[n] + d6 * k6[n] + d7 * k7[n]);
    }
    return s;
}

enum class Outcome { kUndershoot, kOvershoot, kConverged };

// One integration from the centre: phi' > 0 is an undershoot, phi < 0 an overshoot, reaching
// r = 10^4 rscale without either converged. With the dense output of every step.
struct Shot {
    Outcome outcome = Outcome::kConverged;
    double phi0 = 0, a2 = 0, a4 = 0;  // phi = phi0 + a2 r^2 + a4 r^4 near the centre
    double r_start = 0, r_end = 0;
    std::vector<double> r0, h;
    std::vector<std::array<Y, 5>> dense;

    Y at(double r) const {  // r_start <= r <= r_end
        const auto above = std::upper_bound(r0.begin(), r0.end(), r) - r0.begin();
        const std::size_t i = above == 0 ? 0 : static_cast<std::size_t>(above - 1);
        const double th = std::min(1.0, std::max(0.0, (r - r0[i]) / h[i])), th1 = 1.0 - th;
        const auto& c = dense[i];
        Y y;
        for (int n = 0; n < 4; ++n) y[n] = c[0][n] + th * (c[1][n] + th1 * (c[2][n] + th * (c[3][n] + th1 * c[4][n])));
        return y;
    }
};

Shot shoot(const Equation& eq, double phi0, double vt, double rscale) {
    Shot s;
    s.phi0 = phi0;
    const double dv0 = eq.dV(phi0), hd = 1e-5 * vt;
    s.a2 = dv0 / 6.0;
    s.a4 = dv0 * ((eq.dV(phi0 + hd) - eq.dV(phi0 - hd)) / (2 * hd)) / 120.0;
    const double r_limit = 1e4 * rscale;
    double r = s.r_start = 1e-3 * rscale;
    Y y{phi0 + s.a2 * r * r + s.a4 * r * r * r * r, 2 * s.a2 * r + 4 * s.a4 * r * r * r,
        0.4 * s.a2 * s.a2 * std::pow(r, 5), eq.U(phi0) * r * r * r / 3.0};
    const double atol[2] = {1e-3 * kRtol * vt, 1e-3 * kRtol * vt / rscale};  // phi, phi'

    Y f = eq.rhs(r, y);
    double h = r;
    for (long long steps = 1;; ++steps) {
        if (steps > 5000000) throw std::runtime_error("bounce: too many integration steps");
        if (r + h > r_limit) h = r_limit - r;
        const Dopri5Step step = dopri5_step(eq, r, h, y, f, atol);
        if (step.err > 1.0) {
            h *= std::max(0.2, 0.9 * std::pow(step.err, -0.2));
        } else {
            s.r0.push_back(r);
            s.h.push_back(h);
            s.dense.push_back(step.dense);
            r += h;
            y = step.y;
            f = step.f;
            if (y[0] < 0.) {
                s.outcome = Outcome::kOvershoot;
                break;
            }
            if (y[1] > 0.) {
                s.outcome = Outcome::kUndershoot;
                break;
            }
            if (r >= r_limit) break;  // converged
            h *= (step.err == 0.) ? 5.0 : std::min(5.0, std::max(0.2, 0.9 * std::pow(step.err, -0.2)));
        }
        if (h < 1e-14 * r) throw std::runtime_error("bounce: step size underflow");
    }
    s.r_end = r;
    return s;
}

// Root of f between a and b (f(a), f(b) of opposite sign), bisected to full precision.
template <class F>
double bisect_root(F f, double a, double b) {
    double fa = f(a);
    for (int i = 0; i < 200; ++i) {
        const double m = 0.5 * (a + b);
        if (m <= std::min(a, b) || m >= std::max(a, b)) break;
        const double fm = f(m);
        if (fm == 0.) return m;
        if ((fm < 0.) == (fa < 0.)) {
            a = m;
            fa = fm;
        } else {
            b = m;
        }
    }
    return 0.5 * (a + b);
}

// The broken minimum, and its value on the search grid (the same when V knows it in closed form).
std::pair<double, double> broken_minimum(const Equation& eq, double scan_max, long long scan_points) {
    if (const auto vt = eq.V.broken_minimum(eq.T)) return {*vt, *vt};
    if (scan_points < 3) throw std::runtime_error("vt_scan_points must be at least 3");
    const double step = scan_max / static_cast<double>(scan_points - 1);
    const auto grid = [&](long long i) { return i == scan_points - 1 ? scan_max : static_cast<double>(i) * step; };
    long long imin = 0;
    double umin = eq.U(0.0);
    for (long long i = 1; i < scan_points; ++i)
        if (const double u = eq.U(grid(i)); u < umin) {
            umin = u;
            imin = i;
        }
    if (imin == 0) throw std::runtime_error("bounce: no broken minimum below the false vacuum at T");
    if (imin == scan_points - 1) throw std::runtime_error("bounce: minimum at the end of the scan; raise vt_scan_max");
    const double lo = grid(imin - 1), hi = grid(imin + 1);
    const auto dV = [&](double phi) { return eq.dV(phi); };
    return {(dV(lo) < 0. && dV(hi) > 0.) ? bisect_root(dV, lo, hi) : grid(imin), grid(imin)};
}

// The top of the barrier between phi = 0 and vt, and the point beyond it where V = V(0).
std::pair<double, double> barrier(const Equation& eq, double vt) {
    const int n = 20000;
    int imax = 0;
    double umax = 0;
    for (int i = 1; i < n; ++i)
        if (const double u = eq.U(vt * i / n); u > umax) {
            umax = u;
            imax = i;
        }
    if (imax == 0) throw std::runtime_error("bounce: no barrier between phi = 0 and the broken minimum");
    const double lo = vt * (imax - 1) / n, hi = vt * (imax + 1) / n;
    const auto dV = [&](double phi) { return eq.dV(phi); };
    const double top = (dV(lo) > 0. && dV(hi) < 0.) ? bisect_root(dV, lo, hi) : vt * imax / n;
    return {top, bisect_root([&](double phi) { return eq.U(phi); }, top, vt)};
}

double phi0_of(double x, double vt) { return -vt * std::expm1(-x); }  // phi(0) = vt (1 - exp(-x))

// Bisection in x between an undershooting shot (the first from phi(0) = phi_bar) and an overshooting one.
struct Bracket {
    double x_under, x_over;
    int bisections;
};

Bracket bracket_phi0(const Equation& eq, double vt, double phi_bar, double rscale) {
    const auto outcome = [&](double x) { return shoot(eq, phi0_of(x, vt), vt, rscale).outcome; };
    Bracket b{-std::log1p(-phi_bar / vt), 0, 0};
    if (outcome(b.x_under) == Outcome::kOvershoot) throw std::runtime_error("bounce: shot from phi_bar overshoots");
    for (double dx = 1.0;; dx *= 2) {  // the first overshoot above x_under
        const double x = b.x_under + dx;
        if (x > 36.0) throw std::runtime_error("bounce: no overshooting solution found (thin-wall limit?)");
        const Outcome o = outcome(x);
        if (o == Outcome::kConverged) return {x, x, 0};
        if (o == Outcome::kOvershoot) {
            b.x_over = x;
            break;
        }
        b.x_under = x;
    }
    while (b.x_over - b.x_under > kXtol * b.x_over && b.bisections < 300) {
        const double xm = 0.5 * (b.x_under + b.x_over);
        if (xm <= b.x_under || xm >= b.x_over) break;
        ++b.bisections;
        const Outcome o = outcome(xm);
        if (o == Outcome::kConverged) return {xm, xm, b.bisections};
        (o == Outcome::kOvershoot ? b.x_over : b.x_under) = xm;
    }
    return b;
}

// The radius up to which the two bracketing shots agree: the start of a step of `under`, its second at least.
double matching_radius(const Shot& under, const Shot& over) {
    const double r_common = std::min(under.r_end, over.r_end);
    std::size_t imatch = under.r0.size() - 1;
    for (std::size_t i = 1; i < under.r0.size(); ++i) {
        const double r = under.r0[i];
        if (r > r_common || std::fabs(over.at(r)[0] - under.at(r)[0]) > kMatchTol * std::fabs(under.at(r)[0])) {
            imatch = i - 1;
            break;
        }
    }
    return under.r0[std::max<std::size_t>(imatch, 1)];
}

}  // namespace

Bounce critical_bubble(const potential::cpu::Potential& V, double T, const Vec& r_nodes, double scan_max, long long scan_points) {
    const Equation eq{V, T, V.VT(0.0, T)};
    Bounce b;
    std::tie(b.vt, b.vt_grid) = broken_minimum(eq, scan_max, scan_points);
    const double vt = b.vt;
    if (!(eq.U(vt) < 0.)) throw std::runtime_error("bounce: broken minimum not below the false vacuum at T");
    std::tie(b.phi_top, b.phi_bar) = barrier(eq, vt);
    b.rscale = std::fabs(b.phi_top) / std::sqrt(std::fabs(6.0 * eq.U(b.phi_top)));

    const Bracket bracket = bracket_phi0(eq, vt, b.phi_bar, b.rscale);
    b.bisections = bracket.bisections;
    const Shot under = shoot(eq, phi0_of(bracket.x_under, vt), vt, b.rscale);
    const Shot over = shoot(eq, phi0_of(bracket.x_over, vt), vt, b.rscale);
    b.phi0 = 0.5 * (under.phi0 + over.phi0);

    // the profile: the mean of the two shots up to where they separate, then the tail exp(-m r)/r
    const double r_c = b.r_match = matching_radius(under, over);
    const auto mean = [&](double r) {
        const Y p = under.at(r), q = over.at(r);
        return Y{0.5 * (p[0] + q[0]), 0.5 * (p[1] + q[1]), 0.5 * (p[2] + q[2]), 0.5 * (p[3] + q[3])};
    };
    const Y yc = mean(r_c);
    b.S3 = 4 * kPi * (yc[2] + yc[3]);
    b.virial = yc[3] / yc[2];
    const double m2 = eq.dV(1e-6 * vt) / (1e-6 * vt);  // V''(0)
    b.m = m2 > 0. ? std::sqrt(m2) : 0.;

    const double a2 = 0.5 * (under.a2 + over.a2), a4 = 0.5 * (under.a4 + over.a4);
    b.phi.resize(r_nodes.size());
    for (std::size_t j = 0; j < r_nodes.size(); ++j) {
        const double r = r_nodes[j];
        if (r < under.r_start) b.phi[j] = b.phi0 + a2 * r * r + a4 * r * r * r * r;
        else if (r <= r_c) b.phi[j] = mean(r)[0];
        else if (b.m > 0.) b.phi[j] = yc[0] * (r_c / r) * std::exp(-b.m * (r - r_c));
        else b.phi[j] = 0.0;
    }

    std::printf(
        "[bounce] T = %.10g: vt = %.10g (grid %.10g), barrier top %.10g, phi_bar %.10g, rscale %.6g\n"
        "[bounce] phi(0) = %.12g after %d bisections, S3 = %.10g, S3/T = %.8g, virial U/K = %.8f (-1/3)\n"
        "[bounce] shots agree up to r = %.6g (phi = %.4g); tail exp(-m r)/r, m = %.8g\n",
        T, vt, b.vt_grid, b.phi_top, b.phi_bar, b.rscale, b.phi0, b.bisections, b.S3, b.S3 / T, b.virial, r_c, yc[0], b.m);
    std::fflush(stdout);
    return b;
}
