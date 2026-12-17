#include "bounce.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace ff {

namespace {

constexpr double kPi = 3.14159265358979323846;

// Dormand-Prince 5(4) tableau and Hairer's dense output (dopri5).
constexpr double c2 = 1. / 5, c3 = 3. / 10, c4 = 4. / 5, c5 = 8. / 9;
constexpr double a21 = 1. / 5;
constexpr double a31 = 3. / 40, a32 = 9. / 40;
constexpr double a41 = 44. / 45, a42 = -56. / 15, a43 = 32. / 9;
constexpr double a51 = 19372. / 6561, a52 = -25360. / 2187, a53 = 64448. / 6561, a54 = -212. / 729;
constexpr double a61 = 9017. / 3168, a62 = -355. / 33, a63 = 46732. / 5247, a64 = 49. / 176,
                 a65 = -5103. / 18656;
constexpr double b1 = 35. / 384, b3 = 500. / 1113, b4 = 125. / 192, b5 = -2187. / 6784, b6 = 11. / 84;
constexpr double e1 = 71. / 57600, e3 = -71. / 16695, e4 = 71. / 1920, e5 = -17253. / 339200, e6 = 22. / 525,
                 e7 = -1. / 40;
constexpr double d1 = -12715105075. / 11282082432., d3 = 87487479700. / 32700410799.,
                 d4 = -10690763975. / 1880347072., d5 = 701980252875. / 199316789632.,
                 d6 = -1453857185. / 822651844., d7 = 69997945. / 29380423.;

constexpr int kDim = 4;  // phi, phi', K = int r^2 phi'^2/2, U = int r^2 (V - V(0))
using State = std::array<double, kDim>;

class BounceODE {
public:
    BounceODE(const Potential& V, double T) : V_(V), T_(T), V0_(V.VT(0.0, T)) {}
    double dV(double phi) const { return V_.dVTdphi(phi, T_); }
    double Vf(double phi) const { return V_.VT(phi, T_) - V0_; }
    void rhs(double r, const State& y, State& f) const {
        f[0] = y[1];
        f[1] = dV(y[0]) - 2.0 / r * y[1];
        f[2] = 0.5 * r * r * y[1] * y[1];
        f[3] = r * r * Vf(y[0]);
    }

private:
    const Potential& V_;
    double T_, V0_;
};

enum class Outcome { kUndershoot, kOvershoot, kConverged };

// One integration from the centre; optionally keeps the dense output of every step.
struct Shot {
    Outcome outcome = Outcome::kConverged;
    double phi0 = 0, a2 = 0, a4 = 0;  // phi = phi0 + a2 r^2 + a4 r^4 near the centre
    double r_start = 0, r_end = 0;
    State y_start{};
    std::vector<double> r0, h;
    std::vector<std::array<State, 5>> coef;

    // Dense output at r_start <= r <= r_end.
    State eval(double r) const {
        std::size_t i = static_cast<std::size_t>(std::upper_bound(r0.begin(), r0.end(), r) - r0.begin());
        i = (i == 0) ? 0 : i - 1;
        const double th = std::min(1.0, std::max(0.0, (r - r0[i]) / h[i]));
        const double th1 = 1.0 - th;
        const auto& c = coef[i];
        State y;
        for (int n = 0; n < kDim; ++n)
            y[n] = c[0][n] + th * (c[1][n] + th1 * (c[2][n] + th * (c[3][n] + th1 * c[4][n])));
        return y;
    }
};

struct ShotSettings {
    double rscale, vt, rtol, r_limit;
};

Shot shoot(const BounceODE& ode, double phi0, const ShotSettings& s, bool record) {
    Shot shot;
    shot.phi0 = phi0;
    const double dv0 = ode.dV(phi0);
    const double hd = 1e-5 * s.vt;
    const double d2v0 = (ode.dV(phi0 + hd) - ode.dV(phi0 - hd)) / (2 * hd);
    shot.a2 = dv0 / 6.0;
    shot.a4 = dv0 * d2v0 / 120.0;
    double r = 1e-3 * s.rscale;
    shot.r_start = r;
    State y{phi0 + shot.a2 * r * r + shot.a4 * r * r * r * r, 2 * shot.a2 * r + 4 * shot.a4 * r * r * r,
            0.4 * shot.a2 * shot.a2 * std::pow(r, 5), ode.Vf(phi0) * r * r * r / 3.0};
    shot.y_start = y;

    const double atol_phi = 1e-3 * s.rtol * s.vt;
    const double atol[2] = {atol_phi, atol_phi / s.rscale};
    State k1, k2, k3, k4, k5, k6, k7, yt, yn;
    ode.rhs(r, y, k1);
    double h = r;
    long long steps = 0;
    while (true) {
        if (++steps > 5000000) throw std::runtime_error("bounce: too many integration steps");
        if (r + h > s.r_limit) h = s.r_limit - r;
        for (int n = 0; n < kDim; ++n) yt[n] = y[n] + h * a21 * k1[n];
        ode.rhs(r + c2 * h, yt, k2);
        for (int n = 0; n < kDim; ++n) yt[n] = y[n] + h * (a31 * k1[n] + a32 * k2[n]);
        ode.rhs(r + c3 * h, yt, k3);
        for (int n = 0; n < kDim; ++n) yt[n] = y[n] + h * (a41 * k1[n] + a42 * k2[n] + a43 * k3[n]);
        ode.rhs(r + c4 * h, yt, k4);
        for (int n = 0; n < kDim; ++n) yt[n] = y[n] + h * (a51 * k1[n] + a52 * k2[n] + a53 * k3[n] + a54 * k4[n]);
        ode.rhs(r + c5 * h, yt, k5);
        for (int n = 0; n < kDim; ++n)
            yt[n] = y[n] + h * (a61 * k1[n] + a62 * k2[n] + a63 * k3[n] + a64 * k4[n] + a65 * k5[n]);
        ode.rhs(r + h, yt, k6);
        for (int n = 0; n < kDim; ++n)
            yn[n] = y[n] + h * (b1 * k1[n] + b3 * k3[n] + b4 * k4[n] + b5 * k5[n] + b6 * k6[n]);
        ode.rhs(r + h, yn, k7);
        double err = 0;
        for (int n = 0; n < 2; ++n) {  // error control on phi and phi' only
            const double e = h * (e1 * k1[n] + e3 * k3[n] + e4 * k4[n] + e5 * k5[n] + e6 * k6[n] + e7 * k7[n]);
            const double sc = atol[n] + s.rtol * std::max(std::fabs(y[n]), std::fabs(yn[n]));
            err += (e / sc) * (e / sc);
        }
        err = std::sqrt(0.5 * err);
        if (!std::isfinite(err)) err = 1e10;
        if (err <= 1.0) {
            if (record) {
                std::array<State, 5> c;
                for (int n = 0; n < kDim; ++n) {
                    const double ydiff = yn[n] - y[n];
                    const double bspl = h * k1[n] - ydiff;
                    c[0][n] = y[n];
                    c[1][n] = ydiff;
                    c[2][n] = bspl;
                    c[3][n] = ydiff - h * k7[n] - bspl;
                    c[4][n] = h * (d1 * k1[n] + d3 * k3[n] + d4 * k4[n] + d5 * k5[n] + d6 * k6[n] + d7 * k7[n]);
                }
                shot.r0.push_back(r);
                shot.h.push_back(h);
                shot.coef.push_back(c);
            }
            r += h;
            y = yn;
            k1 = k7;
            if (y[0] < 0.) {
                shot.outcome = Outcome::kOvershoot;
                break;
            }
            if (y[1] > 0.) {
                shot.outcome = Outcome::kUndershoot;
                break;
            }
            if (r >= s.r_limit) {
                shot.outcome = Outcome::kConverged;
                break;
            }
            h *= (err == 0.) ? 5.0 : std::min(5.0, std::max(0.2, 0.9 * std::pow(err, -0.2)));
        } else {
            h *= std::max(0.2, 0.9 * std::pow(err, -0.2));
        }
        if (h < 1e-14 * r) throw std::runtime_error("bounce: step size underflow");
    }
    shot.r_end = r;
    return shot;
}

// Root of f between a and b (f(a), f(b) of opposite sign) by bisection to full precision.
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

}  // namespace

BounceOptions bounce_options(const Config& cfg) {
    BounceOptions o;
    o.vt_scan_max = cfg.get_double("vt_scan_max", o.vt_scan_max);
    o.vt_scan_points = cfg.get_int("vt_scan_points", o.vt_scan_points);
    o.rtol = cfg.get_double("bounce_rtol", o.rtol);
    o.xtol = cfg.get_double("bounce_xtol", o.xtol);
    o.match_tol = cfg.get_double("bounce_match_tol", o.match_tol);
    const std::string tail = cfg.get_string("bounce_tail", "exponential");
    if (tail != "exponential" && tail != "zero")
        throw std::runtime_error("bounce_tail must be 'exponential' or 'zero'");
    o.exponential_tail = (tail == "exponential");
    return o;
}

BounceResult solve_bounce(const Potential& V, double T, const Vec& r_lattice, const BounceOptions& opt) {
    BounceODE ode(V, T);
    BounceResult res;
    res.T = T;

    // ---- broken-phase minimum v_t ----
    double vt = 0;
    if (V.true_vacuum(T, vt)) {
        res.vt_grid = vt;
    } else {
        // bubble.py: xi = np.linspace(0, 20000, 1000000); vt = xi[argmin V(xi)]
        const long long n = opt.vt_scan_points;
        if (n < 3) throw std::runtime_error("vt_scan_points must be at least 3");
        const double step = opt.vt_scan_max / static_cast<double>(n - 1);
        auto grid = [&](long long i) { return (i == n - 1) ? opt.vt_scan_max : static_cast<double>(i) * step; };
        long long imin = 0;
        double vmin = ode.Vf(0.0);
        for (long long i = 1; i < n; ++i) {
            const double v = ode.Vf(grid(i));
            if (v < vmin) {
                vmin = v;
                imin = i;
            }
        }
        if (imin == 0) throw std::runtime_error("bounce: no broken minimum below the false vacuum at T");
        if (imin == n - 1) throw std::runtime_error("bounce: minimum at the end of the scan; raise vt_scan_max");
        res.vt_grid = grid(imin);
        const double lo = grid(imin - 1), hi = grid(imin + 1);
        vt = (ode.dV(lo) < 0. && ode.dV(hi) > 0.) ? bisect_root([&](double x) { return ode.dV(x); }, lo, hi)
                                                   : res.vt_grid;
    }
    res.vt = vt;
    if (!(ode.Vf(vt) < 0.)) throw std::runtime_error("bounce: broken minimum not below the false vacuum at T");

    // ---- barrier: top and the point beyond it with V = V(0) ----
    {
        const int n = 20000;
        int imax = 0;
        double vmax = 0;
        for (int i = 1; i < n; ++i) {
            const double v = ode.Vf(vt * i / n);
            if (v > vmax) {
                vmax = v;
                imax = i;
            }
        }
        if (imax == 0) throw std::runtime_error("bounce: no barrier between phi = 0 and the broken minimum");
        const double lo = vt * (imax - 1) / n, hi = vt * (imax + 1) / n;
        res.phi_top = (ode.dV(lo) > 0. && ode.dV(hi) < 0.) ? bisect_root([&](double x) { return ode.dV(x); }, lo, hi)
                                                             : vt * imax / n;
        res.phi_bar = bisect_root([&](double x) { return ode.Vf(x); }, res.phi_top, vt);
    }
    const double Vtop = ode.Vf(res.phi_top);
    res.rscale = std::fabs(res.phi_top) / std::sqrt(std::fabs(6.0 * Vtop));  // CosmoTransitions' rscale

    // ---- shooting: phi(0) = vt (1 - exp(-x)) ----
    ShotSettings s{res.rscale, vt, opt.rtol, 1e4 * res.rscale};
    auto phi0_of = [&](double x) { return -vt * std::expm1(-x); };
    double x_lo = -std::log1p(-res.phi_bar / vt);
    if (shoot(ode, phi0_of(x_lo), s, false).outcome == Outcome::kOvershoot)
        throw std::runtime_error("bounce: shot from phi_bar overshoots");
    double x_hi = 0, dx = 1.0;
    while (true) {
        const double x = x_lo + dx;
        if (x > 36.0) throw std::runtime_error("bounce: no overshooting solution found (thin-wall limit?)");
        const Outcome o = shoot(ode, phi0_of(x), s, false).outcome;
        if (o == Outcome::kOvershoot) {
            x_hi = x;
            break;
        }
        if (o == Outcome::kConverged) {
            x_lo = x_hi = x;
            break;
        }
        x_lo = x;
        dx *= 2;
    }
    while (x_hi - x_lo > opt.xtol * x_hi && res.bisections < 300) {
        const double xm = 0.5 * (x_lo + x_hi);
        if (xm <= x_lo || xm >= x_hi) break;
        ++res.bisections;
        const Outcome o = shoot(ode, phi0_of(xm), s, false).outcome;
        if (o == Outcome::kConverged) {
            x_lo = x_hi = xm;
            break;
        }
        (o == Outcome::kOvershoot ? x_hi : x_lo) = xm;
    }
    const Shot lo = shoot(ode, phi0_of(x_lo), s, true);
    const Shot hi = shoot(ode, phi0_of(x_hi), s, true);
    res.phi0 = 0.5 * (lo.phi0 + hi.phi0);

    // ---- radius up to which the bracketing shots agree ----
    const double r_common = std::min(lo.r_end, hi.r_end);
    std::size_t imatch = lo.r0.size() - 1;
    for (std::size_t i = 1; i < lo.r0.size(); ++i) {
        const double r = lo.r0[i];
        if (r > r_common) {
            imatch = i - 1;
            break;
        }
        const double pl = lo.eval(r)[0], ph = hi.eval(r)[0];
        if (std::fabs(ph - pl) > opt.match_tol * std::fabs(pl)) {
            imatch = i - 1;
            break;
        }
    }
    imatch = std::max<std::size_t>(imatch, 1);
    const double r_c = lo.r0[imatch];
    res.r_match = r_c;
    auto profile = [&](double r) {
        const State a = lo.eval(r), b = hi.eval(r);
        State m;
        for (int n = 0; n < kDim; ++n) m[n] = 0.5 * (a[n] + b[n]);
        return m;
    };
    const State yc = profile(r_c);
    res.S3 = 4 * kPi * (yc[2] + yc[3]);
    res.virial = yc[3] / yc[2];
    const double eps = 1e-6 * vt;
    const double m2 = ode.dV(eps) / eps;  // V''(0)
    res.m_false = (m2 > 0.) ? std::sqrt(m2) : 0.;

    res.R.push_back(0.0);
    res.Phi.push_back(res.phi0);
    res.dPhi.push_back(0.0);
    for (std::size_t i = 0; i <= imatch; ++i) {
        const State y = profile(lo.r0[i]);
        res.R.push_back(lo.r0[i]);
        res.Phi.push_back(y[0]);
        res.dPhi.push_back(y[1]);
    }

    // ---- on the lattice ----
    const double a2 = 0.5 * (lo.a2 + hi.a2), a4 = 0.5 * (lo.a4 + hi.a4);
    res.phi.resize(r_lattice.size());
    for (std::size_t j = 0; j < r_lattice.size(); ++j) {
        const double r = r_lattice[j];
        if (r < lo.r_start) {
            res.phi[j] = res.phi0 + a2 * r * r + a4 * r * r * r * r;
        } else if (r <= r_c) {
            res.phi[j] = profile(r)[0];
        } else if (opt.exponential_tail && res.m_false > 0.) {
            res.phi[j] = yc[0] * (r_c / r) * std::exp(-res.m_false * (r - r_c));
        } else {
            res.phi[j] = 0.0;
        }
    }

    if (opt.verbose) {
        std::printf(
            "[bounce] T = %.10g: vt = %.10g (scan %.10g), barrier top %.10g, phi_bar %.10g, rscale %.6g\n"
            "[bounce] phi(0) = %.12g after %d bisections, S3 = %.10g, S3/T = %.8g, virial U/K = %.8f (-1/3)\n"
            "[bounce] shots agree up to r = %.6g (phi = %.4g); tail: %s, m = %.8g\n",
            T, vt, res.vt_grid, res.phi_top, res.phi_bar, res.rscale, res.phi0, res.bisections, res.S3, res.S3 / T,
            res.virial, r_c, yc[0], (opt.exponential_tail && res.m_false > 0.) ? "exp(-m r)/r" : "zero",
            res.m_false);
        std::fflush(stdout);
    }
    return res;
}

}  // namespace ff
