#include "lattice.hpp"

#include <cmath>
#include <stdexcept>

namespace ff {

namespace {
inline double p2(double x) { return std::pow(x, 2); }
inline double p3(double x) { return std::pow(x, 3); }
inline double p4(double x) { return std::pow(x, 4); }
}  // namespace

Lattice::Lattice(double R_, double dr_, double dt_, long long N_override) : R(R_), dr(dr_), dt(dt_) {
    // lattice.py: N = int(np.floor((rmax - rmin) / dr)), r = np.array(range(0, N + 1)) * dr
    N = N_override > 0 ? static_cast<int>(N_override) : static_cast<int>(std::floor(R / dr + 1e-9));
    if (N < 4) throw std::runtime_error("lattice too small (N < 4)");
    r.resize(N + 1);
    for (int j = 0; j <= N; ++j) r[j] = static_cast<double>(j) * dr;

    const std::array<double, 3> zero{0.0, 0.0, 0.0};
    mass.assign(N + 1, 0.0);
    adv.assign(N + 1, zero);
    sources.assign(N + 1, 0.0);
    lap.assign(N + 1, zero);
    kinetic.assign(N + 1, 0.0);
    deriv_plus.assign(N + 1, 0.0);
    deriv_minus.assign(N + 1, 0.0);

    // ---- matrices_high_order.py (c_alpha = 0) ----
    for (int j = 1; j < N - 1; ++j) {
        mass[j] = (p3(r[j + 1]) - p3(r[j])) / 3;
        adv[j][kDown] = -0.5 * p2(r[j]) * (1 - 0.);
        adv[j][kDiag] = 0.5 * p2(r[j + 1]) * (1 - 0.) - 0.5 * p2(r[j]) * (1 + 0.);
        adv[j][kUp] = 0.5 * p2(r[j + 1]) * (1 + 0.);
        sources[j] = -(p3(r[j + 1]) - p3(r[j])) / 3;
    }
    mass[0] = (p3(r[1]) - p3(r[0])) / 3;
    adv[0][kDown] = 0.;
    adv[0][kDiag] = 0.5 * p2(r[1]) * (1 - 0.);
    adv[0][kUp] = 0.5 * p2(r[1]) * (1 - 0.);
    sources[0] = -(p3(r[1]) - p3(r[0])) / 3;
    mass[N - 1] = (p3(r[N]) - p3(r[N - 1])) / 3;
    adv[N - 1][kDown] = -0.5 * p2(r[N - 1]) * (1 - 0.);
    adv[N - 1][kDiag] = -0.5 * p2(r[N - 1]) * (1 + 0.) + p2(r[N]);
    adv[N - 1][kUp] = 0.;
    sources[N - 1] = -(p3(r[N]) - p3(r[N - 1])) / 3;
    mass[N] = 0.;

    // ---- matrices_field.py (c_alpha = c_beta = c_gamma = 0) ----
    for (int j = 1; j < N - 1; ++j) {
        lap[j][kDown] = -3 * 1. * 1. * p4(r[j]) / ((r[j + 1] - r[j]) * (3 * p2(r[j]) + 2 * r[j] * r[j + 1] + p2(r[j + 1]))) -
                        3 * 1. * 1. * p4(r[j]) / ((r[j] - r[j - 1]) * (p2(r[j - 1]) + 2 * r[j - 1] * r[j] + 3 * p2(r[j]))) +
                        0.5 * 0. * p2(r[j]);
        lap[j][kDiag] = 0.;
        lap[j][kUp] =
            3 * 1. * 1. * p4(r[j + 1]) / ((r[j + 2] - r[j + 1]) * (3 * p2(r[j + 1]) + 2 * r[j + 1] * r[j + 2] + p2(r[j + 2]))) +
            3 * 1. * 1. * p4(r[j + 1]) / ((r[j + 1] - r[j]) * (p2(r[j]) + 2 * r[j] * r[j + 1] + 3 * p2(r[j + 1]))) -
            0.5 * 0. * p2(r[j]);
        deriv_minus[j] = 6 * 1. * p2(r[j]) / (r[j] - r[j - 1]) / (p2(r[j - 1]) + 2 * r[j - 1] * r[j] + 3 * p2(r[j]));
        deriv_plus[j] = 6 * 1. * p2(r[j]) / (r[j + 1] - r[j]) / (3 * p2(r[j]) + 2 * r[j] * r[j + 1] + p2(r[j + 1]));
        kinetic[j] = (p3(r[j + 1]) - p3(r[j])) / 3;
    }
    lap[0][kDown] = 0.;
    lap[0][kDiag] = 0.;
    lap[0][kUp] = 3 * 1. * 1. * p4(r[1]) / ((r[2] - r[1]) * (3 * p2(r[1]) + 2 * r[1] * r[2] + p2(r[2]))) +
                  3 * 1. * 1. * p4(r[1]) / ((r[1] - r[0]) * (p2(r[0]) + 2 * r[0] * r[1] + 3 * p2(r[1]))) - 0.5 * 0. * p2(r[1]);
    deriv_plus[0] = 0.;
    deriv_minus[0] = 0.;
    kinetic[0] = (p3(r[1]) - p3(r[0])) / 3;
    lap[N - 1][kDown] =
        -3 * 1. * 1. * p4(r[N - 1]) / ((r[N] - r[N - 1]) * (3 * p2(r[N - 1]) + 2 * r[N - 1] * r[N] + p2(r[N]))) -
        3 * 1. * 1. * p4(r[N - 1]) / ((r[N - 1] - r[N - 2]) * (p2(r[N - 2]) + 2 * r[N - 2] * r[N - 1] + 3 * p2(r[N - 1]))) +
        0.5 * 0. * p2(r[N - 1]);
    lap[N - 1][kDiag] = 0.;
    lap[N - 1][kUp] = 0.;
    deriv_minus[N - 1] =
        6 * 1. * p2(r[N - 1]) / (r[N - 1] - r[N - 2]) / (p2(r[N - 2]) + 2 * r[N - 2] * r[N - 1] + 3 * p2(r[N - 1]));
    deriv_plus[N - 1] = 6 * 1. * p2(r[N - 1]) / (r[N] - r[N - 1]) / (3 * p2(r[N - 1]) + 2 * r[N - 1] * r[N] + p2(r[N]));
    kinetic[N - 1] = (p3(r[N]) - p3(r[N - 1])) / 3;
    deriv_minus[N] = 0.;
    deriv_plus[N] = 0.;
    kinetic[N] = 0.;

    // ---- evaluate_psi weights ----
    rp.assign(N + 1, 0.0);
    for (int j = 0; j < N; ++j) rp[j] = (0.75) * (p4(r[j + 1]) - p4(r[j])) / (p3(r[j + 1]) - p3(r[j]));
}

}  // namespace ff
