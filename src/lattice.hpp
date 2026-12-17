// Radial lattice r_j = j dr (j = 0..N) and its finite-element operators: matrices_high_order.py,
// matrices_field.py and Cevolution_functions.evaluate_psi with c_alpha = c_beta = c_gamma = 0, as in
// lattice.py. Nodes 0..N-1 are evolved; node N only closes the last cell.
#pragma once

#include <vector>

using Vec = std::vector<double>;

// Row j of a tridiagonal matrix: the entries for nodes j - 1, j, j + 1.
struct Row {
    double down = 0, diag = 0, up = 0;
};
using Tridiag = std::vector<Row>;

class Lattice {
public:
    Lattice(double R, double dr, double dt);

    int N;      // last node; arrays have N + 1 entries
    double dr, dt;
    Vec r;      // r_j = j dr
    Vec vol;    // (r_{j+1}^3 - r_j^3) / 3: volume / 4 pi of cell j, the (lumped) mass matrix
    Tridiag H;  // advection matrix: (H F)_j = r^2 F through the outer minus the inner face of cell j,
                // F at a face the mean of its two nodes (the outer face of the last cell takes F_{N-1})

    // f' at nodes 0..N-1 (evaluate_psi)
    void gradient(const Vec& f, Vec& df) const;
    // The Laplacian of f at node j times vol_j: r^2 f' at the outer minus the inner face of cell j
    double laplacian(const Vec& f, int j) const;
    // Low-order advection matrix for node velocities v (matrices_low_order_dynamically.py): H times the
    // velocity of the node each entry couples to, plus the smallest diffusion that makes the
    // off-diagonal entries non-positive (upwinding).
    void upwind_matrix(const Vec& v, Tridiag& K) const;
    // (K F)_j over the nodes that row j couples (no j - 1 at the centre, no j + 1 at node N - 1)
    double apply(const Tridiag& K, const Vec& F, int j) const;
    // Rate of change of a cell density in the code's convention: u(t + dt) = u(t) - dt * rate
    double rate(const Tridiag& K, const Vec& F, const Vec& G, int j) const { return (apply(K, F, j) + G[j]) / vol[j]; }

    // The weights of gradient() and laplacian() (the GPU code applies them node by node)
    Vec deriv_plus, deriv_minus, rp;  // gradient (matrices_field.py names)
    Vec stiff;                        // Laplacian coefficient of the edge between nodes j and j + 1
};
