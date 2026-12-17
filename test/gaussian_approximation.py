"""
Approximate the Coulomb kernel `1/r` by a sum of Gaussians.
"""

import numpy as np
from scipy.special import erfcinv


def coulomb_kernel_gaussian_coefficients(r_min: float, r_max: float, tol: float = 1e-10):
    """
    Compute coefficients `weights` and exponents `kappa` of a Gaussian
    approximation of the Coulomb kernel,

        1/r ≈ sum_i weights[i] * exp(-kappa[i] * r^2),

    with relative error bounded by `tol` for `r_min <= r <= r_max`.

    Uses the sinh-mapping construction of Appendix B in

        S. R. White and M. J. Lindsey
        Nested gausslet basis sets
        J. Chem. Phys. 159, 234112 (2023)
        doi:10.1063/5.0180092, arXiv:2309.10704

    but with parameters derived from `r_min`, `r_max` and `tol` instead of fixed
    values (the paper uses step size 0.3, `c = 0.03` and 45 terms, for an accuracy
    of 7-8 digits for `1e-3 <= r <= 10`).

    Starting from `1/r = 2/sqrt(pi) * int_0^inf exp(-r^2 t^2) dt`, the substitution
    `t = c * sinh(u)` is applied, followed by the midpoint rule on the grid
    `u = delta/2, 3 delta/2, ...` up to `max_u`, resulting in

        kappa[i]   = (c * sinh(u[i]))^2,
        weights[i] = 2 * delta / sqrt(pi) * sqrt(kappa[i] + c^2).

    The mapping is linear for small `u` (uniform grid in `t`, resolving
    the large-`r` behavior) and exponential for large `u` (geometric grid
    in `t`, as for a logarithmic substitution). The parameters are chosen as:

      - Step size `delta`: the integrand is analytic in a strip around the real
        `u`-axis, and the discretization error behaves as ~ exp(-pi^2 / (2 delta)).
      - Scale `c`: for small `u`, the grid in `t` is approximately uniform with
        spacing `c * delta`, which must resolve `exp(-r^2 t^2)` up to `r = r_max`.
      - Cut-off `max_u`: the neglected tail relative to `1/r` is
        `erfc(r * c * sinh(max_u))`, largest for `r = r_min`.

    The safety factors were calibrated numerically (maximum error at most
    about 0.8 * tol for a wide range of parameters). Compared to a trapezoidal
    rule after the substitution `t = exp(s)`, which needs a long tail of
    Gaussians with `kappa * r_max^2 << 1`, this requires 2-5x fewer terms,
    e.g. 37 terms for `r` in `[1e-2, 1e2]` and `tol = 1e-6`.
    """
    assert 0 < r_min <= r_max
    assert 0 < tol < 1
    # error budget `tol / 8` for discretization and for truncation each
    delta = np.pi**2 / (2 * np.log(8 / tol))
    c = 0.35 * np.pi / (r_max * delta * np.sqrt(np.log(8 / tol)))
    max_u = np.arcsinh(erfcinv(tol / 8) / (r_min * c))
    # midpoint grid `delta/2, 3 delta/2, ...` up to `max_u` (at least one point)
    n = max(int(np.floor((max_u - 0.5 * delta) / delta)) + 1, 1)
    u = (np.arange(n) + 0.5) * delta
    t = c * np.sinh(u)
    kappa   = t**2
    weights = 2 * delta / np.sqrt(np.pi) * np.sqrt(t**2 + c**2)
    return weights, kappa


def evaluate_gaussian_approximation(weights, kappa, r):
    """
    Evaluate the Gaussian sum `sum_i weights[i] * exp(-kappa[i] * r^2)`.
    """
    r = np.asarray(r, dtype=float)
    return np.exp(-np.multiply.outer(r**2, kappa)) @ weights


def coulomb_kernel_relative_error(weights, kappa, r):
    """
    Relative error `r * sum_i weights[i] * exp(-kappa[i] * r^2) - 1`
    of the Gaussian approximation of `1/r` at the points `r`.
    """
    return evaluate_gaussian_approximation(weights, kappa, r) * np.asarray(r) - 1
