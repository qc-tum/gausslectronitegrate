"""
Unit tests for the Gaussian approximation of the Coulomb kernel `1/r`.

Run the tests via `pytest -s test_gaussian_approximation.py`.
"""

import numpy as np
import pytest
from gaussian_approximation import (
    coulomb_kernel_gaussian_coefficients,
    coulomb_kernel_gaussian_coefficients_optimized,
    coulomb_kernel_gaussian_initial_guess,
    refine_coulomb_kernel_gaussian_coefficients,
    coulomb_kernel_relative_error as relative_error)


@pytest.mark.parametrize("r_min, r_max, tol", [(1e-2, 1e2, 1e-6), (1e-3, 1e3, 1e-10), (1e-4, 1e4, 1e-14)])
def test_quadrature(r_min, r_max, tol):
    """
    Test that the quadrature-based approximation satisfies the tolerance.
    """
    weights, alpha = coulomb_kernel_gaussian_coefficients(r_min, r_max, tol)
    assert np.all(weights > 0)
    assert np.all(alpha > 0)
    r = np.geomspace(r_min, r_max, 100001)
    err = np.max(np.abs(relative_error(weights, alpha, r)))
    # allow for rounding errors at the limit of double precision
    assert err <= max(tol, 2e-14)


def test_refinement():
    """
    Test that the refinement reduces the error of the initial guess,
    and that the returned maximum error is consistent.
    """
    r_min, r_max, n = 1e-2, 1e2, 16
    weights0, alpha0 = coulomb_kernel_gaussian_initial_guess(r_min, r_max, n)
    weights, alpha, err = refine_coulomb_kernel_gaussian_coefficients(
        weights0, alpha0, r_min, r_max)
    assert len(weights) == n
    assert len(alpha) == n
    assert np.all(weights > 0)
    assert np.all(alpha > 0)
    r = np.geomspace(r_min, r_max, 100001)
    err0 = np.max(np.abs(relative_error(weights0, alpha0, r)))
    err_fine = np.max(np.abs(relative_error(weights, alpha, r)))
    assert err < 0.1 * err0
    # error on fine grid close to error on the sampling grid of the refinement
    assert err <= err_fine < 1.1 * err


@pytest.mark.parametrize("r_min, r_max, tol", [(1e-2, 1e2, 1e-3), (0.5, 50, 1e-5)])
def test_optimized(r_min, r_max, tol):
    """
    Test that the optimized approximation satisfies the tolerance
    using significantly fewer terms than the quadrature.
    """
    weights, alpha = coulomb_kernel_gaussian_coefficients_optimized(r_min, r_max, tol)
    assert np.all(weights > 0)
    assert np.all(alpha > 0)
    r = np.geomspace(r_min, r_max, 100001)
    err = np.max(np.abs(relative_error(weights, alpha, r)))
    # small tolerance for points between the sampling grid points of the refinement
    assert err <= 1.05 * tol
    weights_quad, _ = coulomb_kernel_gaussian_coefficients(r_min, r_max, tol)
    assert len(weights) < 0.7 * len(weights_quad)


def test_scale_invariance():
    """
    Test that the optimized approximation transforms covariantly under
    a rescaling `r -> c r`, since `1/r` is homogeneous.
    """
    tol, c = 1e-3, 7.
    weights1, alpha1 = coulomb_kernel_gaussian_coefficients_optimized(1e-2, 1e2, tol)
    weights2, alpha2 = coulomb_kernel_gaussian_coefficients_optimized(c * 1e-2, c * 1e2, tol)
    assert len(weights1) == len(weights2)
    # the refinement works in units of `r_min`, but rounding differences
    # (e.g. in `r_max / r_min`) are amplified by the flat optimization landscape
    np.testing.assert_allclose(weights2, weights1 / c, rtol=1e-2)
    np.testing.assert_allclose(alpha2, alpha1 / c**2, rtol=1e-2)

