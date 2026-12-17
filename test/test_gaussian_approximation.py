"""
Unit tests for the Gaussian approximation of the Coulomb kernel `1/r`.

Run the tests via `pytest -s test_gaussian_approximation.py`.
"""

import numpy as np
import pytest
from gaussian_approximation import (
    coulomb_kernel_gaussian_coefficients,
    coulomb_kernel_relative_error as relative_error)


@pytest.mark.parametrize("num_terms, r_min, r_max, tol", [(135, 4.1e-7, 2.1e2, 1e-12), (45, 3.0e-4, 60, 1e-6)])
def test_gaussletbases_presets(num_terms, r_min, r_max, tol):
    """
    Test that the approximation requires about as many terms as the
    hand-tuned parameter presets of `coulomb_gaussian_expansion` in GaussletBases.jl
    (`doacc=true` and `doacc=false`, respectively) for their range of validity
    (134 and 46 terms, respectively; the extra term in the latter case is due to
    the safety margins in the parameter choice).
    """
    weights, kappa = coulomb_kernel_gaussian_coefficients(r_min, r_max, tol)
    assert len(weights) <= 1.05 * num_terms
    assert np.all(np.diff(kappa) > 0)
    r = np.geomspace(r_min, r_max, 100001)
    err = np.max(np.abs(relative_error(weights, kappa, r)))
    assert err <= tol


@pytest.mark.parametrize("r_min, r_max, tol", [(1e-2, 1e2, 1e-6), (1e-3, 1e3, 1e-10), (1e-4, 1e4, 1e-14),
                                               (0.1, 1e6, 1e-9), (1, 1, 1e-6)])
def test_quadrature(r_min, r_max, tol):
    """
    Test that the quadrature-based (sinh-mapped) approximation satisfies the tolerance.
    """
    weights, kappa = coulomb_kernel_gaussian_coefficients(r_min, r_max, tol)
    assert np.all(weights > 0)
    assert np.all(kappa > 0)
    r = np.geomspace(r_min, r_max, 100001)
    err = np.max(np.abs(relative_error(weights, kappa, r)))
    # allow for rounding errors at the limit of double precision
    assert err <= max(tol, 2e-14)
