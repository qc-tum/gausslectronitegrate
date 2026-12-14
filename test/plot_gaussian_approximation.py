"""
Visualize the Gaussian approximation of the Coulomb kernel `1/r`.

Run via `python3 plot_gaussian_approximation.py`.
"""

import numpy as np
import matplotlib.pyplot as plt
from gaussian_approximation import (
    coulomb_kernel_gaussian_coefficients,
    coulomb_kernel_gaussian_coefficients_optimized,
    coulomb_kernel_relative_error)


def plot_approximation_error(r_min: float = 1e-2, r_max: float = 1e2, tol: float = 1e-6,
                             filename: str = "gaussian_approximation_error.pdf"):
    """
    Visualize the relative approximation error of the quadrature-based and the
    optimized Gaussian approximation of `1/r`, together with the exponents.
    """
    approximations = {
        "quadrature": coulomb_kernel_gaussian_coefficients(r_min, r_max, tol),
        "optimized":  coulomb_kernel_gaussian_coefficients_optimized(r_min, r_max, tol)}
    r = np.geomspace(r_min / 10, r_max * 10, 20001)
    fig, axs = plt.subplots(1, 2, figsize=(11, 4))
    for label, (weights, alpha) in approximations.items():
        err = np.abs(coulomb_kernel_relative_error(weights, alpha, r))
        axs[0].loglog(r, err, label=f"{label} ({len(alpha)} Gaussians)")
        # effective quadrature step size `w_k sqrt(pi) / (2 sqrt(alpha_k))`
        # (constant for the trapezoidal rule) versus length scale of each Gaussian
        axs[1].semilogx(1 / np.sqrt(alpha), weights * np.sqrt(np.pi / alpha) / 2, ".-", label=label)
    axs[0].axhline(tol, color="k", linestyle=":", label="tolerance")
    for ax in axs:
        ax.axvspan(r_min, r_max, color="gray", alpha=0.15)
        ax.legend()
    axs[0].set_xlabel(r"$r$")
    axs[0].set_ylabel(r"$|r \sum_k w_k e^{-\alpha_k r^2} - 1|$")
    axs[0].set_ylim(tol * 1e-4, 1)
    axs[0].set_title(f"relative error of $1/r$ approximation, tol = {tol:g}")
    axs[1].set_xlabel(r"$1/\sqrt{\alpha_k}$")
    axs[1].set_ylabel(r"$w_k \sqrt{\pi} / (2 \sqrt{\alpha_k})$")
    axs[1].set_title("Gaussian terms")
    fig.tight_layout()
    fig.savefig(filename)
    print(f"saved plot to '{filename}'")
    for label, (weights, alpha) in approximations.items():
        err = np.max(np.abs(coulomb_kernel_relative_error(
            weights, alpha, np.geomspace(r_min, r_max, 100001))))
        print(f"{label}: r in [{r_min:g}, {r_max:g}], tol = {tol:g}: "
              f"{len(alpha)} Gaussians, max. relative error {err:.3e}")
    plt.show()


if __name__ == "__main__":
    plot_approximation_error()
