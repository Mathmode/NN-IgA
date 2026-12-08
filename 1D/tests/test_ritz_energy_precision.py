"""The Ritz energy must resolve J(u_h) - J(u) = 1/2 |u - u_h|^2 on strongly graded meshes."""
import jax.numpy as jnp
import numpy as np
import pytest

from src.nonparametric.alg1_ladder import bound_for, h_min_for
from src.nonparametric.discretization import stiffness_quadrature_order
from src.nonparametric.r_adapt import evaluate_case_detailed
from src.parametric.ritz_loss import ritz_energy


@pytest.mark.parametrize("beta", [1.6981387835801958, 1.9])
def test_ritz_energy_matches_half_squared_error(beta):
    p, N = 3, 64
    q, h = stiffness_quadrature_order(p), h_min_for(p, N)
    theta = 2.5 * np.log((np.arange(1, N + 1) - 0.5) / N)  # graded towards x = 0
    theta = jnp.asarray(np.clip(theta - theta.mean(), -bound_for(p, N), bound_for(p, N)))
    J_exact = -0.5 * beta * beta / (2.0 * beta - 1.0)
    err_rel = float(evaluate_case_detailed(theta, p, q, h, beta)["err_energy_rel"])
    half_err_sq = 0.5 * err_rel ** 2 * beta * beta / (2.0 * beta - 1.0)
    gap = float(ritz_energy(theta, p, q, h, beta)) - J_exact
    assert gap > 0.0
    assert abs(gap - half_err_sq) <= 0.1 * half_err_sq
