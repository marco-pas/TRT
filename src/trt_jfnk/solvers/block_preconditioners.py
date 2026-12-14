"""Physics-based block preconditioners."""

from __future__ import annotations

from functools import partial
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np

from trt_jfnk.discretization.boundary import BoundaryCondition2D
from trt_jfnk.discretization.grid import Grid2D
from trt_jfnk.models.gray_trt import GrayTRTModel
from trt_jfnk.models.su_olson_linear import SuOlsonLinearModel

from .scaling import ScaleContext


PreconditionerFactory = Callable[[jax.Array, ScaleContext], Callable[[jax.Array], jax.Array]]


def chebyshev_interval_coeffs(
    K: int,
    lambda_lo: float,
    lambda_hi: float = 2.0,
) -> np.ndarray:
    """Analytical Chebyshev polynomial preconditioning S^{-1} on [lambda_lo, lambda_hi],
    expressed directly in the shifted Chebyshev basis on [0, 2].

    Since the residual polynomial R_K(lam) = T_K((c - lam)/h) / T_K(c/h) has R_K(0)=1,
    the corresponding approximate inverse is Q_{K-1}(lam) = (1 - R_K(lam)) / lam.
    """
    theta_nodes = (np.arange(K, dtype=np.float64) + 0.5) * np.pi / K
    z_nodes = np.cos(theta_nodes)
    lam_nodes = 1.0 - z_nodes

    center = 0.5 * (lambda_hi + lambda_lo)
    half_width = 0.5 * (lambda_hi - lambda_lo)

    def eval_T(n: int, x: np.ndarray) -> np.ndarray:
        t0 = np.ones_like(x)
        if n == 0:
            return t0
        t1 = x.copy()
        for _ in range(2, n + 1):
            t0, t1 = t1, 2.0 * x * t1 - t0
        return t1

    arg = (center - lam_nodes) / half_width
    arg0 = center / half_width
    Rk = eval_T(K, arg) / eval_T(K, np.array([arg0]))[0]
    lam_safe = np.where(np.abs(lam_nodes) < 1e-12, 1e-12, lam_nodes)
    q_vals = (1.0 - Rk) / lam_safe

    coeffs = []
    for k in range(K):
        Tk = np.cos(k * theta_nodes)
        weight = (1.0 / K) if k == 0 else (2.0 / K)
        coeffs.append(weight * np.sum(q_vals * Tk))
    return np.array(coeffs, dtype=np.float64)


def apply_chebyshev_schur(
    rhs_e: np.ndarray,
    S_csr,
    S_diag: np.ndarray,
    poly_coeffs: np.ndarray,
) -> np.ndarray:
    """Apply K-term shifted Chebyshev polynomial inverse M_S^{-1} rhs_e."""
    t_prev = rhs_e / S_diag
    acc = poly_coeffs[0] * t_prev
    if len(poly_coeffs) > 1:
        t_cur = t_prev - S_csr.dot(t_prev) / S_diag
        acc = acc + poly_coeffs[1] * t_cur
        for k in range(2, len(poly_coeffs)):
            t_next = 2.0 * (t_cur - S_csr.dot(t_cur) / S_diag) - t_prev
            acc = acc + poly_coeffs[k] * t_next
            t_prev, t_cur = t_cur, t_next
    return acc


@jax.jit
def _apply_local_inverse(vector, a_hat, b_hat, c_hat, d_hat, determinant):
    block_size = a_hat.size
    first = vector[:block_size]
    second = vector[block_size:]
    answer_first = (d_hat * first - b_hat * second) / determinant
    answer_second = (-c_hat * first + a_hat * second) / determinant
    return jnp.concatenate((answer_first, answer_second))


def identity_preconditioner(_state, _context):
    return lambda vector: vector


def gray_local_block_factory(
    model: GrayTRTModel,
    dt: float,
    grid: Grid2D,
    bc: BoundaryCondition2D,
    determinant_floor: float = 1.0e-14,
) -> PreconditionerFactory:
    r"""Build an inverse for the scaled local exchange/material block.

    If the physical approximation is ``M=[[a,b],[c,d]]``, then the solver
    sees ``R^{-1} M S``.  This routine inverts that transformed 2-by-2 block,
    so it is correct for arbitrary state and residual scales.
    """

    def factory(state, context: ScaleContext):
        a, b, c, d = model.local_jacobian_blocks(state, dt, grid, bc)
        state_e, state_t = context.state_block_scales
        residual_e, residual_t = context.residual_block_scales
        a_hat = a.reshape(-1) * state_e / residual_e
        b_hat = b.reshape(-1) * state_t / residual_e
        c_hat = c.reshape(-1) * state_e / residual_t
        d_hat = d.reshape(-1) * state_t / residual_t
        determinant = a_hat * d_hat - b_hat * c_hat
        signed_floor = jnp.where(determinant >= 0.0, determinant_floor, -determinant_floor)
        determinant = jnp.where(jnp.abs(determinant) < determinant_floor, signed_floor, determinant)

        return partial(
            _apply_local_inverse,
            a_hat=a_hat,
            b_hat=b_hat,
            c_hat=c_hat,
            d_hat=d_hat,
            determinant=determinant,
        )

    return factory


def su_olson_local_block_factory(
    model: SuOlsonLinearModel,
    dt: float,
    grid: Grid2D,
    bc: BoundaryCondition2D,
    determinant_floor: float = 1.0e-14,
) -> PreconditionerFactory:
    r"""Build an inverse for the scaled local Su--Olson exchange block."""

    def factory(state, context: ScaleContext):
        a, b, c, d = model.local_jacobian_blocks(state, dt, grid, bc)
        state_u, state_v = context.state_block_scales
        residual_u, residual_v = context.residual_block_scales
        a_hat = a.reshape(-1) * state_u / residual_u
        b_hat = b.reshape(-1) * state_v / residual_u
        c_hat = c.reshape(-1) * state_u / residual_v
        d_hat = d.reshape(-1) * state_v / residual_v
        determinant = a_hat * d_hat - b_hat * c_hat
        signed_floor = jnp.where(determinant >= 0.0, determinant_floor, -determinant_floor)
        determinant = jnp.where(jnp.abs(determinant) < determinant_floor, signed_floor, determinant)

        return partial(
            _apply_local_inverse,
            a_hat=a_hat,
            b_hat=b_hat,
            c_hat=c_hat,
            d_hat=d_hat,
            determinant=determinant,
        )

    return factory

