"""Stiff linear Su-Olson toy problem builders (bypassing Newton / TRT).

Reuses the existing discretization and model components in ``trt_jfnk`` to form
purely linear sparse/matrix-free systems ``A u = b`` in two stiffness regimes:

1. ``uniform``: Directly wraps ``SuOlsonLinearModel`` with stiff time step /
   fine mesh diffusion CFL (``dt * D / dx**2 >> 1``) and stiff coupling ``epsilon``.
2. ``heterogeneous``: Generalized linear Su-Olson with spatially varying
   opacity ``sigma(x, y)`` (e.g., thin diffusing background + optically thick slab),
   discretized via ``variable_diffusion`` and harmonic face conductivities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import jax
import jax.numpy as jnp

from trt_jfnk.discretization.boundary import (
    DIRICHLET,
    PERIODIC,
    BoundaryCondition2D,
    boundary_mask,
    enforce_radiation_residual,
)
from trt_jfnk.discretization.diffusion import harmonic_mean, variable_diffusion
from trt_jfnk.discretization.grid import Grid2D
from trt_jfnk.discretization.time_integrators import ThetaMethod
from trt_jfnk.models.su_olson_linear import SuOlsonLinearModel


@dataclass(frozen=True)
class LinearSuOlsonProblem:
    """Matrix-free linear system ``A u = b`` and FVM Schur blocks for Su-Olson."""

    name: str
    grid: Grid2D
    bc: BoundaryCondition2D
    model: SuOlsonLinearModel
    dt: float
    epsilon: float
    sigma: jax.Array
    diffusion_coef: jax.Array
    rhs: jax.Array
    local_blocks: tuple[jax.Array, jax.Array, jax.Array, jax.Array]
    schur_eff_diag: jax.Array
    schur_diag: jax.Array
    dirichlet_mask: jax.Array
    apply_A: Callable[[jax.Array], jax.Array]
    apply_AT: Callable[[jax.Array], jax.Array]
    apply_S: Callable[[jax.Array], jax.Array]
    apply_ST: Callable[[jax.Array], jax.Array]

    @property
    def size(self) -> int:
        return 2 * self.grid.size

    @property
    def block_size(self) -> int:
        return self.grid.size


def _exact_diffusion_diagonal(D: jax.Array, grid: Grid2D) -> jax.Array:
    """Exact cell diagonal of ``-variable_diffusion(., D, grid, bc)`` on interior nodes."""
    dp = harmonic_mean(D, jnp.roll(D, -1, axis=0))
    dm = harmonic_mean(D, jnp.roll(D, 1, axis=0))
    ep = harmonic_mean(D, jnp.roll(D, -1, axis=1))
    em = harmonic_mean(D, jnp.roll(D, 1, axis=1))
    return (dp + dm) / (grid.dx**2) + (ep + em) / (grid.dy**2)


def build_stiff_su_olson_problem(
    regime: Literal["uniform", "heterogeneous"] = "uniform",
    nx: int = 129,
    ny: int | None = None,
    x_min: float = -5.0,
    x_max: float = 5.0,
    dt: float = 1.0,
    theta: float = 1.0,
    epsilon: float = 100.0,
    sigma_bg: float = 1.0,
    sigma_slab: float = 1.0e3,
    slab_half_width: float = 1.5,
    source_amplitude: float = 1.0,
    source_width: float = 0.5,
    spatial_dim: Literal["1d", "2d"] = "1d",
) -> LinearSuOlsonProblem:
    """Build a purely linear stiff Su-Olson FVM test problem (A u = b).

    When ``spatial_dim='1d'`` (default), uses an x-varying strip (``ny=8`` by default)
    with Dirichlet-x / periodic-y boundaries. When ``spatial_dim='2d'``, builds an
    isotropic square domain ``[x_min, x_max]^2`` (``ny=nx`` by default) with Dirichlet
    boundaries in both ``x`` and ``y``, a 2D radial Gaussian source, and (for
    ``regime='heterogeneous'``) a central square opaque block.

    For ``regime='uniform'`` (with ``sigma_bg=1.0``), this uses
    ``SuOlsonLinearModel`` directly from ``trt_jfnk.models.su_olson_linear``.
    For ``regime='heterogeneous'``, it constructs a linear multi-region
    Su-Olson system with an optically thick central region embedded in a
    strongly diffusive background using ``variable_diffusion``.
    """
    jax.config.update("jax_enable_x64", True)
    dtype = jnp.float64

    if spatial_dim == "1d":
        ny_eff = 8 if ny is None else ny
        y_min, y_max, periodic_y = -0.5, 0.5, True
        bc = BoundaryCondition2D(DIRICHLET, PERIODIC, 0.0)
    elif spatial_dim == "2d":
        ny_eff = nx if ny is None else ny
        y_min, y_max, periodic_y = x_min, x_max, False
        bc = BoundaryCondition2D(DIRICHLET, DIRICHLET, 0.0)
    else:
        raise ValueError(f"Unknown spatial_dim '{spatial_dim}'; expected '1d' or '2d'.")

    grid = Grid2D(
        nx=nx,
        ny=ny_eff,
        x_min=x_min,
        x_max=x_max,
        y_min=y_min,
        y_max=y_max,
        periodic_x=False,
        periodic_y=periodic_y,
    )
    integrator = ThetaMethod(theta=theta)
    mask = boundary_mask(grid, bc)
    mask_flat = mask.reshape(-1)
    w = dt * theta

    x, y = grid.mesh
    if spatial_dim == "1d":
        source = (source_amplitude * jnp.exp(-0.5 * (x / source_width) ** 2)).astype(dtype)
    else:
        source = (
            source_amplitude * jnp.exp(-0.5 * (x**2 + y**2) / (source_width**2))
        ).astype(dtype)
    zeros = jnp.zeros(2 * grid.size, dtype=dtype)

    if regime == "uniform":
        diffusion_val = 1.0 / (3.0 * sigma_bg)
        model = SuOlsonLinearModel(
            epsilon=epsilon,
            diffusion=diffusion_val,
            integrator=integrator,
        )
        sigma = jnp.full(grid.shape, sigma_bg, dtype=dtype)
        D = jnp.full(grid.shape, diffusion_val, dtype=dtype)

        if sigma_bg == 1.0:
            def residual_fn(state):
                return model.residual(state, zeros, dt, source, source, grid, bc)

            a, b, c, d = model.local_jacobian_blocks(zeros, dt, grid, bc)
        else:
            def residual_fn(state):
                u, v = model.unpack(state, grid)
                rhs_u = D[0, 0] * variable_diffusion(u, jnp.ones_like(u), grid, bc) - sigma * (u - v) + source
                rhs_v = epsilon * sigma * (u - v)
                res_u = u - dt * theta * rhs_u - dt * (1.0 - theta) * source
                res_v = v - dt * theta * rhs_v
                res_u = enforce_radiation_residual(res_u, u, grid, bc)
                return model.pack(res_u, res_v)

            a = jnp.where(mask, 1.0, 1.0 + w * sigma)
            b = jnp.where(mask, 0.0, -w * sigma)
            c = -w * epsilon * sigma
            d = 1.0 + w * epsilon * sigma

    elif regime == "heterogeneous":
        model = SuOlsonLinearModel(epsilon=epsilon, diffusion=1.0 / (3.0 * sigma_bg), integrator=integrator)
        if spatial_dim == "1d":
            in_slab = jnp.abs(x) <= slab_half_width
        else:
            in_slab = (jnp.abs(x) <= slab_half_width) & (jnp.abs(y) <= slab_half_width)
        sigma = jnp.where(in_slab, sigma_slab, sigma_bg).astype(dtype)
        D = (1.0 / (3.0 * sigma)).astype(dtype)

        def residual_fn(state):
            u, v = model.unpack(state, grid)
            rhs_u = variable_diffusion(u, D, grid, bc) - sigma * (u - v) + source
            rhs_v = epsilon * sigma * (u - v)
            res_u = u - dt * theta * rhs_u - dt * (1.0 - theta) * source
            res_v = v - dt * theta * rhs_v
            res_u = enforce_radiation_residual(res_u, u, grid, bc)
            return model.pack(res_u, res_v)

        a = jnp.where(mask, 1.0, 1.0 + w * sigma)
        b = jnp.where(mask, 0.0, -w * sigma)
        c = -w * epsilon * sigma
        d = 1.0 + w * epsilon * sigma

    else:
        raise ValueError(f"Unknown regime '{regime}'; expected 'uniform' or 'heterogeneous'.")

    rhs = -residual_fn(zeros)
    _, linear_A = jax.linearize(residual_fn, zeros)
    apply_A = jax.jit(linear_A)

    # Exact FVM transpose action A^T w via reverse-mode linear_transpose
    transpose_fn = jax.linear_transpose(linear_A, zeros)
    apply_AT = jax.jit(lambda w_vec: transpose_fn(w_vec)[0])

    a_flat = a.reshape(-1)
    b_flat = b.reshape(-1)
    c_flat = c.reshape(-1)
    d_flat = d.reshape(-1)
    s_eff_grid = (a_flat - (b_flat * c_flat) / d_flat).reshape(grid.shape)

    lap_diag = _exact_diffusion_diagonal(D, grid)
    S_diag_grid = jnp.where(mask, 1.0, s_eff_grid + w * lap_diag)

    def _raw_S(u_rad_flat: jax.Array) -> jax.Array:
        u2 = u_rad_flat.reshape(grid.shape)
        # Note: variable_diffusion(u, D, grid, bc) is already 0 on Dirichlet mask.
        Su = s_eff_grid * u2 - w * variable_diffusion(u2, D, grid, bc)
        Su = jnp.where(mask, u2, Su)
        return Su.reshape(-1)

    apply_S = jax.jit(_raw_S)
    zeros_rad = jnp.zeros(grid.size, dtype=dtype)
    transpose_S_fn = jax.linear_transpose(_raw_S, zeros_rad)
    apply_ST = jax.jit(lambda w_rad: transpose_S_fn(w_rad)[0])

    prob_name = f"{regime}_nx{nx}_ny{ny_eff}_dt{dt}_eps{epsilon:g}"
    if spatial_dim == "2d":
        prob_name = f"2d_{prob_name}"

    return LinearSuOlsonProblem(
        name=prob_name,
        grid=grid,
        bc=bc,
        model=model,
        dt=dt,
        epsilon=epsilon,
        sigma=sigma,
        diffusion_coef=D,
        rhs=rhs,
        local_blocks=(a_flat, b_flat, c_flat, d_flat),
        schur_eff_diag=s_eff_grid.reshape(-1),
        schur_diag=S_diag_grid.reshape(-1),
        dirichlet_mask=mask_flat,
        apply_A=apply_A,
        apply_AT=apply_AT,
        apply_S=apply_S,
        apply_ST=apply_ST,
    )
