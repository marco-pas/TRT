"""Physics-informed matrix-free preconditioners for stiff linear Su-Olson.

Preconditioner Taxonomy
-----------------------
1. ``none``: Identity (no preconditioning).
2. ``local-block``: Exact pointwise 2x2 inverse of (a, b, c, d), neglecting spatial
   diffusion. Directly uses ``su_olson_local_block_factory`` for uniform sigma=1.
3. ``diag-schur``: Exact 2x2 Schur elimination with point-diagonal scaling
   ``S_diag^{-1}`` (0 diffusion stencil applies).
4. ``jacobi-schur``: Schur elimination + K weighted Jacobi sweeps on ``S_diag^{-1} S``.
5. ``chebyshev-schur``: Schur elimination + textbook Chebyshev polynomial over an
   estimated spectral band [lambda_lo, lambda_hi] (converted to shifted basis).
6. ``adjoint-schur``: Differentiable Schur elimination parameterized in the shifted
   Chebyshev orthogonal basis ``T_k(I - S_diag^{-1} S) S_diag^{-1} r_S`` plus
   optional Schur coupling weights (beta_B, beta_C).

Why Shifted Chebyshev Basis Params ``c_0, ..., c_{K-1}``?
---------------------------------------------------------
By Gershgorin's theorem on FVM diffusion-reaction ``S`` with harmonic face
conductivities, ``lambda(S_diag^{-1} S)`` always lies in ``(0, 2]`` independently
of mesh spacing ``dx``, grid size ``nx``, or opacity jumps ``sigma(x)``.
Defining ``x = I - S_diag^{-1} S`` maps ``[0, 2] -> [-1, 1]``, so ``|T_k(x)| <= 1``
everywhere. Unlike factored roots ``prod(1 - omega_k * lambda)`` (which suffer
from permutation symmetry traps and high-frequency blowup if roots drift large),
the Chebyshev series enters ``M(theta)^{-1}`` linearly, eliminates permutation
symmetry, guarantees boundedness at high frequencies, and transfers across grid sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from trt_jfnk.discretization.diffusion import harmonic_mean
from trt_jfnk.solvers.block_preconditioners import su_olson_local_block_factory
from trt_jfnk.solvers.scaling import ScalePolicy, build_scale_context

from .stiff_su_olson import LinearSuOlsonProblem


@dataclass(frozen=True)
class PreconditionerSpec:
    """Wrapper holding a compiled preconditioner callable and its sweep count."""

    name: str
    apply_fn: Callable[[jax.Array], jax.Array] | None
    inner_sweeps_per_iter: int
    is_jittable: bool = True


def make_unpreconditioned_spec() -> PreconditionerSpec:
    return PreconditionerSpec(name="none", apply_fn=None, inner_sweeps_per_iter=0)


def make_local_block_spec(problem: LinearSuOlsonProblem) -> PreconditionerSpec:
    """Point-local 2x2 inverse using ``su_olson_local_block_factory`` where valid."""
    zeros = jnp.zeros(problem.size, dtype=jnp.float64)
    if float(jnp.max(jnp.abs(problem.sigma - 1.0))) < 1e-12:
        # Directly reuse the repo's Su-Olson local block factory for uniform sigma=1
        factory = su_olson_local_block_factory(
            problem.model, problem.dt, problem.grid, problem.bc
        )
        ctx = build_scale_context(zeros, problem.block_size, ScalePolicy("none"))
        raw_fn = factory(zeros, ctx)
        return PreconditionerSpec(
            name="local-block",
            apply_fn=jax.jit(raw_fn),
            inner_sweeps_per_iter=0,
        )

    a, b, c, d = problem.local_blocks
    det = a * d - b * c
    n = problem.block_size

    @jax.jit
    def apply_lb(v: jax.Array) -> jax.Array:
        rx, ry = v[:n], v[n:]
        return jnp.concatenate(((d * rx - b * ry) / det, (-c * rx + a * ry) / det))

    return PreconditionerSpec(name="local-block", apply_fn=apply_lb, inner_sweeps_per_iter=0)


def apply_shifted_chebyshev_schur(
    v: jax.Array,
    params: dict[str, jax.Array],
    problem: LinearSuOlsonProblem,
) -> jax.Array:
    """Differentiable matrix-free Schur preconditioner in shifted Chebyshev basis.

    Args:
        v: Flat vector ``[r_U, r_V]`` of size ``2 * grid.size``.
        params: Dict with:
            - ``poly_coeffs``: shape ``(K,)`` weights on ``T_k(I - D^{-1}S) D^{-1} r_S``
            - ``beta_b`` (optional scalar): weight on forward elimination ``(b/d) r_V``
            - ``beta_c`` (optional scalar): weight on backward substitution ``c u``
    """
    n = problem.block_size
    _, b, c, d = problem.local_blocks
    S_diag = problem.schur_diag
    poly = params["poly_coeffs"]
    beta_b = params.get("beta_b", jnp.array(1.0, dtype=v.dtype))
    beta_c = params.get("beta_c", jnp.array(1.0, dtype=v.dtype))

    rx, ry = v[:n], v[n:]
    rs = rx - beta_b * (b / d) * ry

    # Three-term recurrence for T_k(I - S_diag^{-1} S) (r_S / S_diag)
    # Cost: exactly (K - 1) calls to problem.apply_S
    t_prev = rs / S_diag
    acc = poly[0] * t_prev
    if poly.size > 1:
        t_cur = t_prev - problem.apply_S(t_prev) / S_diag
        acc = acc + poly[1] * t_cur
        for k in range(2, poly.size):
            t_next = 2.0 * (t_cur - problem.apply_S(t_cur) / S_diag) - t_prev
            acc = acc + poly[k] * t_next
            t_prev, t_cur = t_cur, t_next

    du = acc
    dv = (ry - beta_c * c * du) / d
    return jnp.concatenate((du, dv))


def apply_shifted_chebyshev_schur_with_basis(
    v: jax.Array,
    poly: jax.Array,
    problem: LinearSuOlsonProblem,
) -> tuple[jax.Array, jax.Array]:
    """Forward shifted-Chebyshev Schur action returning ``(z, T_basis_modes)``.

    Records the ``K`` sweep vectors ``t_k = T_k(I - S_diag^{-1} S) (S_diag^{-1} r_S)``
    needed to compute exact parameter sensitivities ``<w_S, t_k>`` in the backward
    discrete-adjoint pass without automatic differentiation.
    """
    n = problem.block_size
    _, b, c, d = problem.local_blocks
    S_diag = problem.schur_diag

    rx, ry = v[:n], v[n:]
    rs = rx - (b / d) * ry

    t_prev = rs / S_diag
    modes = [t_prev]
    acc = poly[0] * t_prev
    if poly.size > 1:
        t_cur = t_prev - problem.apply_S(t_prev) / S_diag
        modes.append(t_cur)
        acc = acc + poly[1] * t_cur
        for k in range(2, poly.size):
            t_next = 2.0 * (t_cur - problem.apply_S(t_cur) / S_diag) - t_prev
            modes.append(t_next)
            acc = acc + poly[k] * t_next
            t_prev, t_cur = t_cur, t_next

    du = acc
    dv = (ry - c * du) / d
    return jnp.concatenate((du, dv)), jnp.stack(modes, axis=0)


def apply_shifted_chebyshev_schur_transpose_and_grad(
    w: jax.Array,
    poly: jax.Array,
    basis_modes: jax.Array,
    problem: LinearSuOlsonProblem,
) -> tuple[jax.Array, jax.Array]:
    """Exact algebraic transpose ``M(theta)^{-T} w`` and parameter gradient ``<w_S, t_k>``.

    Uses ``(T_k(I - S_diag^{-1} S) S_diag^{-1})^T = T_k(I - S_diag^{-1} S^T) S_diag^{-1}``
    so the transpose holds identically even on block-triangular Dirichlet boundary rows.
    """
    n = problem.block_size
    _, b, c, d = problem.local_blocks
    S_diag = problem.schur_diag

    wx, wy = w[:n], w[n:]
    ws = wx - (c / d) * wy
    grad_poly = basis_modes @ ws

    t_prev = ws / S_diag
    u_tilde = poly[0] * t_prev
    if poly.size > 1:
        t_cur = t_prev - problem.apply_ST(t_prev) / S_diag
        u_tilde = u_tilde + poly[1] * t_cur
        for k in range(2, poly.size):
            t_next = 2.0 * (t_cur - problem.apply_ST(t_cur) / S_diag) - t_prev
            u_tilde = u_tilde + poly[k] * t_next
            t_prev, t_cur = t_cur, t_next

    v_tilde = wy / d - (b / d) * u_tilde
    return jnp.concatenate((u_tilde, v_tilde)), grad_poly


def apply_neumann_schur(
    v: jax.Array,
    params: dict[str, jax.Array],
    problem: LinearSuOlsonProblem,
) -> jax.Array:
    """Differentiable matrix-free Schur preconditioner in truncated Neumann power basis.

    Evaluates ``sum_{k=0}^{K-1} c_k Z^k (S_diag^{-1} r_S)`` where ``Z = I - S_diag^{-1} S``.
    Cost: exactly ``(K - 1)`` calls to ``problem.apply_S``.
    """
    n = problem.block_size
    _, b, c, d = problem.local_blocks
    S_diag = problem.schur_diag
    poly = params["poly_coeffs"]
    beta_b = params.get("beta_b", jnp.array(1.0, dtype=v.dtype))
    beta_c = params.get("beta_c", jnp.array(1.0, dtype=v.dtype))

    rx, ry = v[:n], v[n:]
    rs = rx - beta_b * (b / d) * ry

    m_cur = rs / S_diag
    acc = poly[0] * m_cur
    for k in range(1, poly.size):
        m_cur = m_cur - problem.apply_S(m_cur) / S_diag
        acc = acc + poly[k] * m_cur

    du = acc
    dv = (ry - beta_c * c * du) / d
    return jnp.concatenate((du, dv))


def compute_spai_cell_features(problem: LinearSuOlsonProblem) -> tuple[jax.Array, jax.Array]:
    """Compute dimensionless cell-local FVM stencil invariants for Sparse Approximate Inverse (SPAI):
    1. ``gamma_i = sum_{j!=i} |S_{ij}| / S_{ii} = 1 - s_eff_i / S_diag_i`` in ``[0, 1)``
       (local diffusive coupling fraction).
    2. ``alpha_sq_i = sum_{j!=i} (S_{ij} / S_{ii})^2`` in ``[0, 0.5]``
       (local off-diagonal Frobenius squared column/row norm for exact 0-ring SPAI).
    """
    D = problem.diffusion_coef
    grid = problem.grid
    w = problem.dt * problem.model.integrator.theta
    dp = harmonic_mean(D, jnp.roll(D, -1, axis=0))
    dm = harmonic_mean(D, jnp.roll(D, 1, axis=0))
    ep = harmonic_mean(D, jnp.roll(D, -1, axis=1))
    em = harmonic_mean(D, jnp.roll(D, 1, axis=1))
    alpha_sq = (
        (w * dp / grid.dx**2) ** 2
        + (w * dm / grid.dx**2) ** 2
        + (w * ep / grid.dy**2) ** 2
        + (w * em / grid.dy**2) ** 2
    ).reshape(-1) / (problem.schur_diag**2)
    alpha_sq = jnp.where(problem.dirichlet_mask, 0.0, alpha_sq)
    gamma = jnp.where(
        problem.dirichlet_mask,
        0.0,
        1.0 - problem.schur_eff_diag / problem.schur_diag,
    )
    return gamma, alpha_sq


def apply_spai_schur(
    v: jax.Array,
    params: dict[str, jax.Array],
    problem: LinearSuOlsonProblem,
    gamma: jax.Array | None = None,
    alpha_sq: jax.Array | None = None,
) -> jax.Array:
    """Differentiable Stencil-Parameterized Sparse Approximate Inverse (SPAI) Schur preconditioner.

    Constructs a ``(K-1)``-ring spatially-adaptive approximate inverse ``M_SPAI(theta) ~ S^{-1}``
    without Chebyshev recurrences:
      1. Frobenius-norm SPAI diagonal scaling:
           ``d_spai_i = (1 + spai_frob * alpha_sq_i) / S_diag_i``
      2. Multi-ring spatially-weighted SPAI stencil accumulation modulated by local diffusivity
         fraction ``gamma_i = 1 - s_eff_i / S_diag_i``.
    Cost: exactly ``(K - 1)`` calls to ``problem.apply_S``.
    """
    if gamma is None or alpha_sq is None:
        gamma, alpha_sq = compute_spai_cell_features(problem)

    n = problem.block_size
    _, b, c, d = problem.local_blocks
    S_diag = problem.schur_diag
    poly = params["poly_coeffs"]
    spai_frob = params.get("spai_frob", jnp.array(-0.5, dtype=v.dtype))
    spai_gamma = params.get("spai_gamma", jnp.array(0.0, dtype=v.dtype))
    beta_b = params.get("beta_b", jnp.array(1.0, dtype=v.dtype))
    beta_c = params.get("beta_c", jnp.array(1.0, dtype=v.dtype))

    rx, ry = v[:n], v[n:]
    rs = rx - beta_b * (b / d) * ry

    frob_scale = jnp.maximum(0.2, 1.0 + spai_frob * alpha_sq)
    gamma_mod = jnp.maximum(0.2, 1.0 + spai_gamma * (gamma - 0.5))

    m_cur = (rs / S_diag) * frob_scale
    acc = poly[0] * m_cur
    for k in range(1, poly.size):
        z_cur = m_cur - problem.apply_S(m_cur) / S_diag
        m_cur = gamma_mod * z_cur
        acc = acc + poly[k] * m_cur

    du = acc
    dv = (ry - beta_c * c * du) / d
    return jnp.concatenate((du, dv))


def jacobi_polynomial_to_cheb_coeffs(K: int, omega: float = 2.0 / 3.0) -> jnp.ndarray:
    """Exact representation of K-step damped Jacobi in the shifted Chebyshev basis.

    K-step Jacobi from u_0 = 0 gives:
        u_K = sum_{j=0}^{K-1} omega * (1 - omega * lambda)^j / lambda_diag * r_S
    Writing lambda = 1 - z (z = 1 - lambda in [-1, 1]) yields a degree-(K-1)
    polynomial in z, which we project analytically onto T_0(z), ..., T_{K-1}(z).
    """
    # Exact Chebyshev Gauss quadrature projection on K nodes (exact for degree < K)
    theta_nodes = (jnp.arange(K, dtype=jnp.float64) + 0.5) * jnp.pi / K
    z_nodes = jnp.cos(theta_nodes)
    lam_nodes = 1.0 - z_nodes
    # Evaluate Jacobi inverse polynomial sum_{j=0}^{K-1} omega * (1 - omega * lam)^j
    vals = jnp.zeros_like(lam_nodes)
    factor = jnp.ones_like(lam_nodes)
    for _ in range(K):
        vals = vals + omega * factor
        factor = factor * (1.0 - omega * lam_nodes)
    coeffs = []
    for k in range(K):
        Tk = jnp.cos(k * theta_nodes)
        weight = (1.0 / K) if k == 0 else (2.0 / K)
        coeffs.append(weight * jnp.sum(vals * Tk))
    return jnp.array(coeffs, dtype=jnp.float64)


def chebyshev_interval_coeffs(
    K: int,
    lambda_lo: float,
    lambda_hi: float = 2.0,
) -> jnp.ndarray:
    """Analytical Chebyshev polynomial preconditioning S^{-1} on [lambda_lo, lambda_hi],
    expressed directly in the shifted Chebyshev basis on [0, 2].

    Since the residual polynomial R_K(lam) = T_K((c - lam)/h) / T_K(c/h) has R_K(0)=1,
    the corresponding approximate inverse is (1 - R_K(lam)) / lam.
    """
    theta_nodes = (jnp.arange(K, dtype=jnp.float64) + 0.5) * np.pi / K
    z_nodes = jnp.cos(theta_nodes)
    lam_nodes = 1.0 - z_nodes

    center = 0.5 * (lambda_hi + lambda_lo)
    half_width = 0.5 * (lambda_hi - lambda_lo)

    def eval_T_complex_or_real(n: int, x: jnp.ndarray) -> jnp.ndarray:
        # Three-term Chebyshev evaluation valid for |x| <= 1 and |x| > 1 smoothly
        t0 = jnp.ones_like(x)
        if n == 0:
            return t0
        t1 = x
        for _ in range(2, n + 1):
            t0, t1 = t1, 2.0 * x * t1 - t0
        return t1

    # Degree K residual polynomial R_K(lam) gives degree (K-1) inverse Q_{K-1}(lam) = (1 - R_K(lam))/lam
    arg = (center - lam_nodes) / half_width
    arg0 = jnp.array(center / half_width, dtype=jnp.float64)
    Rk = eval_T_complex_or_real(K, arg) / eval_T_complex_or_real(K, arg0)
    lam_safe = jnp.where(jnp.abs(lam_nodes) < 1e-12, 1e-12, lam_nodes)
    q_vals = (1.0 - Rk) / lam_safe

    coeffs = []
    for k in range(K):
        Tk = np.cos(k * theta_nodes)
        weight = (1.0 / K) if k == 0 else (2.0 / K)
        coeffs.append(weight * jnp.sum(q_vals * Tk))
    return jnp.array(coeffs, dtype=jnp.float64)


def make_parameterized_schur_spec(
    name: str,
    problem: LinearSuOlsonProblem,
    params: dict[str, jax.Array],
    family: str = "chebyshev",
) -> PreconditionerSpec:
    K = int(params["poly_coeffs"].size)
    fam = family.lower()
    if fam == "chebyshev":
        apply_fn = jax.jit(lambda v: apply_shifted_chebyshev_schur(v, params, problem))
    elif fam == "neumann":
        apply_fn = jax.jit(lambda v: apply_neumann_schur(v, params, problem))
    elif fam == "spai":
        gamma, alpha_sq = compute_spai_cell_features(problem)
        apply_fn = jax.jit(lambda v: apply_spai_schur(v, params, problem, gamma, alpha_sq))
    else:
        raise ValueError(f"Unknown preconditioner family '{family}'; expected 'chebyshev', 'neumann', or 'spai'.")
    return PreconditionerSpec(
        name=name,
        apply_fn=apply_fn,
        inner_sweeps_per_iter=max(0, K - 1),
    )


def make_diag_schur_spec(problem: LinearSuOlsonProblem) -> PreconditionerSpec:
    return make_parameterized_schur_spec(
        "diag-schur (K=1)",
        problem,
        {"poly_coeffs": jnp.array([1.0], dtype=jnp.float64)},
    )


def make_jacobi_schur_spec(
    problem: LinearSuOlsonProblem,
    K: int = 6,
    omega: float = 2.0 / 3.0,
) -> PreconditionerSpec:
    coeffs = jacobi_polynomial_to_cheb_coeffs(K, omega=omega)
    return make_parameterized_schur_spec(
        f"jacobi-schur (K={K}, w={omega:.2f})",
        problem,
        {"poly_coeffs": coeffs},
    )


def make_neumann_schur_spec(
    problem: LinearSuOlsonProblem,
    K: int = 6,
) -> PreconditionerSpec:
    """Classical unweighted truncated Neumann series sum_{k=0}^{K-1} Z^k S_diag^{-1}."""
    coeffs = jnp.ones((K,), dtype=jnp.float64)
    return make_parameterized_schur_spec(
        f"neumann-schur (K={K})",
        problem,
        {"poly_coeffs": coeffs},
        family="neumann",
    )


def make_spai_schur_spec(
    problem: LinearSuOlsonProblem,
    K: int = 6,
) -> PreconditionerSpec:
    """Analytical Frobenius-norm Sparse Approximate Inverse (SPAI) baseline."""
    coeffs = jnp.array([1.0 - k / (K + 1.0) for k in range(K)], dtype=jnp.float64)
    return make_parameterized_schur_spec(
        f"spai-schur (K={K})",
        problem,
        {
            "poly_coeffs": coeffs,
            "spai_frob": jnp.array(-0.5, dtype=jnp.float64),
            "spai_gamma": jnp.array(0.0, dtype=jnp.float64),
        },
        family="spai",
    )


def make_chebyshev_schur_spec(
    problem: LinearSuOlsonProblem,
    K: int = 6,
    lambda_lo: float | None = None,
    lambda_hi: float = 2.0,
) -> PreconditionerSpec:
    if lambda_lo is None:
        # Rough analytical minimum eigenvalue ratio min(s_eff / S_diag)
        mask = problem.dirichlet_mask
        ratios = jnp.where(mask, 1.0, problem.schur_eff_diag / problem.schur_diag)
        lambda_lo = float(jnp.min(ratios))
    coeffs = chebyshev_interval_coeffs(K, lambda_lo=lambda_lo, lambda_hi=lambda_hi)
    return make_parameterized_schur_spec(
        f"chebyshev-schur (K={K}, lo={lambda_lo:.2e})",
        problem,
        {"poly_coeffs": coeffs},
    )


def make_exact_schur_oracle_spec(problem: LinearSuOlsonProblem) -> PreconditionerSpec:
    """CPU sparse-direct LU Schur preconditioner (theoretical iteration lower bound)."""
    grid = problem.grid
    D = np.asarray(problem.diffusion_coef)
    w = problem.dt * problem.model.integrator.theta
    mask = np.asarray(problem.dirichlet_mask).reshape(grid.shape)
    s_eff = np.asarray(problem.schur_eff_diag).reshape(grid.shape)
    b = np.asarray(problem.local_blocks[1])
    c = np.asarray(problem.local_blocks[2])
    d = np.asarray(problem.local_blocks[3])

    idx = np.arange(grid.size).reshape(grid.shape)
    interior = ~mask
    ii = idx[interior]

    dp = np.asarray(harmonic_mean(problem.diffusion_coef, jnp.roll(problem.diffusion_coef, -1, axis=0)))
    dm = np.asarray(harmonic_mean(problem.diffusion_coef, jnp.roll(problem.diffusion_coef, 1, axis=0)))
    ep = np.asarray(harmonic_mean(problem.diffusion_coef, jnp.roll(problem.diffusion_coef, -1, axis=1)))
    em = np.asarray(harmonic_mean(problem.diffusion_coef, jnp.roll(problem.diffusion_coef, 1, axis=1)))

    wx_p = w * dp[interior] / (grid.dx**2)
    wx_m = w * dm[interior] / (grid.dx**2)
    wy_p = w * ep[interior] / (grid.dy**2)
    wy_m = w * em[interior] / (grid.dy**2)

    diag_rows = idx.reshape(-1)
    diag_vals = np.where(mask.reshape(-1), 1.0, np.asarray(problem.schur_diag))

    # Neighbor stencils (Dirichlet interior nodes never lie on boundaries, so roll indices
    # map cleanly to adjacent boundary or interior cells for both periodic and Dirichlet y).
    rows = np.concatenate((diag_rows, ii, ii, ii, ii))
    cols = np.concatenate(
        (
            diag_rows,
            np.roll(idx, -1, axis=0)[interior],
            np.roll(idx, 1, axis=0)[interior],
            np.roll(idx, -1, axis=1)[interior],
            np.roll(idx, 1, axis=1)[interior],
        )
    )
    vals = np.concatenate((diag_vals, -wx_p, -wx_m, -wy_p, -wy_m))

    S_csc = coo_matrix((vals, (rows, cols)), shape=(grid.size, grid.size)).tocsc()
    factor = splu(S_csc)
    n = problem.block_size

    def apply_exact_schur(v: jax.Array) -> jax.Array:
        v_np = np.asarray(jax.device_get(v), dtype=np.float64)
        rx, ry = v_np[:n], v_np[n:]
        rs = rx - (b / d) * ry
        du = factor.solve(rs)
        dv = (ry - c * du) / d
        return jnp.asarray(np.concatenate((du, dv)), dtype=v.dtype)

    return PreconditionerSpec(
        name="exact-schur (CPU splu oracle)",
        apply_fn=apply_exact_schur,
        inner_sweeps_per_iter=0,
        is_jittable=False,
    )
