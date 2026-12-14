"""Optimization of matrix-free Right-GMRES Schur preconditioners.

Minimizes the finite-horizon ``m``-step Right-GMRES objective:
    J(theta) = J_traj(theta) + J_pos(theta) + J_reg(theta)

where:
  - ``J_traj(theta) = (1 / N_p) sum_{s=1}^{N_p} 0.5 * log((||r_m^(s)(theta)||_2^2 + eps_sq) / (||b^(s)||_2^2 + eps_sq))``
    is the mean log-relative physical residual ``r_m = b - A x_m(theta)`` after ``m`` steps.
  - ``J_pos(theta) = lambda_pos * sum_{q=1}^{N_q} softplus(beta * (eps_pos - p_theta(lambda_q))) / beta``
    enforces ``p_theta(lambda_q) >= eps_pos > 0`` at Gauss-Lobatto nodes ``lambda_q in [0, 2]``.
  - ``J_reg(theta) = 0.5 * lambda_reg * ||theta - theta_0||_2^2`` anchors ``theta`` to ``theta_0``.

Supports three exact gradient methods (``grad_mode``):
  - ``'fwd'``: Forward-mode AD (``jax.jacfwd``).
  - ``'bwd'``: Reverse-mode AD (``jax.value_and_grad``).
  - ``'discrete_adjoint'``: Hand-derived Right-GMRES discrete adjoint via ``A^T`` and ``M^{-T}``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Literal

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as opt

from .preconditioners import (
    PreconditionerSpec,
    apply_neumann_schur,
    apply_shifted_chebyshev_schur,
    apply_shifted_chebyshev_schur_transpose_and_grad,
    apply_shifted_chebyshev_schur_with_basis,
    apply_spai_schur,
    compute_spai_cell_features,
    jacobi_polynomial_to_cheb_coeffs,
    make_parameterized_schur_spec,
)
from .right_gmres import explicit_right_gmres_discrete_adjoint, fixed_right_gmres
from .stiff_su_olson import LinearSuOlsonProblem

GradMode = Literal["fwd", "bwd", "discrete_adjoint"]
BARRIER_SHARPNESS: float = 30.0


@dataclass(frozen=True)
class AdjointOptimizationResult:
    """Optimized preconditioner parameters and training diagnostics."""

    params: dict[str, jax.Array]
    preconditioner: PreconditionerSpec
    initial_loss: float
    final_loss: float
    optimization_time_s: float
    num_evals: int
    converged: bool
    history: tuple[float, ...]
    grad_mode: str = "bwd"


def generate_probe_rhs_batch(
    problem: LinearSuOlsonProblem,
    num_smooth_modes: int = 3,
    num_random_probes: int = 4,
    seed: int = 42,
) -> jax.Array:
    """Build a normalized ensemble of RHS vectors spanning smooth, global, and random modes.

    Broadband pulses and a domain-filling parabolic profile excite low-frequency
    diffusive eigenvalues without lying in a low-dimensional exact Fourier eigenspace
    where fixed-m GMRES would break down early.
    """
    dtype = jnp.float64
    rhs_list = [problem.rhs]
    x, y = problem.grid.mesh
    Lx = problem.grid.x_max - problem.grid.x_min
    Ly = problem.grid.y_max - problem.grid.y_min
    mask = problem.dirichlet_mask.reshape(problem.grid.shape)

    if problem.grid.periodic_y:
        # Global domain-spanning mode to weight the smallest diffusive eigenvalue lambda_min
        broad_u = (1.0 - (2.0 * x / Lx) ** 2) * (
            1.0 + 0.15 * (x / Lx) + 0.2 * jnp.sin(2.0 * jnp.pi * y / max(Ly, 1e-12))
        )
        broad_u = jnp.where(mask, 0.0, broad_u).reshape(-1)
        rhs_list.append(jnp.concatenate((broad_u, 0.3 * broad_u)))

        # Broadband non-eigenmode smooth pulses
        centers = [-0.22 * Lx, 0.15 * Lx, 0.05 * Lx]
        widths = [0.18 * Lx, 0.08 * Lx, 0.25 * Lx]
        for mode in range(min(num_smooth_modes, len(centers))):
            xc, wc = centers[mode], widths[mode]
            u_mode = jnp.exp(-0.5 * ((x - xc) / wc) ** 2) * (
                1.0 + 0.3 * jnp.sin(2.0 * jnp.pi * y / max(Ly, 1e-12)) + 0.2 * (x / Lx)
            )
            u_mode = jnp.where(mask, 0.0, u_mode).reshape(-1)
            v_mode = ((-1.0) ** mode) * 0.5 * u_mode
            rhs_list.append(jnp.concatenate((u_mode, v_mode)))
    else:
        # True 2D Dirichlet domain: vanish smoothly at all 4 walls & localize in (x, y)
        broad_u = (
            (1.0 - (2.0 * x / Lx) ** 2)
            * (1.0 - (2.0 * y / Ly) ** 2)
            * (1.0 + 0.15 * (x / Lx) - 0.12 * (y / Ly))
        )
        broad_u = jnp.where(mask, 0.0, broad_u).reshape(-1)
        rhs_list.append(jnp.concatenate((broad_u, 0.3 * broad_u)))

        centers_2d = [(-0.22 * Lx, 0.10 * Ly), (0.15 * Lx, -0.18 * Ly), (0.05 * Lx, 0.20 * Ly)]
        widths_2d = [0.18 * Lx, 0.08 * Lx, 0.25 * Lx]
        for mode in range(min(num_smooth_modes, len(centers_2d))):
            xc, yc = centers_2d[mode]
            wc = widths_2d[mode]
            u_mode = jnp.exp(-0.5 * (((x - xc) ** 2 + (y - yc) ** 2) / (wc**2))) * (
                1.0 + 0.2 * (x / Lx) - 0.15 * (y / Ly)
            )
            u_mode = jnp.where(mask, 0.0, u_mode).reshape(-1)
            v_mode = ((-1.0) ** mode) * 0.5 * u_mode
            rhs_list.append(jnp.concatenate((u_mode, v_mode)))

    key = jax.random.PRNGKey(seed)
    rand_vecs = jax.random.normal(key, (num_random_probes, problem.size), dtype=dtype)
    for k in range(num_random_probes):
        r_vec = rand_vecs[k]
        r_vec = r_vec.at[: problem.block_size].set(
            jnp.where(problem.dirichlet_mask, 0.0, r_vec[: problem.block_size])
        )
        rhs_list.append(r_vec)

    batch = jnp.stack(rhs_list, axis=0)
    norms = jnp.linalg.norm(batch, axis=1, keepdims=True)
    return batch / jnp.maximum(norms, 1e-15)


def pack_params(
    theta_vec: jnp.ndarray,
    K: int,
    learn_coupling: bool = False,
    normalize_c0: bool = False,
    family: str = "chebyshev",
) -> dict[str, jax.Array]:
    if normalize_c0:
        one = jnp.array([1.0], dtype=theta_vec.dtype)
        poly = jnp.concatenate((one, theta_vec[: K - 1]))
        offset = K - 1
    else:
        poly = theta_vec[:K]
        offset = K
    params: dict[str, jax.Array] = {"poly_coeffs": poly}
    if family.lower() == "spai":
        params["spai_frob"] = theta_vec[offset]
        params["spai_gamma"] = theta_vec[offset + 1]
        offset += 2
    if learn_coupling:
        params["beta_b"] = theta_vec[offset]
        params["beta_c"] = theta_vec[offset + 1]
    return params


def unpack_params(
    params: dict[str, jax.Array],
    learn_coupling: bool = False,
    normalize_c0: bool = False,
    family: str = "chebyshev",
) -> jnp.ndarray:
    parts = [params["poly_coeffs"][1:] if normalize_c0 else params["poly_coeffs"]]
    if family.lower() == "spai":
        parts.append(
            jnp.array(
                [params.get("spai_frob", 0.0), params.get("spai_gamma", 0.0)],
                dtype=jnp.float64,
            )
        )
    if learn_coupling:
        parts.append(
            jnp.array([params["beta_b"], params["beta_c"]], dtype=jnp.float64)
        )
    return jnp.concatenate(parts)


def verify_adjoint_gradient(
    loss_and_grad_fn,
    theta: jnp.ndarray,
    seed: int = 7,
    h_fd: float = 2.0e-6,
) -> dict[str, object]:
    """Verify reverse-mode discrete adjoint gradients via central FD and O(h^2) Taylor test."""
    val, grad = loss_and_grad_fn(theta)
    key = jax.random.PRNGKey(seed)
    direction = jax.random.normal(key, theta.shape, dtype=jnp.float64)
    direction = direction / jnp.linalg.norm(direction)

    dir_deriv_ad = float(jnp.dot(grad, direction))

    # 1. Central finite-difference directional derivative check
    v_plus, _ = loss_and_grad_fn(theta + h_fd * direction)
    v_minus, _ = loss_and_grad_fn(theta - h_fd * direction)
    dir_deriv_fd = float((v_plus - v_minus) / (2.0 * h_fd))
    rel_err = abs(dir_deriv_ad - dir_deriv_fd) / max(abs(dir_deriv_ad), abs(dir_deriv_fd), 1e-12)

    # 2. Taylor O(h^2) remainder check: |L(theta + h d) - L(theta) - h <g, d>| ~ O(h^2)
    step_sizes = [1.0e-2, 5.0e-3, 2.5e-3, 1.25e-3]
    remainders = []
    ratios = []
    for h in step_sizes:
        v_h, _ = loss_and_grad_fn(theta + h * direction)
        rem = abs(float(v_h) - float(val) - h * dir_deriv_ad)
        remainders.append(rem)
    for idx in range(len(remainders) - 1):
        ratios.append(remainders[idx] / max(remainders[idx + 1], 1e-18))

    return {
        "directional_ad": dir_deriv_ad,
        "directional_fd": dir_deriv_fd,
        "rel_error": rel_err,
        "taylor_steps": step_sizes,
        "taylor_remainders": remainders,
        "taylor_ratios": ratios,
    }


def build_loss_and_grad_fn(
    problem: LinearSuOlsonProblem,
    K: int = 6,
    m_gmres: int = 14,
    init_mode: Literal["diag", "jacobi"] = "diag",
    learn_coupling: bool = False,
    normalize_c0: bool = True,
    reg_weight: float = 1.0e-5,
    pos_barrier_weight: float = 10.0,
    pos_floor: float = 0.005,
    probes: jax.Array | None = None,
    family: Literal["chebyshev", "neumann", "spai"] = "chebyshev",
    grad_mode: GradMode = "bwd",
) -> tuple[jax.Array, int, Callable[[jax.Array], tuple[jax.Array, jax.Array]]]:
    """Construct initial parameter vector ``theta0`` and JIT-compiled ``(loss, grad)`` callable.

    Exact cost function minimized:
        J(theta) = J_traj(theta) + J_pos(theta) + J_reg(theta)
      - J_traj: mean ``m_gmres``-step Right-GMRES log-relative residual across ``probes``.
      - J_pos : softplus barrier enforcing polynomial positivity ``p_theta(lambda_q) >= pos_floor``
                on Gauss-Lobatto nodes ``lambda_q in [0, 2]`` (sharpness ``beta = 30``).
      - J_reg : ``0.5 * reg_weight * ||theta - theta0||_2^2``.

    ``grad_mode`` selects how ``dJ/dtheta`` is computed:
      - ``'fwd'``             : Forward-mode AD (``jax.jacfwd``).
      - ``'bwd'``             : Reverse-mode AD (``jax.value_and_grad``).
      - ``'discrete_adjoint'``: Hand-derived Right-GMRES discrete adjoint via ``A^T`` and ``M^{-T}``
                                (supported for ``family='chebyshev'`` with ``learn_coupling=False``).
    """
    fam = family.lower()
    if fam not in {"chebyshev", "neumann", "spai"}:
        raise ValueError(f"Unknown family '{family}'; expected 'chebyshev', 'neumann', or 'spai'.")
    gmode = grad_mode.lower()
    if gmode not in {"fwd", "bwd", "discrete_adjoint"}:
        raise ValueError(
            f"Unknown grad_mode '{grad_mode}'; expected 'fwd', 'bwd', or 'discrete_adjoint'."
        )
    if gmode == "discrete_adjoint" and (fam != "chebyshev" or learn_coupling):
        raise ValueError(
            "grad_mode='discrete_adjoint' is implemented for family='chebyshev' with learn_coupling=False."
        )

    if probes is None:
        probes = generate_probe_rhs_batch(problem)

    if init_mode == "diag":
        poly0 = jnp.zeros((K,), dtype=jnp.float64).at[0].set(1.0)
    elif init_mode == "jacobi":
        if fam == "chebyshev":
            poly0 = jacobi_polynomial_to_cheb_coeffs(K, omega=2.0 / 3.0)
            poly0 = poly0 / poly0[0]
        else:
            poly0 = jnp.array([(2.0 / 3.0) ** k for k in range(K)], dtype=jnp.float64)
    else:
        raise ValueError("init_mode must be 'diag' or 'jacobi'")

    free_poly0 = poly0[1:] if normalize_c0 else poly0
    theta_parts = [free_poly0]
    if fam == "spai":
        theta_parts.append(jnp.array([0.0, 0.0], dtype=jnp.float64))
    if learn_coupling:
        theta_parts.append(jnp.array([1.0, 1.0], dtype=jnp.float64))
    theta0 = jnp.concatenate(theta_parts)

    if fam == "chebyshev":
        angles = jnp.linspace(0.0, jnp.pi, 33)
        B_lobatto = jnp.stack([jnp.cos(k * angles) for k in range(K)], axis=1)
        eff_pos_floor = pos_floor
        eff_reg = reg_weight

        def apply_P(v: jax.Array, params: dict[str, jax.Array]) -> jax.Array:
            return apply_shifted_chebyshev_schur(v, params, problem)

    elif fam == "neumann":
        z_lob = jnp.cos(jnp.linspace(0.0, jnp.pi, 65))
        B_lobatto = jnp.stack([z_lob**k for k in range(K)], axis=1)
        eff_pos_floor = max(pos_floor, 0.05)
        eff_reg = max(reg_weight, 1.0e-4)

        def apply_P(v: jax.Array, params: dict[str, jax.Array]) -> jax.Array:
            return apply_neumann_schur(v, params, problem)

    else:  # fam == "spai"
        z_lob = jnp.cos(jnp.linspace(0.0, jnp.pi, 65))
        B_lobatto = jnp.stack([z_lob**k for k in range(K)], axis=1)
        eff_pos_floor = max(pos_floor, 0.05)
        eff_reg = max(reg_weight, 1.0e-4)
        spai_gamma_feat, spai_alpha_sq_feat = compute_spai_cell_features(problem)

        def apply_P(v: jax.Array, params: dict[str, jax.Array]) -> jax.Array:
            return apply_spai_schur(v, params, problem, spai_gamma_feat, spai_alpha_sq_feat)

    if gmode == "discrete_adjoint":
        def apply_P_basis(v: jax.Array, poly: jax.Array) -> tuple[jax.Array, jax.Array]:
            return apply_shifted_chebyshev_schur_with_basis(v, poly, problem)

        def apply_PT_grad(
            w: jax.Array, poly: jax.Array, basis_modes: jax.Array
        ) -> tuple[jax.Array, jax.Array]:
            return apply_shifted_chebyshev_schur_transpose_and_grad(w, poly, basis_modes, problem)

        @jax.jit
        def explicit_value_and_grad(theta_vec: jax.Array) -> tuple[jax.Array, jax.Array]:
            poly = (
                jnp.concatenate((jnp.array([1.0], dtype=theta_vec.dtype), theta_vec[: K - 1]))
                if normalize_c0
                else theta_vec[:K]
            )
            losses, grads_poly = jax.vmap(
                lambda b_vec: explicit_right_gmres_discrete_adjoint(
                    problem.apply_A,
                    problem.apply_AT,
                    apply_P_basis,
                    apply_PT_grad,
                    poly,
                    b_vec,
                    m=m_gmres,
                )
            )(probes)
            mean_log_loss = jnp.mean(losses)
            mean_grad_poly = jnp.mean(grads_poly, axis=0)

            reg = 0.5 * eff_reg * jnp.sum((theta_vec - theta0) ** 2)
            grad_reg = eff_reg * (theta_vec - theta0)

            if pos_barrier_weight > 0.0:
                q_vals = B_lobatto @ poly
                scaled_margin = (eff_pos_floor - q_vals) * BARRIER_SHARPNESS
                pos_pen = pos_barrier_weight * jnp.sum(
                    jax.nn.softplus(scaled_margin) / BARRIER_SHARPNESS
                )
                grad_pos_poly = -pos_barrier_weight * (
                    B_lobatto.T @ jax.nn.sigmoid(scaled_margin)
                )
            else:
                pos_pen = jnp.array(0.0, dtype=theta_vec.dtype)
                grad_pos_poly = jnp.zeros_like(poly)

            total_grad_poly = mean_grad_poly + grad_pos_poly
            grad_theta = (total_grad_poly[1:] if normalize_c0 else total_grad_poly) + grad_reg
            return mean_log_loss + reg + pos_pen, grad_theta

        return theta0, int(free_poly0.size), explicit_value_and_grad

    def batch_loss(theta_vec: jax.Array) -> jax.Array:
        params = pack_params(
            theta_vec, K, learn_coupling=learn_coupling, normalize_c0=normalize_c0, family=fam
        )

        def single_loss(b_vec: jax.Array) -> jax.Array:
            _x_m, _rel, log_loss = fixed_right_gmres(
                problem.apply_A, apply_P, params, b_vec, m=m_gmres
            )
            return log_loss

        mean_log_loss = jnp.mean(jax.vmap(single_loss)(probes))
        reg = 0.5 * eff_reg * jnp.sum((theta_vec - theta0) ** 2)
        pos_pen = jnp.array(0.0, dtype=theta_vec.dtype)
        if pos_barrier_weight > 0.0:
            if fam in {"chebyshev", "neumann"}:
                q_vals = B_lobatto @ params["poly_coeffs"]
                pos_pen = pos_barrier_weight * jnp.sum(
                    jax.nn.softplus((eff_pos_floor - q_vals) * BARRIER_SHARPNESS)
                    / BARRIER_SHARPNESS
                )
            else:
                spai_gam = params["spai_gamma"]
                g0 = 1.0 - 0.5 * spai_gam
                g1 = 1.0 + 0.5 * spai_gam
                q0 = B_lobatto @ (params["poly_coeffs"] * jnp.array([g0**k for k in range(K)]))
                q1 = B_lobatto @ (params["poly_coeffs"] * jnp.array([g1**k for k in range(K)]))
                pos_pen = pos_barrier_weight * (
                    jnp.sum(
                        jax.nn.softplus((eff_pos_floor - q0) * BARRIER_SHARPNESS)
                        / BARRIER_SHARPNESS
                    )
                    + jnp.sum(
                        jax.nn.softplus((eff_pos_floor - q1) * BARRIER_SHARPNESS)
                        / BARRIER_SHARPNESS
                    )
                )
        return mean_log_loss + reg + pos_pen

    if gmode == "bwd":
        value_and_grad_jit = jax.jit(jax.value_and_grad(batch_loss))
    else:  # gmode == "fwd"
        fwd_grad_fn = jax.jacfwd(batch_loss)
        value_and_grad_jit = jax.jit(lambda th: (batch_loss(th), fwd_grad_fn(th)))

    return theta0, int(free_poly0.size), value_and_grad_jit


def optimize_adjoint_preconditioner(
    problem: LinearSuOlsonProblem,
    K: int = 6,
    m_gmres: int = 14,
    init_mode: Literal["diag", "jacobi"] = "diag",
    learn_coupling: bool = False,
    normalize_c0: bool = True,
    reg_weight: float = 1.0e-5,
    pos_barrier_weight: float = 10.0,
    pos_floor: float = 0.005,
    max_opt_iters: int = 60,
    probes: jax.Array | None = None,
    family: Literal["chebyshev", "neumann", "spai"] = "chebyshev",
    grad_mode: GradMode = "bwd",
) -> AdjointOptimizationResult:
    """Optimize matrix-free Schur preconditioner parameters via L-BFGS-B.

    Supports three gradient methods (``grad_mode='fwd' | 'bwd' | 'discrete_adjoint'``)
    and three matrix-free preconditioner families (``family='chebyshev' | 'neumann' | 'spai'``).
    """
    fam = family.lower()
    gmode = grad_mode.lower()
    theta0, n_poly, value_and_grad_jit = build_loss_and_grad_fn(
        problem=problem,
        K=K,
        m_gmres=m_gmres,
        init_mode=init_mode,
        learn_coupling=learn_coupling,
        normalize_c0=normalize_c0,
        reg_weight=reg_weight,
        pos_barrier_weight=pos_barrier_weight,
        pos_floor=pos_floor,
        probes=probes,
        family=family,
        grad_mode=grad_mode,
    )

    # Warm up compilation outside optimizer timing
    val0, grad0 = value_and_grad_jit(theta0)
    _ = jax.block_until_ready(grad0)
    initial_loss = float(val0)

    best_val = initial_loss
    best_theta = np.asarray(theta0, dtype=np.float64).copy()
    history: list[float] = [initial_loss]
    num_evals = 0

    def scipy_obj(theta_np: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal num_evals, best_val, best_theta
        num_evals += 1
        val, grad = value_and_grad_jit(jnp.asarray(theta_np, dtype=jnp.float64))
        val_f = float(val)
        history.append(val_f)
        if val_f < best_val and np.isfinite(val_f):
            best_val = val_f
            best_theta = theta_np.copy()
        return val_f, np.asarray(jax.device_get(grad), dtype=np.float64)

    t0 = time.perf_counter()
    if theta0.size > 0:
        bound_list = [(-4.0, 4.0)] * n_poly
        if fam == "spai":
            bound_list += [(-0.8, 1.5), (-0.6, 0.6)]
        if learn_coupling:
            bound_list += [(0.5, 1.5), (0.5, 1.5)]

        res = opt.minimize(
            scipy_obj,
            best_theta,
            method="L-BFGS-B",
            bounds=bound_list,
            jac=True,
            options={"maxiter": max_opt_iters, "ftol": 1e-11, "gtol": 1e-6},
        )
        opt_converged = bool(res.success or (best_val < initial_loss - 0.1))
    else:
        opt_converged = True
    opt_time = time.perf_counter() - t0

    theta_opt = jnp.asarray(best_theta, dtype=jnp.float64)
    opt_params = pack_params(
        theta_opt, K, learn_coupling=learn_coupling, normalize_c0=normalize_c0, family=fam
    )
    tag = "" if gmode == "bwd" else f", {gmode}"
    if fam == "chebyshev":
        spec_name = f"adjoint-schur-cheb (K={K}, m={m_gmres}{tag})"
    elif fam == "neumann":
        spec_name = f"adjoint-schur-neumann (K={K}, m={m_gmres}{tag})"
    else:
        spec_name = f"adjoint-schur-spai (K={K}, m={m_gmres}{tag})"

    prec_spec = make_parameterized_schur_spec(
        spec_name,
        problem,
        opt_params,
        family=fam,
    )

    return AdjointOptimizationResult(
        params=opt_params,
        preconditioner=prec_spec,
        initial_loss=initial_loss,
        final_loss=best_val,
        optimization_time_s=opt_time,
        num_evals=num_evals,
        converged=opt_converged,
        history=tuple(history),
        grad_mode=gmode,
    )
