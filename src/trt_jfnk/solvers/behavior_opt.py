"""Solver-behavior optimization for coordinate-scaled nonlinear TRT JFNK.

Differentiates a finite-step, coordinate-scaled Right-GMRES trajectory with respect to
low-dimensional shifted-Chebyshev Schur preconditioner parameters ``theta`` on real
nonlinear Newton snapshots, leaving the converged PDE root ``F(u*) = 0`` strictly invariant.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
import scipy.optimize as opt

from trt_jfnk.discretization.diffusion import harmonic_mean

from .block_preconditioners import chebyshev_interval_coeffs
from .krylov import KrylovOptions, solve_krylov
from .scaling import ScalePolicy, build_scale_context


@dataclass(frozen=True)
class SchurStencilData:
    """Pure-JAX frozen-state Schur operator blocks at a single Newton iterate."""

    a: jax.Array
    b: jax.Array
    c: jax.Array
    d: jax.Array
    s_eff: jax.Array
    s_diag: jax.Array
    dt: float
    apply_neg_L: Callable[[jax.Array], jax.Array]

    def apply_S(self, v_e: jax.Array) -> jax.Array:
        return self.s_eff * v_e + self.dt * self.apply_neg_L(v_e)


@dataclass(frozen=True)
class NonlinearSnapshotBatch:
    """Batched nonlinear Newton snapshots on a single problem for fast ``vmap`` AD."""

    problem: Any
    dt: float
    u_batch: jax.Array
    old_batch: jax.Array
    offset_batch: jax.Array
    rhs_scaled_batch: jax.Array
    state_scale_batch: jax.Array
    residual_scale_batch: jax.Array

    @property
    def num_snapshots(self) -> int:
        return int(self.u_batch.shape[0])


@dataclass(frozen=True)
class BehaviorOptResult:
    """Learned Chebyshev-Schur parameters and offline optimization diagnostics."""

    params: dict[str, jax.Array]
    initial_loss: float
    final_loss: float
    optimization_time_s: float
    num_evals: int
    converged: bool
    min_poly_val: float


@dataclass(frozen=True)
class RightGMRESNewtonStats:
    """Solver diagnostics across a nonlinear trajectory using Right-GMRES."""

    converged: bool
    steps_completed: int
    total_steps: int
    newton_iters: int
    gmres_iters: int
    matvecs_J: int
    sweeps_S: int
    work_units: float
    wall_time_s: float
    final_state: jax.Array
    reason: str = "converged"


_COMPILED_SOLVER_CACHE: dict[tuple[int, float, int], tuple[Callable, Callable]] = {}


def _step_source_offset(problem: Any, old_state: jax.Array, dt: float, t_val: float) -> jax.Array:
    """Extract time-dependent source contribution outside JIT so SymPy/Python-if sources work."""
    return problem.residual(old_state, old_state, dt, float(t_val)) - problem.residual(
        old_state, old_state, dt, 0.0
    )


def build_jax_schur_data(problem: Any, u: jax.Array, dt: float) -> SchurStencilData:
    """Build 100% matrix-free JAX Schur blocks ``(a, b, c, d, S_diag, apply_S)``."""
    dtype = u.dtype
    n_cell = problem.size
    a, b, c, d = [
        jnp.broadcast_to(jnp.asarray(x, dtype=dtype).ravel(), (n_cell,))
        for x in problem.local_blocks(u, dt)
    ]
    d_safe = jnp.where(jnp.abs(d) < 1.0e-20, jnp.where(d >= 0, 1.0e-20, -1.0e-20), d)
    s_eff = a - (b * c) / d_safe

    if hasattr(problem, "ny") and hasattr(problem, "face_fluxes"):
        nx, ny = problem.nx, problem.ny
        _, T = problem.unpack(u)
        _, D = problem.coefficients(T)
        wx = harmonic_mean(D[:-1, :], D[1:, :]) / (problem.dx**2)
        wy = harmonic_mean(D[:, :-1], D[:, 1:]) / (problem.dy**2)

        diag_2d = jnp.zeros((nx, ny), dtype=dtype)
        diag_2d = diag_2d.at[:-1, :].add(wx).at[1:, :].add(wx)
        diag_2d = diag_2d.at[:, :-1].add(wy).at[:, 1:].add(wy)

        if getattr(problem, "case", "") == "marshak":
            w_left = 1.0 / ((2.0 + 0.5 * problem.dx / D[0, :]) * problem.dx)
            diag_2d = diag_2d.at[0, :].add(w_left)
        else:
            w_left = None

        neg_L_diag = diag_2d.ravel()

        def apply_neg_L(v_flat: jax.Array) -> jax.Array:
            e = v_flat.reshape((nx, ny))
            out = jnp.zeros_like(e)
            dfx = wx * (e[:-1, :] - e[1:, :])
            dfy = wy * (e[:, :-1] - e[:, 1:])
            out = out.at[:-1, :].add(dfx).at[1:, :].add(-dfx)
            out = out.at[:, :-1].add(dfy).at[:, 1:].add(-dfy)
            if w_left is not None:
                out = out.at[0, :].add(w_left * e[0, :])
            return out.ravel()

    elif hasattr(problem, "face_fluxes"):
        _, T = problem.unpack(u)
        _, D = problem.coefficients(T)
        w = harmonic_mean(D[:-1], D[1:]) / (problem.dx**2)
        w_left = 1.0 / ((2.0 + 0.5 * problem.dx / D[0]) * problem.dx)

        neg_L_diag = jnp.zeros((problem.nx,), dtype=dtype)
        neg_L_diag = neg_L_diag.at[0].set(w[0] + w_left)
        neg_L_diag = neg_L_diag.at[1:-1].set(w[:-1] + w[1:])
        neg_L_diag = neg_L_diag.at[-1].set(w[-1])

        def apply_neg_L(e: jax.Array) -> jax.Array:
            df = w * (e[:-1] - e[1:])
            out = jnp.zeros_like(e)
            out = out.at[:-1].add(df).at[1:].add(-df)
            out = out.at[0].add(w_left * e[0])
            return out

    elif hasattr(problem, "coefficients"):
        _, T = problem.unpack(u)
        _, D = problem.coefficients(T)
        w = harmonic_mean(D, jnp.roll(D, -1)) / (problem.dx**2)
        neg_L_diag = w + jnp.roll(w, 1)

        def apply_neg_L(e: jax.Array) -> jax.Array:
            fp = w * (e - jnp.roll(e, -1))
            return fp - jnp.roll(fp, 1)

    else:
        w_const = jnp.asarray(problem.D / (problem.dx**2), dtype=dtype)
        neg_L_diag = jnp.full((problem.nx,), 2.0 * w_const, dtype=dtype)

        def apply_neg_L(e: jax.Array) -> jax.Array:
            return w_const * (2.0 * e - jnp.roll(e, -1) - jnp.roll(e, 1))

    s_diag = jnp.maximum(s_eff + dt * neg_L_diag, 1.0e-20)
    return SchurStencilData(
        a=a,
        b=b,
        c=c,
        d=d_safe,
        s_eff=s_eff,
        s_diag=s_diag,
        dt=dt,
        apply_neg_L=apply_neg_L,
    )


def apply_scaled_chebyshev_schur(
    v_scaled: jax.Array,
    params: dict[str, jax.Array],
    schur: SchurStencilData,
    state_scale: jax.Array,
    residual_scale: jax.Array,
) -> jax.Array:
    """Apply coordinate-scaled shifted-Chebyshev Schur preconditioner ``S^{-1} M(theta)^{-1} R``."""
    n = schur.a.size
    poly = params["poly_coeffs"]
    beta_b = params.get("beta_b", jnp.array(1.0, dtype=v_scaled.dtype))
    beta_c = params.get("beta_c", jnp.array(1.0, dtype=v_scaled.dtype))

    v_phys = residual_scale * v_scaled
    r_e, r_t = v_phys[:n], v_phys[n:]
    r_s = r_e - beta_b * (schur.b / schur.d) * r_t

    t_prev = r_s / schur.s_diag
    acc = poly[0] * t_prev
    if poly.size > 1:
        t_cur = t_prev - schur.apply_S(t_prev) / schur.s_diag
        acc = acc + poly[1] * t_cur
        for k in range(2, poly.size):
            t_next = 2.0 * (t_cur - schur.apply_S(t_cur) / schur.s_diag) - t_prev
            acc = acc + poly[k] * t_next
            t_prev, t_cur = t_cur, t_next

    du_e = acc
    du_t = (r_t - beta_c * schur.c * du_e) / schur.d
    return jnp.concatenate((du_e, du_t)) / state_scale


def apply_scaled_chebyshev_schur_with_basis(
    v_scaled: jax.Array,
    poly: jax.Array,
    schur: SchurStencilData,
    state_scale: jax.Array,
    residual_scale: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Forward scaled Chebyshev-Schur action returning ``(z_scaled, T_basis_modes)``."""
    n = schur.a.size
    v_phys = residual_scale * v_scaled
    r_e, r_t = v_phys[:n], v_phys[n:]
    r_s = r_e - (schur.b / schur.d) * r_t

    t_prev = r_s / schur.s_diag
    modes = [t_prev]
    acc = poly[0] * t_prev
    if poly.size > 1:
        t_cur = t_prev - schur.apply_S(t_prev) / schur.s_diag
        modes.append(t_cur)
        acc = acc + poly[1] * t_cur
        for k in range(2, poly.size):
            t_next = 2.0 * (t_cur - schur.apply_S(t_cur) / schur.s_diag) - t_prev
            modes.append(t_next)
            acc = acc + poly[k] * t_next
            t_prev, t_cur = t_cur, t_next

    du_e = acc
    du_t = (r_t - schur.c * du_e) / schur.d
    return jnp.concatenate((du_e, du_t)) / state_scale, jnp.stack(modes, axis=0)


def apply_scaled_chebyshev_schur_transpose_and_grad(
    w_scaled: jax.Array,
    poly: jax.Array,
    basis_modes: jax.Array,
    schur: SchurStencilData,
    state_scale: jax.Array,
    residual_scale: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Exact algebraic transpose ``M_hat(theta)^{-T} w`` and parameter gradient ``<w_S, t_k>``.

    Uses symmetry ``(T_k(I - D_S^{-1} S) D_S^{-1})^T = T_k(I - D_S^{-1} S) D_S^{-1}`` with
    zero AD calls.
    """
    n = schur.a.size
    w_phys = w_scaled / state_scale
    w_e, w_t = w_phys[:n], w_phys[n:]
    w_s = w_e - (schur.c / schur.d) * w_t

    grad_poly = basis_modes @ w_s

    t_prev = w_s / schur.s_diag
    e_tilde = poly[0] * t_prev
    if poly.size > 1:
        t_cur = t_prev - schur.apply_S(t_prev) / schur.s_diag
        e_tilde = e_tilde + poly[1] * t_cur
        for k in range(2, poly.size):
            t_next = 2.0 * (t_cur - schur.apply_S(t_cur) / schur.s_diag) - t_prev
            e_tilde = e_tilde + poly[k] * t_next
            t_prev, t_cur = t_cur, t_next

    t_tilde = w_t / schur.d - (schur.b / schur.d) * e_tilde
    return residual_scale * jnp.concatenate((e_tilde, t_tilde)), grad_poly


def analytical_chebyshev_params(
    schur: SchurStencilData,
    K: int = 6,
    floor: float = 1.0e-6,
) -> dict[str, jax.Array]:
    """Analytical Gershgorin-interval Chebyshev coefficients ``[c_0, ..., c_{K-1}]``."""
    gersh_lo = float(jnp.min(schur.s_eff / schur.s_diag))
    lambda_lo = max(floor, min(gersh_lo, 1.0))
    coeffs = chebyshev_interval_coeffs(K=K, lambda_lo=lambda_lo, lambda_hi=2.0)
    return {"poly_coeffs": jnp.asarray(coeffs, dtype=schur.a.dtype)}


def jacobi_chebyshev_params(
    K: int = 6,
    omega: float = 2.0 / 3.0,
    dtype=jnp.float64,
) -> dict[str, jax.Array]:
    """Damped Jacobi smoother represented exactly in the shifted Chebyshev basis."""
    theta_nodes = (np.arange(K, dtype=np.float64) + 0.5) * np.pi / K
    lam_nodes = 1.0 - np.cos(theta_nodes)
    vals = np.zeros_like(lam_nodes)
    factor = np.ones_like(lam_nodes)
    for _ in range(K):
        vals = vals + omega * factor
        factor = factor * (1.0 - omega * lam_nodes)
    coeffs = [
        ((1.0 / K) if k == 0 else (2.0 / K)) * np.sum(vals * np.cos(k * theta_nodes))
        for k in range(K)
    ]
    return {"poly_coeffs": jnp.asarray(coeffs, dtype=dtype)}


def differentiable_right_gmres(
    apply_J: Callable[[jax.Array], jax.Array],
    apply_P: Callable[[jax.Array, dict[str, jax.Array]], jax.Array],
    params: dict[str, jax.Array],
    rhs: jax.Array,
    m: int = 10,
    norm_floor: float = 1.0e-14,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Differentiable ``m``-step Right-GMRES with singularity-safe Givens trajectory loss."""
    dtype = rhs.dtype
    beta = jnp.sqrt(jnp.vdot(rhs, rhs) + norm_floor**2)
    Q = [rhs / beta]
    Z = []
    H = jnp.zeros((m, m), dtype=dtype)
    g = jnp.zeros((m + 1,), dtype=dtype).at[0].set(beta)
    cs = jnp.zeros((m,), dtype=dtype)
    sn = jnp.zeros((m,), dtype=dtype)
    rel_res_steps = []

    for j in range(m):
        active = jnp.abs(g[j]) > norm_floor * beta
        z_j = apply_P(Q[j], params)
        w = apply_J(z_j)
        Z.append(z_j)

        h_col = jnp.zeros((m + 1,), dtype=dtype)
        for i in range(j + 1):
            q_i = Q[i]
            h1 = jnp.vdot(q_i, w)
            w = w - h1 * q_i
            h2 = jnp.vdot(q_i, w)
            w = w - h2 * q_i
            h_col = h_col.at[i].set(h1 + h2)

        w_norm = jnp.sqrt(jnp.vdot(w, w) + (norm_floor * beta) ** 2)
        non_breakdown = jnp.logical_and(active, w_norm > 10.0 * norm_floor * beta)
        safe_norm = jnp.where(non_breakdown, w_norm, 1.0)
        q_next = jnp.where(non_breakdown, w / safe_norm, jnp.zeros_like(rhs))
        h_sub = jnp.where(non_breakdown, w_norm, 0.0)
        h_col = h_col.at[j + 1].set(h_sub)
        Q.append(q_next)

        for i in range(j):
            c_i, s_i = cs[i], sn[i]
            top = c_i * h_col[i] + s_i * h_col[i + 1]
            bot = -s_i * h_col[i] + c_i * h_col[i + 1]
            h_col = h_col.at[i].set(top).at[i + 1].set(bot)

        h_jj, h_j1 = h_col[j], h_col[j + 1]
        denom = jnp.sqrt(h_jj * h_jj + h_j1 * h_j1 + (norm_floor * beta) ** 2)
        c_new = jnp.where(active, h_jj / denom, 1.0)
        s_new = jnp.where(active, h_j1 / denom, 0.0)

        h_col = h_col.at[j].set(jnp.where(active, c_new * h_jj + s_new * h_j1, 1.0))
        H = H.at[:, j].set(h_col[:m])
        cs = cs.at[j].set(c_new)
        sn = sn.at[j].set(s_new)

        g_j = g[j]
        g = g.at[j].set(c_new * g_j).at[j + 1].set(-s_new * g_j)
        rel_res_steps.append(jnp.abs(g[j + 1]) / beta)

    rel_hist = jnp.stack(rel_res_steps)
    weights = jnp.arange(1, m + 1, dtype=dtype)
    weights = weights / jnp.sum(weights)
    traj_loss = jnp.sum(weights * jnp.log(rel_hist + 1.0e-15))

    diag_H = jnp.diag(H)
    safe_diag = jnp.where(
        jnp.abs(diag_H) < 1.0e-14,
        jnp.where(diag_H >= 0, 1.0e-14, -1.0e-14),
        diag_H,
    )
    R_safe = H.at[jnp.arange(m), jnp.arange(m)].set(safe_diag)
    y = jax.scipy.linalg.solve_triangular(R_safe, g[:m], lower=False)
    dy_m = sum(y[j] * Z[j] for j in range(m))
    return dy_m, rel_hist, traj_loss


def pack_cheb_params(
    theta: jax.Array,
    K: int,
    learn_coupling: bool = False,
) -> dict[str, jax.Array]:
    """Map flat optimization vector ``theta`` to Chebyshev-Schur parameter dict (``c_0 = 1``)."""
    poly = jnp.concatenate((jnp.array([1.0], dtype=theta.dtype), theta[: K - 1]))
    out: dict[str, jax.Array] = {"poly_coeffs": poly}
    if learn_coupling:
        out["beta_b"] = theta[K - 1]
        out["beta_c"] = theta[K]
    return out


def explicit_dc_discrete_adjoint(
    apply_J: Callable[[jax.Array], jax.Array],
    apply_JT: Callable[[jax.Array], jax.Array],
    poly: jax.Array,
    schur: SchurStencilData,
    state_scale: jax.Array,
    residual_scale: jax.Array,
    rhs: jax.Array,
    m: int = 6,
    norm_floor_sq: float = 1.0e-30,
) -> tuple[jax.Array, jax.Array]:
    """Hand-derived Discrete Adjoint of ``m``-step Defect Correction (zero ``jax.grad``).

    Forward: ``x_{j+1} = x_j + M_hat(theta)^{-1} (b - J_hat x_j)``.
    Adjoint: ``lambda_j = (I - J_hat^T M_hat(theta)^{-T}) lambda_{j+1}``.
    """
    beta_sq = jnp.vdot(rhs, rhs)
    x_cur = jnp.zeros_like(rhs)
    basis_hist = []

    for j in range(m):
        r_j = rhs if j == 0 else (rhs - apply_J(x_cur))
        z_j, t_modes_j = apply_scaled_chebyshev_schur_with_basis(
            r_j, poly, schur, state_scale, residual_scale
        )
        basis_hist.append(t_modes_j)
        x_cur = x_cur + z_j

    r_m = rhs - apply_J(x_cur)
    res_sq = jnp.vdot(r_m, r_m)
    loss = 0.5 * jnp.log((res_sq + norm_floor_sq) / (beta_sq + norm_floor_sq))

    lam = -apply_JT(r_m) / (res_sq + norm_floor_sq)
    grad_poly = jnp.zeros_like(poly)
    for j in range(m - 1, -1, -1):
        mt_lam, d_poly = apply_scaled_chebyshev_schur_transpose_and_grad(
            lam, poly, basis_hist[j], schur, state_scale, residual_scale
        )
        grad_poly = grad_poly + d_poly
        if j > 0:
            lam = lam - apply_JT(mt_lam)

    return loss, grad_poly


def explicit_gmres_discrete_adjoint(
    apply_J: Callable[[jax.Array], jax.Array],
    apply_JT: Callable[[jax.Array], jax.Array],
    poly: jax.Array,
    schur: SchurStencilData,
    state_scale: jax.Array,
    residual_scale: jax.Array,
    rhs: jax.Array,
    m: int = 8,
    norm_floor_sq: float = 1.0e-30,
) -> tuple[jax.Array, jax.Array]:
    """Hand-derived Discrete Adjoint of ``m``-step Right-GMRES via Envelope Theorem (zero ``jax.grad``).

    Uses GMRES least-squares optimality ``(J_hat Z_m)^T r_m = 0 => dL / dy* = 0`` to bypass
    differentiating the QR solve completely, pulling ``-J_hat^T r_m`` backward through the
    transposed 2-pass MGS recurrence using explicit ``J_hat^T`` and ``M_hat(theta)^{-T}``.
    """
    dtype = rhs.dtype
    beta_sq = jnp.vdot(rhs, rhs)
    beta = jnp.sqrt(beta_sq + norm_floor_sq)
    Q = [rhs / beta]
    Z = []
    T_modes = []
    W1 = []
    W2 = []
    H1 = jnp.zeros((m, m), dtype=dtype)
    H2 = jnp.zeros((m, m), dtype=dtype)
    H = jnp.zeros((m + 1, m), dtype=dtype)
    w_tildes = []
    etas = []
    non_bds = []

    for j in range(m):
        z_j, t_modes_j = apply_scaled_chebyshev_schur_with_basis(
            Q[j], poly, schur, state_scale, residual_scale
        )
        w = apply_J(z_j)
        Z.append(z_j)
        T_modes.append(t_modes_j)

        w1_j = []
        for i in range(j + 1):
            w1_j.append(w)
            h1_ij = jnp.vdot(Q[i], w)
            w = w - h1_ij * Q[i]
            H1 = H1.at[i, j].set(h1_ij)
        W1.append(w1_j)

        w2_j = []
        for i in range(j + 1):
            w2_j.append(w)
            h2_ij = jnp.vdot(Q[i], w)
            w = w - h2_ij * Q[i]
            H2 = H2.at[i, j].set(h2_ij)
            H = H.at[i, j].set(H1[i, j] + h2_ij)
        W2.append(w2_j)

        w_sq = jnp.vdot(w, w)
        eta_j = jnp.sqrt(w_sq + norm_floor_sq)
        nb = eta_j > 1.0e-13 * beta
        safe_eta = jnp.where(nb, eta_j, 1.0)
        q_next = jnp.where(nb, w / safe_eta, jnp.zeros_like(rhs))
        H = H.at[j + 1, j].set(jnp.where(nb, eta_j, 0.0))
        Q.append(q_next)
        w_tildes.append(w)
        etas.append(eta_j)
        non_bds.append(nb)

    Q_qr, R_qr = jnp.linalg.qr(H, mode="reduced")
    diag_R = jnp.diag(R_qr)
    safe_diag = jnp.where(
        jnp.abs(diag_R) < 1.0e-14, jnp.where(diag_R >= 0, 1.0e-14, -1.0e-14), diag_R
    )
    R_safe = R_qr.at[jnp.arange(m), jnp.arange(m)].set(safe_diag)
    e1 = jnp.zeros((m + 1,), dtype=dtype).at[0].set(beta)
    y_star = jax.scipy.linalg.solve_triangular(R_safe, Q_qr.T @ e1, lower=False)

    x_m = sum(y_star[j] * Z[j] for j in range(m))
    r_m = rhs - apply_J(x_m)
    res_sq = jnp.vdot(r_m, r_m)
    loss = 0.5 * jnp.log((res_sq + norm_floor_sq) / (beta_sq + norm_floor_sq))

    # Explicit reverse discrete adjoint march (Envelope theorem => bar_y_star == 0)
    xi = -apply_JT(r_m) / (res_sq + norm_floor_sq)
    bar_z = [y_star[j] * xi for j in range(m)]
    bar_q = [jnp.zeros_like(rhs) for _ in range(m + 1)]
    grad_poly = jnp.zeros_like(poly)

    for j in range(m - 1, -1, -1):
        if j < m - 1:
            bq_next = bar_q[j + 1]
            wt = w_tildes[j]
            nb = non_bds[j]
            safe_eta = jnp.where(nb, etas[j], 1.0)
            bw = jnp.where(
                nb,
                (bq_next - (jnp.vdot(wt, bq_next) / (safe_eta * safe_eta)) * wt) / safe_eta,
                jnp.zeros_like(rhs),
            )
            for i in range(j, -1, -1):
                alpha2 = jnp.vdot(Q[i], bw)
                bar_q[i] = bar_q[i] - H2[i, j] * bw - alpha2 * W2[j][i]
                bw = bw - alpha2 * Q[i]
            for i in range(j, -1, -1):
                alpha1 = jnp.vdot(Q[i], bw)
                bar_q[i] = bar_q[i] - H1[i, j] * bw - alpha1 * W1[j][i]
                bw = bw - alpha1 * Q[i]
            bar_z[j] = bar_z[j] + apply_JT(bw)

        mt_bz, d_poly = apply_scaled_chebyshev_schur_transpose_and_grad(
            bar_z[j], poly, T_modes[j], schur, state_scale, residual_scale
        )
        grad_poly = grad_poly + d_poly
        bar_q[j] = bar_q[j] + mt_bz

    return loss, grad_poly


def _get_compiled_right_gmres_kernels(problem: Any, dt: float, restart: int):
    """Compile once per ``(id(problem), dt, restart)`` and share across all preconditioner modes."""
    key = (id(problem), float(dt), int(restart))
    if key in _COMPILED_SOLVER_CACHE:
        return _COMPILED_SOLVER_CACHE[key]

    n_cell = problem.size
    n_total = 2 * n_cell

    @jax.jit
    def arnoldi_cycle(
        y_cur,
        dy_init,
        old_state,
        offset_step,
        state_scale,
        residual_scale,
        poly_coeffs,
        beta_b,
        beta_c,
        mode_code,
        krylov_rtol,
        newton_atol,
    ):
        """mode_code: 0 = none, 1 = local-block, 2 = polynomial/Chebyshev Schur."""
        dtype = y_cur.dtype
        u_phys = state_scale * y_cur

        def scaled_res(y):
            res_phys = problem.residual(state_scale * y, old_state, dt, 0.0) + offset_step
            return res_phys / residual_scale

        r_hat, jvp_fn = jax.linearize(scaled_res, y_cur)
        b0_norm = jnp.linalg.norm(r_hat)
        tol = jnp.maximum(krylov_rtol * b0_norm, newton_atol)

        rhs = -r_hat - jvp_fn(dy_init)
        r_cyc_norm = jnp.linalg.norm(rhs)

        schur = build_jax_schur_data(problem, u_phys, dt)
        params_d = {"poly_coeffs": poly_coeffs, "beta_b": beta_b, "beta_c": beta_c}

        def p_none(v_sc):
            return v_sc

        def p_local_block(v_sc):
            vp = residual_scale * v_sc
            rx, ry = vp[:n_cell], vp[n_cell:]
            det = schur.a * schur.d - schur.b * schur.c
            det = jnp.where(jnp.abs(det) < 1e-20, 1e-20, det)
            du_e = (schur.d * rx - schur.b * ry) / det
            du_t = (-schur.c * rx + schur.a * ry) / det
            return jnp.concatenate((du_e, du_t)) / state_scale

        def p_schur(v_sc):
            return apply_scaled_chebyshev_schur(v_sc, params_d, schur, state_scale, residual_scale)

        def apply_P(v_sc):
            return jax.lax.switch(mode_code, [p_none, p_local_block, p_schur], v_sc)

        Q = jnp.zeros((restart + 1, n_total), dtype=dtype)
        Z = jnp.zeros((restart, n_total), dtype=dtype)
        H = jnp.zeros((restart + 1, restart), dtype=dtype)
        Q = Q.at[0].set(jnp.where(r_cyc_norm > 0.0, rhs / jnp.maximum(r_cyc_norm, 1e-30), 0.0))
        g = jnp.zeros((restart + 1,), dtype=dtype).at[0].set(r_cyc_norm)
        cs = jnp.zeros((restart,), dtype=dtype)
        sn = jnp.zeros((restart,), dtype=dtype)
        rows = jnp.arange(restart + 1)

        def cond_fn(carry):
            j, st = carry
            return jnp.logical_and(j < restart, jnp.logical_not(st[6]))

        def body_fn(carry):
            j, (Q_c, Z_c, H_c, g_c, cs_c, sn_c, _conv, _it) = carry
            q_j = Q_c[j]
            z_j = apply_P(q_j)
            w = jvp_fn(z_j)
            Z_c = Z_c.at[j].set(z_j)

            mask = (rows <= j).astype(dtype)
            h1 = (Q_c @ w) * mask
            w = w - h1 @ Q_c
            h2 = (Q_c @ w) * mask
            w = w - h2 @ Q_c
            h_col = (h1 + h2).at[j + 1].set(jnp.linalg.norm(w))
            h_next = h_col[j + 1]
            Q_c = Q_c.at[j + 1].set(jnp.where(h_next > 1e-30, w / jnp.maximum(h_next, 1e-30), 0.0))

            def rot_body(i, hc):
                ci, si = cs_c[i], sn_c[i]
                top = ci * hc[i] + si * hc[i + 1]
                bot = -si * hc[i] + ci * hc[i + 1]
                return hc.at[i].set(top).at[i + 1].set(bot)

            h_col = jax.lax.fori_loop(0, j, rot_body, h_col)
            h_jj, h_j1 = h_col[j], h_col[j + 1]
            denom = jnp.sqrt(h_jj * h_jj + h_j1 * h_j1 + 1e-60)
            cn, sn_new = h_jj / denom, h_j1 / denom
            h_col = h_col.at[j].set(cn * h_jj + sn_new * h_j1).at[j + 1].set(0.0)

            gj = g_c[j]
            g_c = g_c.at[j].set(cn * gj).at[j + 1].set(-sn_new * gj)
            cs_c = cs_c.at[j].set(cn)
            sn_c = sn_c.at[j].set(sn_new)
            H_c = H_c.at[:, j].set(h_col)
            return j + 1, (Q_c, Z_c, H_c, g_c, cs_c, sn_c, jnp.abs(g_c[j + 1]) <= tol, j + 1)

        init_st = (Q, Z, H, g, cs, sn, r_cyc_norm <= tol, 0)
        _, (_Qf, Zf, Hf, gf, _csf, _snf, conv_f, it_f) = jax.lax.while_loop(
            cond_fn, body_fn, (0, init_st)
        )
        active_m = jnp.arange(restart) < it_f
        R_safe = jnp.where(
            jnp.outer(active_m, active_m), Hf[:restart, :restart], jnp.eye(restart, dtype=dtype)
        )
        y_sol = jax.scipy.linalg.solve_triangular(
            R_safe, jnp.where(active_m, gf[:restart], 0.0), lower=False
        )
        return y_sol @ Zf, conv_f, it_f, b0_norm

    @jax.jit
    def eval_scaled_res_norm(y, old_state, offset_step, state_scale, residual_scale):
        u_cand = state_scale * y
        ok = problem.admissible(u_cand)
        r = (problem.residual(u_cand, old_state, dt, 0.0) + offset_step) / residual_scale
        return jnp.linalg.norm(r), ok

    _COMPILED_SOLVER_CACHE[key] = (arnoldi_cycle, eval_scaled_res_norm)
    return arnoldi_cycle, eval_scaled_res_norm


def collect_nonlinear_snapshots(
    problem: Any,
    dt: float,
    scale_policy: ScalePolicy,
    num_steps: int = 3,
    snapshots_per_step: int = 2,
    K_warmup: int = 6,
) -> NonlinearSnapshotBatch:
    """Advance a short nonlinear run and batch genuine scaled Newton snapshots for ``vmap`` AD."""
    state = problem.initial()
    dtype = state.dtype
    n_cell = problem.size
    arnoldi_cycle, eval_scaled_res_norm = _get_compiled_right_gmres_kernels(problem, dt, restart=25)
    jac_poly = jacobi_chebyshev_params(K=K_warmup, dtype=dtype)["poly_coeffs"]
    one = jnp.array(1.0, dtype=dtype)

    u_list, old_list, off_list, rhs_list, ss_list, rs_list = [], [], [], [], [], []

    for step in range(num_steps):
        t_val = float((step + 1) * dt)
        old_state = state
        offset_step = _step_source_offset(problem, old_state, dt, t_val)
        ctx = build_scale_context(old_state, n_cell, scale_policy)
        y_cur = ctx.to_scaled_state(old_state)

        for _k in range(snapshots_per_step):
            u_phys = ctx.to_physical_state(y_cur)
            r_phys = problem.residual(u_phys, old_state, dt, 0.0) + offset_step
            r_hat = r_phys / ctx.residual_scale
            r_norm = float(jnp.linalg.norm(r_hat))
            if r_norm <= 1.0e-11:
                break

            u_list.append(u_phys)
            old_list.append(old_state)
            off_list.append(offset_step)
            rhs_list.append(-r_hat / r_norm)
            ss_list.append(ctx.state_scale)
            rs_list.append(ctx.residual_scale)

            dy_step, _conv, _it, _ = arnoldi_cycle(
                y_cur,
                jnp.zeros_like(y_cur),
                old_state,
                offset_step,
                ctx.state_scale,
                ctx.residual_scale,
                jac_poly,
                one,
                one,
                jnp.int32(2),
                1.0e-6,
                1.0e-11,
            )
            for bt in range(10):
                alpha = 0.5**bt
                cand_y = y_cur + alpha * dy_step
                cn_jax, ok_jax = eval_scaled_res_norm(
                    cand_y, old_state, offset_step, ctx.state_scale, ctx.residual_scale
                )
                if bool(jax.device_get(ok_jax)) and float(jax.device_get(cn_jax)) < r_norm:
                    y_cur = cand_y
                    break
            else:
                break

        state = ctx.to_physical_state(y_cur)

    return NonlinearSnapshotBatch(
        problem=problem,
        dt=dt,
        u_batch=jnp.stack(u_list, axis=0),
        old_batch=jnp.stack(old_list, axis=0),
        offset_batch=jnp.stack(off_list, axis=0),
        rhs_scaled_batch=jnp.stack(rhs_list, axis=0),
        state_scale_batch=jnp.stack(ss_list, axis=0),
        residual_scale_batch=jnp.stack(rs_list, axis=0),
    )


def _build_state_mode_directions(n_cell: int, dtype) -> jax.Array:
    """Smooth multiscale dimensionless state error modes ``delta_y = (dE_hat, dT_hat)``."""
    s_grid = jnp.linspace(0.0, 1.0, n_cell, dtype=dtype)
    modes = [
        jnp.concatenate((jnp.cos(2.0 * jnp.pi * s_grid), 0.5 * jnp.cos(2.0 * jnp.pi * s_grid))),
        jnp.concatenate((jnp.sin(4.0 * jnp.pi * s_grid), 0.5 * jnp.sin(4.0 * jnp.pi * s_grid))),
        jnp.concatenate(
            (
                jnp.exp(-0.5 * ((s_grid - 0.30) / 0.12) ** 2),
                0.5 * jnp.exp(-0.5 * ((s_grid - 0.30) / 0.12) ** 2),
            )
        ),
    ]
    mat = jnp.stack(modes, axis=0)
    return mat / jnp.maximum(jnp.linalg.norm(mat, axis=1, keepdims=True), 1.0e-15)


def optimize_chebyshev_behavior(
    batch: NonlinearSnapshotBatch,
    K: int = 6,
    m_gmres: int = 8,
    learn_coupling: bool = False,
    init_mode: str = "jacobi",
    num_extra_probes: int = 3,
    reg_weight: float = 1.0e-5,
    pos_barrier_weight: float = 50.0,
    pos_floor: float = 0.002,
    max_opt_iters: int = 50,
    grad_mode: str = "bwd",
) -> BehaviorOptResult:
    """Optimize Chebyshev-Schur weights ``theta`` via Forward AD (``fwd``) or Reverse AD (``bwd``)."""
    gmode = grad_mode.lower()
    if gmode not in ("fwd", "bwd"):
        raise ValueError(f"Unknown grad_mode '{grad_mode}'; expected 'fwd' or 'bwd'.")

    dtype = batch.u_batch.dtype
    problem = batch.problem
    dt = batch.dt
    n_cell = problem.size

    if init_mode == "jacobi":
        jac0 = jacobi_chebyshev_params(K=K, dtype=dtype)["poly_coeffs"]
        poly_init = (jac0 / jac0[0])[1:]
    else:
        poly_init = jnp.zeros((K - 1,), dtype=dtype)

    theta_parts = [poly_init]
    if learn_coupling:
        theta_parts.append(jnp.array([1.0, 1.0], dtype=dtype))
    theta0 = jnp.concatenate(theta_parts)

    angles = jnp.linspace(0.0, jnp.pi, 129, dtype=dtype)
    B_lobatto = jnp.stack([jnp.cos(k * angles) for k in range(K)], axis=1)
    dy_modes = _build_state_mode_directions(n_cell, dtype)[: max(0, num_extra_probes)]

    def single_snapshot_loss(u_s, old_s, off_s, rhs_s, ss_s, rs_s, params):
        y_s = u_s / ss_s

        def scaled_res(y):
            return (problem.residual(ss_s * y, old_s, dt, 0.0) + off_s) / rs_s

        _, jvp_fn = jax.linearize(scaled_res, y_s)
        schur = build_jax_schur_data(problem, u_s, dt)

        # Combine actual scaled Newton RHS with manifold-consistent Jacobian images J_hat(dy_mode)
        if dy_modes.shape[0] > 0:
            j_modes = jax.vmap(jvp_fn)(dy_modes)
            j_modes = j_modes / jnp.maximum(jnp.linalg.norm(j_modes, axis=1, keepdims=True), 1.0e-15)
            probes_s = jnp.concatenate((rhs_s[None, :], j_modes), axis=0)
        else:
            probes_s = rhs_s[None, :]

        def apply_P(v, p):
            return apply_scaled_chebyshev_schur(v, p, schur, ss_s, rs_s)

        losses = jax.vmap(
            lambda b: differentiable_right_gmres(jvp_fn, apply_P, params, b, m=m_gmres)[2]
        )(probes_s)
        return jnp.mean(losses)

    def total_loss(theta_vec: jax.Array) -> jax.Array:
        params = pack_cheb_params(theta_vec, K=K, learn_coupling=learn_coupling)
        snap_losses = jax.vmap(
            lambda u_s, old_s, off_s, rhs_s, ss_s, rs_s: single_snapshot_loss(
                u_s, old_s, off_s, rhs_s, ss_s, rs_s, params
            )
        )(
            batch.u_batch,
            batch.old_batch,
            batch.offset_batch,
            batch.rhs_scaled_batch,
            batch.state_scale_batch,
            batch.residual_scale_batch,
        )
        mean_traj_loss = jnp.mean(snap_losses)
        reg = 0.5 * reg_weight * jnp.sum((theta_vec - theta0) ** 2)
        q_vals = B_lobatto @ params["poly_coeffs"]
        pos_pen = pos_barrier_weight * jnp.sum(
            jax.nn.softplus((pos_floor - q_vals) * 80.0) / 80.0
        )
        return mean_traj_loss + reg + pos_pen

    if gmode == "bwd":
        vg_jit = jax.jit(jax.value_and_grad(total_loss))
    else:
        fwd_grad_fn = jax.jacfwd(total_loss)
        vg_jit = jax.jit(lambda th: (total_loss(th), fwd_grad_fn(th)))
    val0, g0 = vg_jit(theta0)
    _ = jax.block_until_ready(g0)
    initial_loss = float(val0)

    best_val = initial_loss
    best_theta = np.asarray(jax.device_get(theta0), dtype=np.float64).copy()
    num_evals = 0

    def scipy_obj(theta_np: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal num_evals, best_val, best_theta
        num_evals += 1
        val, grad = vg_jit(jnp.asarray(theta_np, dtype=dtype))
        val_f = float(val)
        if np.isfinite(val_f) and val_f < best_val:
            best_val = val_f
            best_theta = theta_np.copy()
        return val_f, np.asarray(jax.device_get(grad), dtype=np.float64)

    bounds = [(-4.0, 4.0)] * (K - 1)
    if learn_coupling:
        bounds += [(0.5, 1.5), (0.5, 1.5)]

    t0 = time.perf_counter()
    res = opt.minimize(
        scipy_obj,
        best_theta,
        method="L-BFGS-B",
        bounds=bounds,
        jac=True,
        options={"maxiter": max_opt_iters, "ftol": 1e-11, "gtol": 1e-6},
    )
    opt_time = time.perf_counter() - t0

    opt_params = pack_cheb_params(
        jnp.asarray(best_theta, dtype=dtype), K=K, learn_coupling=learn_coupling
    )
    lam_dense = np.linspace(0.0, 2.0, 4001)
    min_q = float(
        np.min(np.polynomial.chebyshev.chebval(1.0 - lam_dense, np.asarray(opt_params["poly_coeffs"])))
    )

    return BehaviorOptResult(
        params=opt_params,
        initial_loss=initial_loss,
        final_loss=best_val,
        optimization_time_s=opt_time,
        num_evals=num_evals,
        converged=bool(res.success or best_val < initial_loss - 0.05),
        min_poly_val=min_q,
    )


def optimize_chebyshev_discrete_adjoint(
    batch: NonlinearSnapshotBatch,
    K: int = 10,
    m_steps: int = 7,
    adjoint_kind: str = "gmres",
    init_mode: str = "jacobi",
    num_extra_probes: int = 3,
    reg_weight: float = 1.0e-5,
    pos_barrier_weight: float = 50.0,
    pos_floor: float = 0.002,
    max_opt_iters: int = 50,
) -> BehaviorOptResult:
    """Optimize Chebyshev-Schur weights via hand-derived Discrete Adjoint (zero ``jax.grad``).

    Args:
        adjoint_kind:
            - ``'gmres'``: Explicit Discrete Adjoint of ``m_steps`` Right-GMRES via Envelope
              Theorem + transposed MGS + ``J_hat^T`` and ``M_hat(theta)^{-T}`` (``c_0 = 1`` fixed).
            - ``'dc'``: Explicit Discrete Adjoint of ``m_steps`` stationary Defect Correction
              ``lambda_j = (I - J_hat^T M_hat^{-T}) lambda_{j+1}`` (all ``K`` coeffs free during
              optimization so ``|1 - lam * q(lam)| < 1``, then normalized to ``c_0 = 1``).
    """
    kind = adjoint_kind.lower()
    if kind not in ("gmres", "dc"):
        raise ValueError(f"Unknown adjoint_kind '{adjoint_kind}'; expected 'gmres' or 'dc'.")

    dtype = batch.u_batch.dtype
    problem = batch.problem
    dt = batch.dt
    n_cell = problem.size
    free_c0 = kind == "dc"

    if free_c0:
        # Defect correction requires |1 - lam * q(lam)| < 1; damped Jacobi is strictly contractive
        theta0 = jacobi_chebyshev_params(K=K, omega=2.0 / 3.0, dtype=dtype)["poly_coeffs"]
    else:
        if init_mode == "jacobi":
            jac0 = jacobi_chebyshev_params(K=K, dtype=dtype)["poly_coeffs"]
            theta0 = (jac0 / jac0[0])[1:]
        else:
            theta0 = jnp.zeros((K - 1,), dtype=dtype)

    angles = jnp.linspace(0.0, jnp.pi, 129, dtype=dtype)
    B_lobatto = jnp.stack([jnp.cos(k * angles) for k in range(K)], axis=1)
    dy_modes = _build_state_mode_directions(n_cell, dtype)[: max(0, num_extra_probes)]

    def single_snapshot_vg(u_s, old_s, off_s, rhs_s, ss_s, rs_s, poly):
        y_s = u_s / ss_s

        def scaled_res(y):
            return (problem.residual(ss_s * y, old_s, dt, 0.0) + off_s) / rs_s

        _, jvp_fn = jax.linearize(scaled_res, y_s)
        jt_raw = jax.linear_transpose(jvp_fn, y_s)
        apply_JT = lambda w: jt_raw(w)[0]
        schur = build_jax_schur_data(problem, u_s, dt)

        if dy_modes.shape[0] > 0:
            j_modes = jax.vmap(jvp_fn)(dy_modes)
            j_modes = j_modes / jnp.maximum(jnp.linalg.norm(j_modes, axis=1, keepdims=True), 1.0e-15)
            probes_s = jnp.concatenate((rhs_s[None, :], j_modes), axis=0)
        else:
            probes_s = rhs_s[None, :]

        if kind == "gmres":
            losses, grads = jax.vmap(
                lambda b: explicit_gmres_discrete_adjoint(
                    jvp_fn, apply_JT, poly, schur, ss_s, rs_s, b, m=m_steps
                )
            )(probes_s)
        else:
            losses, grads = jax.vmap(
                lambda b: explicit_dc_discrete_adjoint(
                    jvp_fn, apply_JT, poly, schur, ss_s, rs_s, b, m=m_steps
                )
            )(probes_s)
        return jnp.mean(losses), jnp.mean(grads, axis=0)

    @jax.jit
    def total_vg_explicit(theta_vec: jax.Array) -> tuple[jax.Array, jax.Array]:
        poly = (
            theta_vec
            if free_c0
            else jnp.concatenate((jnp.array([1.0], dtype=dtype), theta_vec))
        )
        snap_losses, snap_grads = jax.vmap(
            lambda u_s, old_s, off_s, rhs_s, ss_s, rs_s: single_snapshot_vg(
                u_s, old_s, off_s, rhs_s, ss_s, rs_s, poly
            )
        )(
            batch.u_batch,
            batch.old_batch,
            batch.offset_batch,
            batch.rhs_scaled_batch,
            batch.state_scale_batch,
            batch.residual_scale_batch,
        )
        mean_loss = jnp.mean(snap_losses)
        mean_grad_poly = jnp.mean(snap_grads, axis=0)

        reg = 0.5 * reg_weight * jnp.sum((theta_vec - theta0) ** 2)
        grad_reg = reg_weight * (theta_vec - theta0)

        q_vals = B_lobatto @ poly
        pos_pen = pos_barrier_weight * jnp.sum(
            jax.nn.softplus((pos_floor - q_vals) * 80.0) / 80.0
        )
        grad_pos_poly = -pos_barrier_weight * (
            B_lobatto.T @ jax.nn.sigmoid((pos_floor - q_vals) * 80.0)
        )

        total_grad_poly = mean_grad_poly + grad_pos_poly
        grad_theta = (total_grad_poly if free_c0 else total_grad_poly[1:]) + grad_reg
        return mean_loss + reg + pos_pen, grad_theta

    val0, g0 = total_vg_explicit(theta0)
    _ = jax.block_until_ready(g0)
    initial_loss = float(val0)

    best_val = initial_loss
    best_theta = np.asarray(jax.device_get(theta0), dtype=np.float64).copy()
    num_evals = 0

    def scipy_obj(theta_np: np.ndarray) -> tuple[float, np.ndarray]:
        nonlocal num_evals, best_val, best_theta
        num_evals += 1
        val, grad = total_vg_explicit(jnp.asarray(theta_np, dtype=dtype))
        val_f = float(val)
        if np.isfinite(val_f) and val_f < best_val:
            best_val = val_f
            best_theta = theta_np.copy()
        return val_f, np.asarray(jax.device_get(grad), dtype=np.float64)

    bounds = [(0.05, 4.0)] + [(-4.0, 4.0)] * (K - 1) if free_c0 else [(-4.0, 4.0)] * (K - 1)

    t0 = time.perf_counter()
    res = opt.minimize(
        scipy_obj,
        best_theta,
        method="L-BFGS-B",
        bounds=bounds,
        jac=True,
        options={"maxiter": max_opt_iters, "ftol": 1e-11, "gtol": 1e-6},
    )
    opt_time = time.perf_counter() - t0

    best_theta_jax = jnp.asarray(best_theta, dtype=dtype)
    if free_c0:
        raw_poly = best_theta_jax / best_theta_jax[0]
        opt_params: dict[str, jax.Array] = {"poly_coeffs": raw_poly}
    else:
        opt_params = pack_cheb_params(best_theta_jax, K=K, learn_coupling=False)

    lam_dense = np.linspace(0.0, 2.0, 4001)
    min_q = float(
        np.min(np.polynomial.chebyshev.chebval(1.0 - lam_dense, np.asarray(opt_params["poly_coeffs"])))
    )

    return BehaviorOptResult(
        params=opt_params,
        initial_loss=initial_loss,
        final_loss=best_val,
        optimization_time_s=opt_time,
        num_evals=num_evals,
        converged=bool(res.success or best_val < initial_loss - 0.05),
        min_poly_val=min_q,
    )


def calibrate_marginal_sweep_cost(
    problem: Any,
    dt: float,
    scale_policy: ScalePolicy,
    K_probe: int = 6,
    repeats: int = 300,
) -> float:
    """Measure true sequential device marginal cost of one inner Schur sweep ``apply_S``."""
    u0 = problem.initial()
    off0 = _step_source_offset(problem, u0, dt, dt)
    ctx = build_scale_context(u0, problem.size, scale_policy)
    y0 = ctx.to_scaled_state(u0)

    def scaled_res(y):
        return (problem.residual(ctx.to_physical_state(y), u0, dt, 0.0) + off0) / ctx.residual_scale

    _, jvp_fn = jax.linearize(scaled_res, y0)
    schur = build_jax_schur_data(problem, u0, dt)
    p1_params = {"poly_coeffs": jnp.array([1.0], dtype=u0.dtype)}
    pK_params = jacobi_chebyshev_params(K=K_probe, dtype=u0.dtype)

    def make_seq_timer(step_fn):
        @jax.jit
        def run_seq(v0):
            def body(_, acc):
                return step_fn(v0 + 1.0e-30 * acc)

            return jax.lax.fori_loop(0, repeats, body, v0)

        _ = jax.block_until_ready(run_seq(y0))
        samples = []
        for _ in range(5):
            t0 = time.perf_counter()
            _ = jax.block_until_ready(run_seq(y0))
            samples.append((time.perf_counter() - t0) / repeats)
        return float(np.median(samples))

    t_J = make_seq_timer(jvp_fn)
    t_JP1 = make_seq_timer(
        lambda v: jvp_fn(
            apply_scaled_chebyshev_schur(v, p1_params, schur, ctx.state_scale, ctx.residual_scale)
        )
    )
    t_JPK = make_seq_timer(
        lambda v: jvp_fn(
            apply_scaled_chebyshev_schur(v, pK_params, schur, ctx.state_scale, ctx.residual_scale)
        )
    )
    marginal = (t_JPK - t_JP1) / (float(K_probe - 1) * max(t_J, 1.0e-12))
    return float(np.clip(marginal, 0.05, 1.0))


def run_nonlinear_right_gmres_trajectory(
    problem: Any,
    steps: int,
    dt: float,
    scale_policy: ScalePolicy,
    prec_mode: str = "behavior-cheb",
    learned_params: dict[str, jax.Array] | None = None,
    K: int = 6,
    newton_rtol: float = 1.0e-8,
    newton_atol: float = 1.0e-10,
    newton_max_iters: int = 25,
    krylov_rtol: float = 1.0e-8,
    krylov_restart: int = 30,
    krylov_max_iters: int = 150,
    sweep_cost_weight: float = 0.25,
) -> RightGMRESNewtonStats:
    """Solve a multi-step nonlinear TRT trajectory using shared compiled JAX Right-GMRES JFNK."""
    state = problem.initial()
    dtype = state.dtype
    n_cell = problem.size
    restart = min(krylov_restart, krylov_max_iters)
    max_cycles = max(1, math.ceil(krylov_max_iters / restart))

    mode = prec_mode.lower()
    if mode in ("none", "local-block", "diag-schur", "splu-schur"):
        sweeps_per_iter = 0
    elif mode in ("jacobi-schur", "cheb-schur", "behavior-cheb"):
        sweeps_per_iter = max(0, K - 1)
    else:
        raise ValueError(f"Unknown prec_mode '{prec_mode}'")

    # Pad polynomial coefficients to fixed length K so all Schur modes share one XLA trace!
    poly_len = max(1, K)
    jac_poly = jacobi_chebyshev_params(K=poly_len, dtype=dtype)["poly_coeffs"]
    diag_poly = jnp.zeros((poly_len,), dtype=dtype).at[0].set(1.0)

    cheb_poly_jit = None
    if mode == "cheb-schur":
        theta_nodes = (jnp.arange(poly_len, dtype=dtype) + 0.5) * jnp.pi / poly_len
        cos_mat = jnp.stack(
            [
                ((1.0 / poly_len) if k == 0 else (2.0 / poly_len)) * jnp.cos(k * theta_nodes)
                for k in range(poly_len)
            ],
            axis=0,
        )
        lam_nodes = jnp.maximum(1.0 - jnp.cos(theta_nodes), 1.0e-12)

        @jax.jit
        def cheb_poly_jit(u_in):
            sc = build_jax_schur_data(problem, u_in, dt)
            lo = jnp.clip(jnp.min(sc.s_eff / sc.s_diag), 1.0e-6, 1.0)
            c_mid = 0.5 * (2.0 + lo)
            hw = 0.5 * (2.0 - lo)
            arg = (c_mid - lam_nodes) / hw
            arg0 = c_mid / hw
            t0, t1 = jnp.ones_like(arg), arg
            s0, s1 = jnp.ones((), dtype=dtype), arg0
            for _ in range(2, poly_len + 1):
                t0, t1 = t1, 2.0 * arg * t1 - t0
                s0, s1 = s1, 2.0 * arg0 * s1 - s0
            rk = (t0 if poly_len == 0 else t1) / (s0 if poly_len == 0 else s1)
            q_vals = (1.0 - rk) / lam_nodes
            return cos_mat @ q_vals

        _ = jax.block_until_ready(cheb_poly_jit(state))

    if mode != "splu-schur":
        arnoldi_cycle, eval_scaled_res_norm = _get_compiled_right_gmres_kernels(problem, dt, restart)
        mode_code = jnp.int32(0 if mode == "none" else (1 if mode == "local-block" else 2))
        ctx0 = build_scale_context(state, n_cell, scale_policy)
        y0 = ctx0.to_scaled_state(state)
        z0 = jnp.zeros_like(state)
        _ = jax.block_until_ready(
            arnoldi_cycle(
                y0,
                z0,
                state,
                z0,
                ctx0.state_scale,
                ctx0.residual_scale,
                diag_poly,
                jnp.array(1.0, dtype=dtype),
                jnp.array(1.0, dtype=dtype),
                mode_code,
                krylov_rtol,
                newton_atol,
            )[0]
        )
        _ = jax.block_until_ready(
            eval_scaled_res_norm(y0, state, z0, ctx0.state_scale, ctx0.residual_scale)[0]
        )

    total_newton = 0
    total_gmres = 0
    total_matvecs = 0
    steps_done = 0
    reason = "converged"

    t_start = time.perf_counter()
    for step in range(steps):
        t_val = float((step + 1) * dt)
        old_state = state
        ctx = build_scale_context(old_state, n_cell, scale_policy)
        y_cur = ctx.to_scaled_state(old_state)

        if mode == "splu-schur":
            def scaled_res_host(y):
                return ctx.to_scaled_residual(
                    problem.residual(ctx.to_physical_state(y), old_state, dt, t_val)
                )

            r0 = scaled_res_host(y_cur)
            init_norm = float(jnp.linalg.norm(r0))
            offset_step = None
        else:
            offset_step = _step_source_offset(problem, old_state, dt, t_val)
            init_norm_jax, _ = eval_scaled_res_norm(
                y_cur, old_state, offset_step, ctx.state_scale, ctx.residual_scale
            )
            init_norm = float(jax.device_get(init_norm_jax))

        threshold = newton_atol + newton_rtol * init_norm
        cur_norm = init_norm
        step_converged = False

        for k_newt in range(newton_max_iters + 1):
            if not math.isfinite(cur_norm):
                reason = "non-finite residual"
                break
            if cur_norm <= threshold:
                step_converged = True
                break
            if k_newt == newton_max_iters:
                reason = "max Newton iterations reached"
                break

            u_phys = ctx.to_physical_state(y_cur)
            if mode == "splu-schur":
                r_hat, jvp_fn = jax.linearize(scaled_res_host, y_cur)
                prec_fn = problem.preconditioner(dt, kind="schur")(u_phys, ctx)
                composed = lambda v: jvp_fn(prec_fn(v))
                lin = solve_krylov(
                    composed,
                    -r_hat,
                    KrylovOptions(
                        backend="scipy",
                        method="gmres",
                        rtol=krylov_rtol,
                        atol=newton_atol,
                        restart=restart,
                        max_iterations=krylov_max_iters,
                    ),
                )
                dy_total = prec_fn(lin.solution)
                gmres_k = lin.iterations
                matvecs_k = lin.iterations + 1
                krylov_ok = lin.converged
            else:
                if mode == "diag-schur":
                    poly_c = diag_poly
                    bb = bc_w = jnp.array(1.0, dtype=dtype)
                elif mode == "jacobi-schur":
                    poly_c = jac_poly
                    bb = bc_w = jnp.array(1.0, dtype=dtype)
                elif mode == "cheb-schur":
                    assert cheb_poly_jit is not None
                    poly_c = cheb_poly_jit(u_phys)
                    bb = bc_w = jnp.array(1.0, dtype=dtype)
                elif mode == "behavior-cheb":
                    assert learned_params is not None
                    raw_p = learned_params["poly_coeffs"]
                    if raw_p.size < poly_len:
                        poly_c = jnp.pad(raw_p, (0, poly_len - raw_p.size))
                    else:
                        poly_c = raw_p[:poly_len]
                    bb = learned_params.get("beta_b", jnp.array(1.0, dtype=dtype))
                    bc_w = learned_params.get("beta_c", jnp.array(1.0, dtype=dtype))
                else:
                    poly_c = diag_poly
                    bb = bc_w = jnp.array(1.0, dtype=dtype)

                dy_total = jnp.zeros_like(y_cur)
                gmres_k = 0
                matvecs_k = 0
                krylov_ok = False
                for _cyc in range(max_cycles):
                    dy_cyc, conv_jax, it_jax, _ = arnoldi_cycle(
                        y_cur,
                        dy_total,
                        old_state,
                        offset_step,
                        ctx.state_scale,
                        ctx.residual_scale,
                        poly_c,
                        bb,
                        bc_w,
                        mode_code,
                        krylov_rtol,
                        newton_atol,
                    )
                    dy_total = dy_total + dy_cyc
                    it_i = int(jax.device_get(it_jax))
                    gmres_k += it_i
                    matvecs_k += it_i + 1
                    if bool(jax.device_get(conv_jax)):
                        krylov_ok = True
                        break
                    if gmres_k >= krylov_max_iters:
                        break

            total_newton += 1
            total_gmres += gmres_k
            total_matvecs += matvecs_k

            if not krylov_ok:
                reason = f"Right-GMRES stalled at step {step + 1} (iters={gmres_k})"
                break

            accepted = False
            for bt in range(15):
                alpha = 0.5**bt
                cand_y = y_cur + alpha * dy_total
                if mode == "splu-schur":
                    cand_u = ctx.to_physical_state(cand_y)
                    ok = bool(jax.device_get(problem.admissible(cand_u)))
                    cand_norm = float(jnp.linalg.norm(scaled_res_host(cand_y))) if ok else float("inf")
                else:
                    cn_jax, ok_jax = eval_scaled_res_norm(
                        cand_y, old_state, offset_step, ctx.state_scale, ctx.residual_scale
                    )
                    ok = bool(jax.device_get(ok_jax))
                    cand_norm = float(jax.device_get(cn_jax)) if ok else float("inf")

                if ok and math.isfinite(cand_norm) and cand_norm <= (1.0 - 1.0e-4 * alpha) * cur_norm:
                    y_cur = cand_y
                    cur_norm = cand_norm
                    accepted = True
                    break

            if not accepted:
                reason = f"line search failed at step {step + 1}"
                break

        state = jax.block_until_ready(ctx.to_physical_state(y_cur))
        if not step_converged:
            break
        steps_done += 1

    elapsed_s = time.perf_counter() - t_start
    total_sweeps = total_gmres * sweeps_per_iter
    work_units = float(total_matvecs) + sweep_cost_weight * float(total_sweeps)

    return RightGMRESNewtonStats(
        converged=(steps_done == steps),
        steps_completed=steps_done,
        total_steps=steps,
        newton_iters=total_newton,
        gmres_iters=total_gmres,
        matvecs_J=total_matvecs,
        sweeps_S=total_sweeps,
        work_units=work_units,
        wall_time_s=elapsed_s,
        final_state=state,
        reason=reason,
    )
