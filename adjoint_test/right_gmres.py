"""Differentiable Right-Preconditioned GMRES and runtime evaluation wrappers.

Why Right-Preconditioning?
--------------------------
Left-GMRES solves ``M^{-1} A x = M^{-1} b`` and minimizes ``||M^{-1}(b - A x)||``.
Differentiating ``||M(theta)^{-1} r||`` lets an optimizer cheat by driving
``||M|| -> inf``. Right-GMRES solves ``A M(theta)^{-1} y = b``, ``x = M(theta)^{-1} y``,
and minimizes the true unpreconditioned physical residual ``||b - A x|| / ||b||``,
eliminating any scaling loophole.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres as scipy_gmres

from trt_jfnk.solvers.krylov import KrylovOptions, solve_krylov


@dataclass(frozen=True)
class GMRESBenchmarkResult:
    """True solver convergence, total work, and wall-clock diagnostics."""

    converged: bool
    iterations: int
    rel_residual: float
    wall_time_ms: float
    matvecs_A: int
    inner_sweeps_S: int
    total_work_units: float
    solution: jax.Array


def fixed_right_gmres(
    apply_A: Callable[[jax.Array], jax.Array],
    apply_P: Callable[[jax.Array, Any], jax.Array],
    params: Any,
    rhs: jax.Array,
    m: int = 8,
    norm_floor_sq: float = 1.0e-30,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Run ``m`` steps of differentiable Right-GMRES (used by Forward and Reverse AD).

    Solves the ``m``-step right-preconditioned least-squares problem:
        y* = argmin_y ||b - A Z_m y||_2,   x_m = Z_m y*,   r_m = b - A x_m,
    where ``z_j = M(theta)^{-1} q_j`` and ``{q_0, ..., q_m}`` is the 2-pass MGS Arnoldi basis.

    Returns:
        (x_m, rel_res, log_loss) where:
            rel_res  = sqrt((||r_m||_2^2 + eps_sq) / (||b||_2^2 + eps_sq))
            log_loss = 0.5 * log((||r_m||_2^2 + eps_sq) / (||b||_2^2 + eps_sq))
    """
    dtype = rhs.dtype
    beta_sq = jnp.vdot(rhs, rhs)
    beta = jnp.sqrt(beta_sq + norm_floor_sq)
    Q = [rhs / beta]
    Z = []
    H = jnp.zeros((m + 1, m), dtype=dtype)

    for j in range(m):
        z_j = apply_P(Q[j], params)
        w = apply_A(z_j)
        Z.append(z_j)

        # Twice-reorthogonalized Modified Gram-Schmidt for Krylov & AD stability
        for i in range(j + 1):
            q_i = Q[i]
            h1 = jnp.vdot(q_i, w)
            w = w - h1 * q_i
            h2 = jnp.vdot(q_i, w)
            w = w - h2 * q_i
            H = H.at[i, j].set(h1 + h2)

        w_sq = jnp.vdot(w, w)
        eta_j = jnp.sqrt(w_sq + norm_floor_sq)
        nb = eta_j > 1.0e-13 * beta
        safe_eta = jnp.where(nb, eta_j, 1.0)
        q_next = jnp.where(nb, w / safe_eta, jnp.zeros_like(rhs))
        H = H.at[j + 1, j].set(jnp.where(nb, eta_j, 0.0))
        Q.append(q_next)

    Q_qr, R_qr = jnp.linalg.qr(H, mode="reduced")
    # Small diagonal safeguard in case exact Krylov convergence occurred before step m
    diag_R = jnp.diag(R_qr)
    safe_diag = jnp.where(jnp.abs(diag_R) < 1.0e-15, jnp.where(diag_R >= 0, 1.0e-15, -1.0e-15), diag_R)
    R_safe = R_qr.at[jnp.arange(m), jnp.arange(m)].set(safe_diag)

    e1 = jnp.zeros((m + 1,), dtype=dtype).at[0].set(beta)
    y = jax.scipy.linalg.solve_triangular(R_safe, Q_qr.T @ e1, lower=False)

    x_m = jnp.zeros_like(rhs)
    for j in range(m):
        x_m = x_m + y[j] * Z[j]

    r_m = rhs - apply_A(x_m)
    res_sq = jnp.vdot(r_m, r_m)
    rel_res = jnp.sqrt((res_sq + norm_floor_sq) / (beta_sq + norm_floor_sq))
    log_loss = 0.5 * jnp.log((res_sq + norm_floor_sq) / (beta_sq + norm_floor_sq))
    return x_m, rel_res, log_loss


def explicit_right_gmres_discrete_adjoint(
    apply_A: Callable[[jax.Array], jax.Array],
    apply_AT: Callable[[jax.Array], jax.Array],
    apply_P_with_basis: Callable[[jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    apply_PT_and_grad: Callable[[jax.Array, jax.Array, jax.Array], tuple[jax.Array, jax.Array]],
    poly: jax.Array,
    rhs: jax.Array,
    m: int = 8,
    norm_floor_sq: float = 1.0e-30,
) -> tuple[jax.Array, jax.Array]:
    """Explicit hand-derived Discrete Adjoint of ``m``-step Right-GMRES (zero Krylov AD).

    Differentiates ``log_loss = 0.5 * log((||r_m||_2^2 + eps_sq) / (||b||_2^2 + eps_sq))``
    with respect to polynomial weights ``poly = [c_0, ..., c_{K-1}]``:
      1. Terminal seed: ``xi = d(log_loss)/dx_m = -A^T r_m / (||r_m||_2^2 + eps_sq)``.
      2. Envelope Theorem: ``y* = argmin_y ||b - A Z_m y||_2`` implies ``(A Z_m)^T r_m = 0``,
         so ``d(log_loss)/dy* = 0`` and no adjoint pass through the QR solve is needed.
      3. Backward Arnoldi march (``j = m - 1 ... 0``): pulls ``bar_q_{j+1}`` backward through
         normalization, 2-pass transposed MGS, ``A^T``, and ``M(theta)^{-T}``, accumulating
         ``d(log_loss)/dc_k = sum_{j=0}^{m-1} <w_S^(j), t_k^(j)>``.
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
        z_j, t_modes_j = apply_P_with_basis(Q[j], poly)
        w = apply_A(z_j)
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
        jnp.abs(diag_R) < 1.0e-15, jnp.where(diag_R >= 0, 1.0e-15, -1.0e-15), diag_R
    )
    R_safe = R_qr.at[jnp.arange(m), jnp.arange(m)].set(safe_diag)
    e1 = jnp.zeros((m + 1,), dtype=dtype).at[0].set(beta)
    y_star = jax.scipy.linalg.solve_triangular(R_safe, Q_qr.T @ e1, lower=False)

    x_m = jnp.zeros_like(rhs)
    for j in range(m):
        x_m = x_m + y_star[j] * Z[j]

    r_m = rhs - apply_A(x_m)
    res_sq = jnp.vdot(r_m, r_m)
    log_loss = 0.5 * jnp.log((res_sq + norm_floor_sq) / (beta_sq + norm_floor_sq))

    xi = -apply_AT(r_m) / (res_sq + norm_floor_sq)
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
            bar_z[j] = bar_z[j] + apply_AT(bw)

        mt_bz, d_poly = apply_PT_and_grad(bar_z[j], poly, T_modes[j])
        grad_poly = grad_poly + d_poly
        bar_q[j] = bar_q[j] + mt_bz

    return log_loss, grad_poly


def solve_right_gmres_scipy(
    apply_A: Callable[[jax.Array], jax.Array],
    apply_P_fixed: Callable[[jax.Array], jax.Array] | None,
    rhs: jax.Array,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    restart: int = 50,
    maxiter: int = 500,
    inner_sweeps_per_iter: int = 0,
    sweep_cost_weight: float = 0.45,
    use_repo_krylov: bool = False,
    is_jittable: bool = True,
) -> GMRESBenchmarkResult:
    """Evaluate Right-Preconditioned GMRES with true iteration count and wall time.

    Warms up JIT-compiled operator and preconditioner before timing.
    """
    rhs_np = np.array(jax.device_get(rhs), copy=True, order="C")
    n = rhs_np.size
    zero_probe = jnp.zeros_like(rhs)

    # Warm up XLA compilation outside solver timing
    _ = jax.block_until_ready(apply_A(zero_probe))
    if apply_P_fixed is not None:
        _ = jax.block_until_ready(apply_P_fixed(zero_probe))

    if use_repo_krylov and apply_P_fixed is not None:
        composed = jax.jit(lambda v: apply_A(apply_P_fixed(v))) if is_jittable else (lambda v: apply_A(apply_P_fixed(v)))
        _ = jax.block_until_ready(composed(zero_probe))
        options = KrylovOptions(
            backend="scipy",
            method="gmres",
            rtol=rtol,
            atol=atol,
            restart=restart,
            max_iterations=maxiter,
        )
        t0 = time.perf_counter()
        res = solve_krylov(composed, rhs, options, preconditioner=None)
        sol = jax.block_until_ready(apply_P_fixed(res.solution))
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        true_r = apply_A(sol) - rhs
        rel_res = float(jnp.linalg.norm(true_r) / jnp.linalg.norm(rhs))
        iters = res.iterations
        converged = res.converged
    else:
        if apply_P_fixed is not None:
            composed = jax.jit(lambda v: apply_A(apply_P_fixed(v))) if is_jittable else (lambda v: apply_A(apply_P_fixed(v)))
            _ = jax.block_until_ready(composed(zero_probe))

            def matvec(v_np):
                out = composed(jnp.asarray(v_np, dtype=rhs.dtype))
                return np.array(jax.device_get(out), copy=True, order="C")
        else:
            def matvec(v_np):
                out = apply_A(jnp.asarray(v_np, dtype=rhs.dtype))
                return np.array(jax.device_get(out), copy=True, order="C")

        linop = LinearOperator((n, n), matvec=matvec, dtype=rhs_np.dtype)
        iters = 0

        def count_cb(_residual):
            nonlocal iters
            iters += 1

        t0 = time.perf_counter()
        y_sol, info = scipy_gmres(
            linop,
            rhs_np,
            rtol=rtol,
            atol=atol,
            restart=restart,
            maxiter=maxiter,
            callback=count_cb,
            callback_type="legacy",
        )
        y_jax = jnp.asarray(y_sol, dtype=rhs.dtype)
        sol = apply_P_fixed(y_jax) if apply_P_fixed is not None else y_jax
        sol = jax.block_until_ready(sol)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        true_r = apply_A(sol) - rhs
        rel_res = float(jnp.linalg.norm(true_r) / jnp.linalg.norm(rhs))
        converged = bool(info == 0 and rel_res <= max(rtol * 1.1, atol / float(jnp.linalg.norm(rhs))))

    # Work Accounting:
    # Each outer GMRES step performs 1 A-matvec (cost 1.0 WU) + inner_sweeps scalar S-applies
    matvecs_A = iters + 1
    inner_sweeps = iters * inner_sweeps_per_iter
    total_work = float(matvecs_A) * 1.0 + float(inner_sweeps) * sweep_cost_weight

    return GMRESBenchmarkResult(
        converged=converged,
        iterations=iters,
        rel_residual=rel_res,
        wall_time_ms=elapsed_ms,
        matvecs_A=matvecs_A,
        inner_sweeps_S=inner_sweeps,
        total_work_units=total_work,
        solution=sol,
    )


def solve_right_gmres_jax(
    apply_A: Callable[[jax.Array], jax.Array],
    apply_P_fixed: Callable[[jax.Array], jax.Array] | None,
    rhs: jax.Array,
    rtol: float = 1.0e-8,
    atol: float = 0.0,
    restart: int = 50,
    max_restarts: int = 10,
    inner_sweeps_per_iter: int = 0,
    sweep_cost_weight: float = 0.45,
    stabilize_fast_timing: bool = False,
) -> GMRESBenchmarkResult:
    """Pure-JAX restarted Right-GMRES eliminating SciPy host-copy overhead per iteration."""
    n = rhs.size
    dtype = rhs.dtype
    b_norm = float(jnp.linalg.norm(rhs))
    tol = max(atol, rtol * b_norm)
    P_apply = (lambda v: v) if apply_P_fixed is None else apply_P_fixed

    @jax.jit
    def arnoldi_cycle(x_init):
        r0 = rhs - apply_A(x_init)
        beta = jnp.linalg.norm(r0)
        Q = jnp.zeros((restart + 1, n), dtype=dtype)
        Z = jnp.zeros((restart, n), dtype=dtype)
        H = jnp.zeros((restart + 1, restart), dtype=dtype)
        Q = Q.at[0].set(jnp.where(beta > 0.0, r0 / jnp.maximum(beta, 1e-30), 0.0))

        # Givens state: rotated rhs g, cosines cs, sines sn
        g = jnp.zeros((restart + 1,), dtype=dtype).at[0].set(beta)
        cs = jnp.zeros((restart,), dtype=dtype)
        sn = jnp.zeros((restart,), dtype=dtype)
        rows = jnp.arange(restart + 1)

        def step_body(j, carry):
            Q_c, Z_c, H_c, g_c, cs_c, sn_c, _stopped_c, _it_done = carry
            q_j = Q_c[j]
            z_j = P_apply(q_j)
            w = apply_A(z_j)
            Z_c = Z_c.at[j].set(z_j)

            # Vectorized two-pass MGS orthogonalization against active Q rows
            mask = (rows <= j).astype(dtype)
            h1 = (Q_c @ w) * mask
            w = w - h1 @ Q_c
            h2 = (Q_c @ w) * mask
            w = w - h2 @ Q_c
            h_col = h1 + h2
            h_next = jnp.linalg.norm(w)
            h_col = h_col.at[j + 1].set(h_next)
            q_next = jnp.where(h_next > 1e-30, w / jnp.maximum(h_next, 1e-30), 0.0)
            Q_c = Q_c.at[j + 1].set(q_next)

            # Apply previous Givens rotations to h_col
            def apply_givens(i, hc):
                c_i = cs_c[i]
                s_i = sn_c[i]
                tmp = c_i * hc[i] + s_i * hc[i + 1]
                hc = hc.at[i + 1].set(-s_i * hc[i] + c_i * hc[i + 1])
                hc = hc.at[i].set(tmp)
                return hc

            h_col = jax.lax.fori_loop(0, j, apply_givens, h_col)
            h_jj = h_col[j]
            h_j1 = h_col[j + 1]
            denom = jnp.sqrt(h_jj * h_jj + h_j1 * h_j1 + 1e-60)
            c_new = h_jj / denom
            s_new = h_j1 / denom
            h_col = h_col.at[j].set(c_new * h_jj + s_new * h_j1)
            h_col = h_col.at[j + 1].set(0.0)

            g_j = g_c[j]
            g_c = g_c.at[j].set(c_new * g_j)
            g_c = g_c.at[j + 1].set(-s_new * g_j)

            cs_c = cs_c.at[j].set(c_new)
            sn_c = sn_c.at[j].set(s_new)
            H_c = H_c.at[:, j].set(h_col)

            res_k = jnp.abs(g_c[j + 1])
            return (Q_c, Z_c, H_c, g_c, cs_c, sn_c, res_k <= tol, j + 1)

        def cond_fn(carry):
            j, state = carry
            return jnp.logical_and(j < restart, jnp.logical_not(state[6]))

        def while_body(carry):
            j, state = carry
            return j + 1, step_body(j, state)

        init_state = (Q, Z, H, g, cs, sn, beta <= tol, 0)
        _, final_state = jax.lax.while_loop(cond_fn, while_body, (0, init_state))
        _Q, Z_f, H_f, g_f, _cs, _sn, conv_f, it_f = final_state

        # Upper triangular back-substitution for active rows 0..it_f-1
        R_mat = H_f[:restart, :restart]
        mask_active = jnp.arange(restart) < it_f
        R_safe = jnp.where(
            jnp.outer(mask_active, mask_active),
            R_mat,
            jnp.eye(restart, dtype=dtype),
        )
        g_rhs = jnp.where(mask_active, g_f[:restart], 0.0)
        y = jax.scipy.linalg.solve_triangular(R_safe, g_rhs, lower=False)
        x_new = x_init + y @ Z_f
        return x_new, conv_f, it_f

    def run_once():
        x_cur = jnp.zeros_like(rhs)
        tot = 0
        restarts_used = 0
        conv = False
        t0 = time.perf_counter()
        for _ in range(max_restarts):
            restarts_used += 1
            x_cur, conv_jax, it_jax = arnoldi_cycle(x_cur)
            conv_b = bool(jax.device_get(conv_jax))
            tot += int(jax.device_get(it_jax))
            if conv_b:
                conv = True
                break
        x_cur = jax.block_until_ready(x_cur)
        return x_cur, conv, tot, restarts_used, (time.perf_counter() - t0) * 1000.0

    # Warmup compile before timing
    _ = jax.block_until_ready(arnoldi_cycle(jnp.zeros_like(rhs))[0])
    x, converged, total_iters, restarts_used, elapsed_ms = run_once()
    if stabilize_fast_timing and elapsed_ms < 250.0:
        for _ in range(2):
            x_r, c_r, it_r, rs_r, ms_r = run_once()
            if ms_r < elapsed_ms:
                x, converged, total_iters, restarts_used, elapsed_ms = x_r, c_r, it_r, rs_r, ms_r

    rel_res = float(jnp.linalg.norm(apply_A(x) - rhs)) / max(b_norm, 1e-30)
    matvecs_A = total_iters + restarts_used
    inner_sweeps = total_iters * inner_sweeps_per_iter
    total_work = float(matvecs_A) + float(inner_sweeps) * sweep_cost_weight

    return GMRESBenchmarkResult(
        converged=converged and (rel_res <= max(rtol * 1.1, atol / max(b_norm, 1e-30))),
        iterations=total_iters,
        rel_residual=rel_res,
        wall_time_ms=elapsed_ms,
        matvecs_A=matvecs_A,
        inner_sweeps_S=inner_sweeps,
        total_work_units=total_work,
        solution=x,
    )
