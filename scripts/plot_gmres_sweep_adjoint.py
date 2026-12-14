#!/usr/bin/env python3
"""Generate clean diagnostic figures for Right-GMRES preconditioner optimization.

Produces two uncluttered figures in ``adjoint_test/figures/`` (all legends ``loc='best'``):
  1. ``marshak_sweeps_and_adjoint.png``:
     (a) Inner Chebyshev diffusion sweeps t_k(x) (k = 0, 1, 4, 9).
     (b) Spatial radiation residual |r_{E,m}(x)| after m = 10 Right-GMRES steps.
  2. ``spectral_and_gmres_trajectory.png``:
     (a) Polynomial damping factor |1 - lambda p_theta(lambda)| with Schur eigenvalues.
     (b) Outer Right-GMRES convergence comparing baselines against Forward AD,
         Backward AD, and Explicit Discrete Adjoint.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("JAX_PLATFORMS", "cpu")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import jax
import jax.numpy as jnp
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy.optimize as opt

jax.config.update("jax_enable_x64", True)

from trt_jfnk.benchmarks.nonequilibrium_marshak import (
    NonequilibriumMarshakConfig,
    NonequilibriumMarshakProblem1D,
)
from trt_jfnk.solvers.behavior_opt import (
    analytical_chebyshev_params,
    build_jax_schur_data,
    jacobi_chebyshev_params,
)
from trt_jfnk.solvers.scaling import ScalePolicy, build_scale_context


def make_marshak_kernels(prob: NonequilibriumMarshakProblem1D, dt: float):
    res_fn = jax.jit(lambda u_v, old_v: prob.residual(u_v, old_v, dt, 0.0))
    jac_fn = jax.jit(jax.jacfwd(lambda u_v, old_v: prob.residual(u_v, old_v, dt, 0.0), argnums=0))
    return res_fn, jac_fn


def build_numpy_snapshot(
    prob: NonequilibriumMarshakProblem1D,
    u_np: np.ndarray,
    old_np: np.ndarray,
    dt: float,
    policy: ScalePolicy,
    res_fn,
    jac_fn,
) -> dict:
    """Extract scaled Jacobian J_hat and Schur complement S_mat on a 1D Marshak state."""
    nx = prob.nx
    u_j = jnp.asarray(u_np, dtype=jnp.float64)
    old_j = jnp.asarray(old_np, dtype=jnp.float64)

    ctx = build_scale_context(old_j, nx, policy)
    ss = np.asarray(ctx.state_scale, dtype=np.float64)
    rs = np.asarray(ctx.residual_scale, dtype=np.float64)

    f_raw = np.asarray(res_fn(u_j, old_j), dtype=np.float64)
    rhs_hat = -(f_raw / rs)
    rhs_hat = rhs_hat / max(float(np.linalg.norm(rhs_hat)), 1.0e-30)

    J_phys = np.asarray(jac_fn(u_j, old_j), dtype=np.float64)
    J_hat = (J_phys / rs[:, None]) * ss[None, :]

    schur_j = build_jax_schur_data(prob, u_j, dt)
    eye_n = jnp.eye(nx, dtype=jnp.float64)
    S_mat = np.asarray(jax.vmap(schur_j.apply_S, in_axes=1, out_axes=1)(eye_n), dtype=np.float64)

    return {
        "u": u_np.copy(),
        "ss": ss,
        "rs": rs,
        "rhs": rhs_hat,
        "J_hat": J_hat,
        "a": np.asarray(schur_j.a),
        "b": np.asarray(schur_j.b),
        "c": np.asarray(schur_j.c),
        "d": np.asarray(schur_j.d),
        "s_diag": np.asarray(schur_j.s_diag),
        "S_mat": S_mat,
        "schur_jax": schur_j,
    }


def advance_marshak_newton(prob: NonequilibriumMarshakProblem1D, dt: float, steps: int, res_fn, jac_fn):
    """Advance nonlinear Marshak equations with exact Newton solves, recording step snapshots."""
    u = np.asarray(prob.initial(), dtype=np.float64)
    snapshots = []
    for step in range(steps):
        old = u.copy()
        if step >= 1:
            snapshots.append((u.copy(), old.copy()))
        for _ in range(15):
            f_v = np.asarray(res_fn(u, old))
            if np.linalg.norm(f_v) < 1.0e-11 * max(1.0, np.linalg.norm(u)):
                break
            J_v = np.asarray(jac_fn(u, old))
            du = np.linalg.solve(J_v, -f_v)
            alpha = 1.0
            while alpha > 1.0e-4 and np.min(u + alpha * du) <= 1.0e-10:
                alpha *= 0.5
            u = u + alpha * du
    return snapshots


def build_probes_np(snap: dict, num_extra: int = 2) -> list[np.ndarray]:
    """Combine actual scaled Newton RHS with smooth Jacobian image probes J_hat @ dy."""
    nx = snap["a"].size
    grid = (np.arange(nx, dtype=np.float64) + 0.5) / nx
    s1 = np.sin(np.pi * grid)
    s2 = np.sin(2.0 * np.pi * grid)
    raw_modes = [
        np.concatenate((s1, np.zeros_like(grid))),
        np.concatenate((s2, 0.5 * s2)),
    ][:num_extra]
    probes = [snap["rhs"]]
    for dm in raw_modes:
        jm = snap["J_hat"] @ (dm / max(float(np.linalg.norm(dm)), 1.0e-15))
        probes.append(jm / max(float(np.linalg.norm(jm)), 1.0e-15))
    return probes


def apply_cheb_schur_with_basis_np(v_scaled: np.ndarray, poly: np.ndarray, snap: dict):
    """Apply scaled shifted-Chebyshev Schur preconditioner and return (z_scaled, T_modes)."""
    nx = snap["a"].size
    v_phys = snap["rs"] * v_scaled
    r_e, r_t = v_phys[:nx], v_phys[nx:]
    r_s = r_e - (snap["b"] / snap["d"]) * r_t
    s_diag = snap["s_diag"]
    S_mat = snap["S_mat"]

    t_prev = r_s / s_diag
    modes = [t_prev]
    acc = poly[0] * t_prev
    if poly.size > 1:
        t_cur = t_prev - (S_mat @ t_prev) / s_diag
        modes.append(t_cur)
        acc = acc + poly[1] * t_cur
        for k in range(2, poly.size):
            t_next = 2.0 * (t_cur - (S_mat @ t_cur) / s_diag) - t_prev
            modes.append(t_next)
            acc = acc + poly[k] * t_next
            t_prev, t_cur = t_cur, t_next

    du_e = acc
    du_t = (r_t - snap["c"] * du_e) / snap["d"]
    return np.concatenate((du_e, du_t)) / snap["ss"], np.stack(modes, axis=0)


def apply_cheb_schur_transpose_and_grad_np(
    w_scaled: np.ndarray, poly: np.ndarray, basis_modes: np.ndarray, snap: dict
):
    """Exact algebraic transpose M_hat(theta)^{-T} w and parameter gradient <w_S, t_k>."""
    nx = snap["a"].size
    w_phys = w_scaled / snap["ss"]
    w_e, w_t = w_phys[:nx], w_phys[nx:]
    w_s = w_e - (snap["c"] / snap["d"]) * w_t
    grad_poly = basis_modes @ w_s

    s_diag = snap["s_diag"]
    S_mat = snap["S_mat"]
    t_prev = w_s / s_diag
    e_tilde = poly[0] * t_prev
    if poly.size > 1:
        t_cur = t_prev - (S_mat.T @ t_prev) / s_diag
        e_tilde = e_tilde + poly[1] * t_cur
        for k in range(2, poly.size):
            t_next = 2.0 * (t_cur - (S_mat.T @ t_cur) / s_diag) - t_prev
            e_tilde = e_tilde + poly[k] * t_next
            t_prev, t_cur = t_cur, t_next

    t_tilde = w_t / snap["d"] - (snap["b"] / snap["d"]) * e_tilde
    return snap["rs"] * np.concatenate((e_tilde, t_tilde)), grad_poly


def explicit_gmres_discrete_adjoint_np(
    snap: dict, poly: np.ndarray, rhs: np.ndarray, m: int = 10, return_residual: bool = False
):
    """Hand-derived Right-GMRES Discrete Adjoint via Envelope Theorem (zero AD)."""
    J_hat = snap["J_hat"]
    norm_floor_sq = 1.0e-30
    beta_sq = float(np.dot(rhs, rhs))
    beta = np.sqrt(beta_sq + norm_floor_sq)

    Q = [rhs / beta]
    Z, T_modes, W1, W2, w_tildes, etas, non_bds = [], [], [], [], [], [], []
    H1 = np.zeros((m, m), dtype=np.float64)
    H2 = np.zeros((m, m), dtype=np.float64)
    H = np.zeros((m + 1, m), dtype=np.float64)

    for j in range(m):
        z_j, t_modes_j = apply_cheb_schur_with_basis_np(Q[j], poly, snap)
        w = J_hat @ z_j
        Z.append(z_j)
        T_modes.append(t_modes_j)

        w1_j = []
        for i in range(j + 1):
            w1_j.append(w.copy())
            h1_ij = float(np.dot(Q[i], w))
            w = w - h1_ij * Q[i]
            H1[i, j] = h1_ij
        W1.append(w1_j)

        w2_j = []
        for i in range(j + 1):
            w2_j.append(w.copy())
            h2_ij = float(np.dot(Q[i], w))
            w = w - h2_ij * Q[i]
            H2[i, j] = h2_ij
            H[i, j] = H1[i, j] + h2_ij
        W2.append(w2_j)

        eta_j = float(np.sqrt(np.dot(w, w) + norm_floor_sq))
        nb = eta_j > 1.0e-13 * beta
        Q.append((w / eta_j) if nb else np.zeros_like(rhs))
        H[j + 1, j] = eta_j if nb else 0.0
        w_tildes.append(w)
        etas.append(eta_j)
        non_bds.append(nb)

    Q_qr, R_qr = np.linalg.qr(H, mode="reduced")
    for idx_d in range(m):
        if abs(R_qr[idx_d, idx_d]) < 1.0e-15:
            R_qr[idx_d, idx_d] = 1.0e-15 if R_qr[idx_d, idx_d] >= 0 else -1.0e-15
    e1 = np.zeros(m + 1, dtype=np.float64)
    e1[0] = beta
    y_star = np.linalg.solve(R_qr, Q_qr.T @ e1)

    x_m = sum(y_star[j] * Z[j] for j in range(m))
    r_m = rhs - J_hat @ x_m
    res_sq = float(np.dot(r_m, r_m))
    loss = 0.5 * np.log((res_sq + norm_floor_sq) / (beta_sq + norm_floor_sq))

    if return_residual:
        return r_m

    xi = -(J_hat.T @ r_m) / (res_sq + norm_floor_sq)
    bar_z = [y_star[j] * xi for j in range(m)]
    bar_q = [np.zeros_like(rhs) for _ in range(m + 1)]
    grad_poly = np.zeros_like(poly)

    for j in range(m - 1, -1, -1):
        if j < m - 1:
            bq_next = bar_q[j + 1]
            wt = w_tildes[j]
            if non_bds[j]:
                eta = etas[j]
                bw = (bq_next - (np.dot(wt, bq_next) / (eta * eta)) * wt) / eta
            else:
                bw = np.zeros_like(rhs)
            for i in range(j, -1, -1):
                alpha2 = float(np.dot(Q[i], bw))
                bar_q[i] = bar_q[i] - H2[i, j] * bw - alpha2 * W2[j][i]
                bw = bw - alpha2 * Q[i]
            for i in range(j, -1, -1):
                alpha1 = float(np.dot(Q[i], bw))
                bar_q[i] = bar_q[i] - H1[i, j] * bw - alpha1 * W1[j][i]
                bw = bw - alpha1 * Q[i]
            bar_z[j] = bar_z[j] + (J_hat.T @ bw)

        mt_bz, d_poly = apply_cheb_schur_transpose_and_grad_np(bar_z[j], poly, T_modes[j], snap)
        grad_poly = grad_poly + d_poly
        bar_q[j] = bar_q[j] + mt_bz

    return loss, grad_poly


def optimize_all_three_methods(train_snaps: list[dict], K: int = 10, m_h: int = 10):
    """Optimize identical terminal cost function J(theta) via Forward AD, Backward AD, and Discrete Adjoint."""
    angles_np = np.linspace(0.0, np.pi, 129)
    B_lob_np = np.stack([np.cos(k * angles_np) for k in range(K)], axis=1)
    B_lob_j = jnp.asarray(B_lob_np)

    jac0 = np.asarray(jacobi_chebyshev_params(K=K, dtype=jnp.float64)["poly_coeffs"])
    theta0_np = (jac0 / jac0[0])[1:]
    theta0_j = jnp.asarray(theta0_np)

    pos_floor = 0.002
    pos_weight = 50.0
    sharpness = 80.0
    reg_weight = 1.0e-5
    norm_floor_sq = 1.0e-30

    snap_probes = [(s, build_probes_np(s, num_extra=2)) for s in train_snaps]
    J_list, S_list, sd_list, b_list, c_list, d_list, ss_list, rs_list, rhs_list = ([] for _ in range(9))
    for s, plist in snap_probes:
        for b_vec in plist:
            J_list.append(s["J_hat"])
            S_list.append(s["S_mat"])
            sd_list.append(s["s_diag"])
            b_list.append(s["b"])
            c_list.append(s["c"])
            d_list.append(s["d"])
            ss_list.append(s["ss"])
            rs_list.append(s["rs"])
            rhs_list.append(b_vec)

    J_b = jnp.asarray(np.stack(J_list))
    S_b = jnp.asarray(np.stack(S_list))
    sd_b = jnp.asarray(np.stack(sd_list))
    bb_b = jnp.asarray(np.stack(b_list))
    cc_b = jnp.asarray(np.stack(c_list))
    dd_b = jnp.asarray(np.stack(d_list))
    ss_b = jnp.asarray(np.stack(ss_list))
    rs_b = jnp.asarray(np.stack(rs_list))
    rhs_b = jnp.asarray(np.stack(rhs_list))

    def single_terminal_loss_jax(J_m, S_m, sd_v, b_v, c_v, d_v, ss_v, rs_v, rhs_v, poly):
        nx_loc = sd_v.size
        beta_sq = jnp.vdot(rhs_v, rhs_v)
        beta = jnp.sqrt(beta_sq + norm_floor_sq)
        Q = [rhs_v / beta]
        Z = []
        H = jnp.zeros((m_h + 1, m_h), dtype=jnp.float64)

        for j in range(m_h):
            v_phys = rs_v * Q[j]
            r_e, r_t = v_phys[:nx_loc], v_phys[nx_loc:]
            r_s = r_e - (b_v / d_v) * r_t
            t_prev = r_s / sd_v
            acc = poly[0] * t_prev
            t_cur = t_prev - (S_m @ t_prev) / sd_v
            acc = acc + poly[1] * t_cur
            for k in range(2, K):
                t_next = 2.0 * (t_cur - (S_m @ t_cur) / sd_v) - t_prev
                acc = acc + poly[k] * t_next
                t_prev, t_cur = t_cur, t_next
            du_e = acc
            du_t = (r_t - c_v * du_e) / d_v
            z_j = jnp.concatenate((du_e, du_t)) / ss_v
            w = J_m @ z_j
            Z.append(z_j)

            for i in range(j + 1):
                h1 = jnp.vdot(Q[i], w)
                w = w - h1 * Q[i]
                h2 = jnp.vdot(Q[i], w)
                w = w - h2 * Q[i]
                H = H.at[i, j].set(h1 + h2)

            eta_j = jnp.sqrt(jnp.vdot(w, w) + norm_floor_sq)
            nb = eta_j > 1.0e-13 * beta
            safe_eta = jnp.where(nb, eta_j, 1.0)
            Q.append(jnp.where(nb, w / safe_eta, jnp.zeros_like(rhs_v)))
            H = H.at[j + 1, j].set(jnp.where(nb, eta_j, 0.0))

        Q_qr, R_qr = jnp.linalg.qr(H, mode="reduced")
        diag_R = jnp.diag(R_qr)
        safe_diag = jnp.where(
            jnp.abs(diag_R) < 1.0e-15, jnp.where(diag_R >= 0, 1.0e-15, -1.0e-15), diag_R
        )
        R_safe = R_qr.at[jnp.arange(m_h), jnp.arange(m_h)].set(safe_diag)
        e1 = jnp.zeros((m_h + 1,), dtype=jnp.float64).at[0].set(beta)
        y_star = jax.scipy.linalg.solve_triangular(R_safe, Q_qr.T @ e1, lower=False)
        x_m = sum(y_star[j] * Z[j] for j in range(m_h))
        r_m = rhs_v - J_m @ x_m
        res_sq = jnp.vdot(r_m, r_m)
        return 0.5 * jnp.log((res_sq + norm_floor_sq) / (beta_sq + norm_floor_sq))

    def total_loss_jax(theta_j):
        poly = jnp.concatenate((jnp.array([1.0], dtype=jnp.float64), theta_j))
        p_losses = jax.vmap(
            lambda J_m, S_m, sd_v, b_v, c_v, d_v, ss_v, rs_v, rhs_v: single_terminal_loss_jax(
                J_m, S_m, sd_v, b_v, c_v, d_v, ss_v, rs_v, rhs_v, poly
            )
        )(J_b, S_b, sd_b, bb_b, cc_b, dd_b, ss_b, rs_b, rhs_b)
        q_vals = B_lob_j @ poly
        pos_pen = pos_weight * jnp.sum(jax.nn.softplus((pos_floor - q_vals) * sharpness) / sharpness)
        reg = 0.5 * reg_weight * jnp.sum((theta_j - theta0_j) ** 2)
        return jnp.mean(p_losses) + pos_pen + reg

    vg_bwd_jit = jax.jit(jax.value_and_grad(total_loss_jax))
    fwd_grad = jax.jacfwd(total_loss_jax)
    vg_fwd_jit = jax.jit(lambda th: (total_loss_jax(th), fwd_grad(th)))

    def obj_bwd(theta_np: np.ndarray):
        v, g = vg_bwd_jit(jnp.asarray(theta_np, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    def obj_fwd(theta_np: np.ndarray):
        v, g = vg_fwd_jit(jnp.asarray(theta_np, dtype=jnp.float64))
        return float(v), np.asarray(g, dtype=np.float64)

    def obj_da(theta_np: np.ndarray):
        poly = np.concatenate(([1.0], theta_np))
        losses, grads = [], []
        for s, plist in snap_probes:
            for b_vec in plist:
                l_s, g_s = explicit_gmres_discrete_adjoint_np(s, poly, b_vec, m=m_h)
                losses.append(l_s)
                grads.append(g_s)
        q_vals = B_lob_np @ poly
        z_arg = np.clip((pos_floor - q_vals) * sharpness, -50.0, 50.0)
        softplus = np.where(z_arg > 20.0, z_arg, np.log1p(np.exp(z_arg))) / sharpness
        sigmoid = 1.0 / (1.0 + np.exp(-z_arg))
        pos_pen = pos_weight * float(np.sum(softplus))
        grad_pos = -pos_weight * (B_lob_np.T @ sigmoid)
        reg = 0.5 * reg_weight * float(np.sum((theta_np - theta0_np) ** 2))
        grad_reg = reg_weight * (theta_np - theta0_np)
        return float(np.mean(losses)) + pos_pen + reg, (np.mean(grads, axis=0) + grad_pos)[1:] + grad_reg

    _, g0_fwd = obj_fwd(theta0_np)
    _, g0_bwd = obj_bwd(theta0_np)
    _, g0_da = obj_da(theta0_np)
    print(
        f"   Initial gradient parity: ||fwd - bwd||_inf = {np.max(np.abs(g0_fwd - g0_bwd)):.2e}, "
        f"||disc_adj - bwd||_inf = {np.max(np.abs(g0_da - g0_bwd)):.2e}",
        flush=True,
    )

    bounds = [(-4.0, 4.0)] * (K - 1)
    opts = {"maxiter": 45, "ftol": 1e-12, "gtol": 1e-7}

    def minimize_best(fn):
        best_v, _ = fn(theta0_np)
        best_x = theta0_np.copy()

        def wrapped(x):
            nonlocal best_v, best_x
            v, g = fn(x)
            if np.isfinite(v) and v < best_v:
                best_v = v
                best_x = x.copy()
            return v, g

        opt.minimize(wrapped, theta0_np, jac=True, method="L-BFGS-B", bounds=bounds, options=opts)
        return np.concatenate(([1.0], best_x))

    return minimize_best(obj_fwd), minimize_best(obj_bwd), minimize_best(obj_da)


def right_gmres_rel_history_np(snap: dict, poly: np.ndarray, rhs: np.ndarray, m: int = 35) -> np.ndarray:
    """Run m-step Givens Right-GMRES and return relative residual history [1.0, r_1/b, ..., r_m/b]."""
    J_hat = snap["J_hat"]
    norm_floor = 1.0e-14
    beta = float(np.sqrt(np.dot(rhs, rhs) + norm_floor**2))
    Q = [rhs / beta]
    g = np.zeros(m + 1, dtype=np.float64)
    g[0] = beta
    cs = np.zeros(m, dtype=np.float64)
    sn = np.zeros(m, dtype=np.float64)
    rel_steps = [1.0]

    for j in range(m):
        active = abs(g[j]) > norm_floor * beta
        z_j, _ = apply_cheb_schur_with_basis_np(Q[j], poly, snap)
        w = (J_hat @ z_j) if active else np.zeros_like(rhs)
        h_col = np.zeros(m + 1, dtype=np.float64)
        for i in range(j + 1):
            h1 = float(np.dot(Q[i], w))
            w = w - h1 * Q[i]
            h2 = float(np.dot(Q[i], w))
            w = w - h2 * Q[i]
            h_col[i] = h1 + h2

        w_norm = float(np.sqrt(np.dot(w, w) + (norm_floor * beta) ** 2))
        nb = active and (w_norm > 10.0 * norm_floor * beta)
        Q.append((w / w_norm) if nb else np.zeros_like(rhs))
        h_col[j + 1] = w_norm if nb else 0.0

        for i in range(j):
            top = cs[i] * h_col[i] + sn[i] * h_col[i + 1]
            bot = -sn[i] * h_col[i] + cs[i] * h_col[i + 1]
            h_col[i], h_col[i + 1] = top, bot

        h_jj, h_j1 = h_col[j], h_col[j + 1]
        denom = float(np.sqrt(h_jj * h_jj + h_j1 * h_j1 + (norm_floor * beta) ** 2))
        cs[j] = (h_jj / denom) if active else 1.0
        sn[j] = (h_j1 / denom) if active else 0.0

        g_j = g[j]
        g[j] = cs[j] * g_j
        g[j + 1] = -sn[j] * g_j
        rel_steps.append(abs(g[j + 1]) / beta)

    return np.asarray(rel_steps)


def main() -> None:
    out_dir = ROOT / "adjoint_test" / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)

    nx = 256
    K = 10
    m_h = 10
    dt = 1.0e-2
    cfg = NonequilibriumMarshakConfig(cold=0.2, bath=1.0, sigma0=0.05, exponent=3.0)
    prob = NonequilibriumMarshakProblem1D(nx=nx, config=cfg)
    policy = ScalePolicy("state", (cfg.a * cfg.cold**4, cfg.cold))

    print("1. Advancing nonlinear Marshak wave...", flush=True)
    res_fn, jac_fn = make_marshak_kernels(prob, dt)
    states = advance_marshak_newton(prob, dt=dt, steps=10, res_fn=res_fn, jac_fn=jac_fn)
    train_snaps = [
        build_numpy_snapshot(prob, states[i][0], states[i][1], dt, policy, res_fn, jac_fn)
        for i in range(min(6, len(states)))
    ]
    vis_snap = build_numpy_snapshot(
        prob, states[min(6, len(states) - 1)][0], states[min(6, len(states) - 1)][1], dt, policy, res_fn, jac_fn
    )

    print("2. Optimizing K=10 Chebyshev via Forward AD, Backward AD, and Discrete Adjoint...", flush=True)
    poly_fwd, poly_bwd, poly_da = optimize_all_three_methods(train_snaps, K=K, m_h=m_h)

    poly_diag = np.zeros(K, dtype=np.float64)
    poly_diag[0] = 1.0
    poly_gersh = np.asarray(analytical_chebyshev_params(vis_snap["schur_jax"], K=K)["poly_coeffs"])

    x_grid = np.asarray(prob.x)
    S_mat = vis_snap["S_mat"]
    s_diag_np = vis_snap["s_diag"]
    eigvals = np.sort(np.clip(np.linalg.eigvals(S_mat / s_diag_np[:, None]).real, 1.0e-8, 2.0))

    _, t_modes_np = apply_cheb_schur_with_basis_np(vis_snap["rhs"], poly_da, vis_snap)
    r_m_diag = explicit_gmres_discrete_adjoint_np(vis_snap, poly_diag, vis_snap["rhs"], m=m_h, return_residual=True)
    r_m_gersh = explicit_gmres_discrete_adjoint_np(vis_snap, poly_gersh, vis_snap["rhs"], m=m_h, return_residual=True)
    r_m_da = explicit_gmres_discrete_adjoint_np(vis_snap, poly_da, vis_snap["rhs"], m=m_h, return_residual=True)

    plt.rcParams.update({
        "font.size": 10.5,
        "axes.labelsize": 11,
        "axes.titlesize": 11.5,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 9.0,
        "lines.linewidth": 2.0,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    # =========================================================================
    # FIGURE 1: Inner Chebyshev Sweeps & Spatial Residual After m GMRES Steps
    # =========================================================================
    fig1, axes1 = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    # Panel (a): Inner Chebyshev diffusion sweeps
    ax = axes1[0]
    scale_t0 = max(float(np.max(np.abs(t_modes_np[0]))), 1.0e-30)
    for k_idx, lbl, col in (
        (0, "$t_0$ (0 sweeps, local)", "#1d3557"),
        (1, "$t_1$ (1 sweep)", "#457b9d"),
        (4, "$t_4$ (4 sweeps)", "#2a9d8f"),
        (9, "$t_9$ (9 sweeps)", "#e76f51"),
    ):
        ax.plot(x_grid, t_modes_np[k_idx] / scale_t0, label=lbl, color=col)
    ax.set_xlim(0.0, 0.22)
    ax.set_xlabel("Position $x$")
    ax.set_ylabel("Normalized Sweep $t_k(x) / \\|t_0\\|_\\infty$")
    ax.set_title("(a) Inner Chebyshev Diffusion Sweeps")
    ax.legend(loc="best", framealpha=0.92)

    # Panel (b): Spatial radiation residual after m=10 GMRES steps
    ax = axes1[1]
    r0_e = np.abs(vis_snap["rhs"][:nx])
    r0_scale = max(float(np.max(r0_e)), 1.0e-30)
    ax.semilogy(x_grid, np.maximum(r0_e / r0_scale, 1.0e-12), color="#adb5bd", linestyle=":", label="Initial ($j=0$)")
    ax.semilogy(
        x_grid,
        np.maximum(np.abs(r_m_diag[:nx]) / r0_scale, 1.0e-12),
        color="#6c757d",
        linestyle="-.",
        label="Diagonal Schur ($K=1$)",
    )
    ax.semilogy(
        x_grid,
        np.maximum(np.abs(r_m_gersh[:nx]) / r0_scale, 1.0e-12),
        color="#e63946",
        linestyle="--",
        label="Analytical Chebyshev ($K=10$)",
    )
    ax.semilogy(
        x_grid,
        np.maximum(np.abs(r_m_da[:nx]) / r0_scale, 1.0e-12),
        color="#2a9d8f",
        linestyle="-",
        label="Optimized Chebyshev ($K=10$)",
    )
    ax.set_xlim(0.0, 0.30)
    ax.set_ylim(1.0e-8, 2.0)
    ax.set_xlabel("Position $x$")
    ax.set_ylabel("Normalized Residual $|\\hat{r}_{E,m}(x)| / \\|\\hat{r}_{E,0}\\|_\\infty$")
    ax.set_title(f"(b) Spatial Radiation Residual at Horizon ($m={m_h}$)")
    ax.legend(loc="best", framealpha=0.92)

    fig1_path = out_dir / "marshak_sweeps_and_adjoint.png"
    fig1.savefig(fig1_path, dpi=180)
    plt.close(fig1)

    # =========================================================================
    # FIGURE 2: Spectral Damping & Outer Right-GMRES Convergence (3 Methods)
    # =========================================================================
    fig2, axes2 = plt.subplots(1, 2, figsize=(12.2, 4.4), constrained_layout=True)

    # Panel (a): Spectral damping factor vs Schur eigenvalues
    ax = axes2[0]
    lam_grid = np.linspace(1.0e-4, 2.0, 1000)
    cos_basis = np.stack([np.cos(k * np.arccos(np.clip(1.0 - lam_grid, -1.0, 1.0))) for k in range(K)], axis=0)
    idx_1 = int(np.argmin(np.abs(lam_grid - 1.0)))

    def eval_damping(poly_arr: np.ndarray) -> np.ndarray:
        p_raw = poly_arr @ cos_basis
        return np.abs(1.0 - lam_grid * (p_raw / p_raw[idx_1]))

    ax.plot(
        eigvals,
        np.full_like(eigvals, 0.02),
        "|",
        color="#e76f51",
        markersize=7,
        alpha=0.45,
        label="Schur eigenvalues $\\lambda_i$",
    )
    ax.plot(lam_grid, eval_damping(poly_diag), color="#6c757d", linestyle=":", label="Diagonal Schur ($K=1$)")
    ax.plot(lam_grid, eval_damping(poly_gersh), color="#e63946", linestyle="--", label="Analytical Chebyshev ($K=10$)")
    ax.plot(lam_grid, eval_damping(poly_da), color="#2a9d8f", linestyle="-", label="Optimized Chebyshev ($K=10$)")
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 1.15)
    ax.set_xlabel("Normalized Schur Eigenvalue $\\lambda \\in (0, 2]$")
    ax.set_ylabel("Spectral Error $|1 - \\lambda \\tilde{p}_\\theta(\\lambda)|$")
    ax.set_title("(a) Polynomial Spectral Damping")
    ax.legend(loc="best", framealpha=0.92)

    # Panel (b): Outer Right-GMRES trajectories for baselines & all 3 gradient methods
    ax = axes2[1]
    m_eval = 35
    iters = np.arange(0, m_eval + 1)

    ax.axvline(m_h, color="#6c757d", linestyle=":", linewidth=1.3, label=f"Horizon ($m={m_h}$)")
    ax.semilogy(
        iters,
        right_gmres_rel_history_np(vis_snap, poly_diag, vis_snap["rhs"], m=m_eval),
        color="#6c757d",
        linestyle=":",
        label="Diagonal Schur ($K=1$)",
    )
    ax.semilogy(
        iters,
        right_gmres_rel_history_np(vis_snap, poly_gersh, vis_snap["rhs"], m=m_eval),
        color="#e63946",
        linestyle="--",
        label="Analytical Chebyshev ($K=10$)",
    )
    ax.semilogy(
        iters,
        right_gmres_rel_history_np(vis_snap, poly_fwd, vis_snap["rhs"], m=m_eval),
        color="#1d3557",
        linestyle="-",
        linewidth=2.5,
        label="Optimized: Forward AD",
    )
    ax.semilogy(
        iters,
        right_gmres_rel_history_np(vis_snap, poly_bwd, vis_snap["rhs"], m=m_eval),
        color="#f4a261",
        linestyle="--",
        linewidth=2.2,
        label="Optimized: Backward AD",
    )
    ax.semilogy(
        iters,
        right_gmres_rel_history_np(vis_snap, poly_da, vis_snap["rhs"], m=m_eval),
        color="#2a9d8f",
        linestyle=":",
        linewidth=2.3,
        label="Optimized: Discrete Adjoint",
    )

    ax.set_xlim(0, m_eval)
    ax.set_ylim(1.0e-9, 2.0)
    ax.set_xlabel("Right-GMRES Iteration $j$")
    ax.set_ylabel("Relative Residual $\\|\\hat{r}_j\\|_2 / \\|\\hat{b}\\|_2$")
    ax.set_title("(b) Right-GMRES Convergence (3 Gradient Methods)")
    ax.legend(loc="best", framealpha=0.92)

    fig2_path = out_dir / "spectral_and_gmres_trajectory.png"
    fig2.savefig(fig2_path, dpi=180)
    plt.close(fig2)

    print(f"Saved {fig1_path}", flush=True)
    print(f"Saved {fig2_path}", flush=True)


if __name__ == "__main__":
    main()
