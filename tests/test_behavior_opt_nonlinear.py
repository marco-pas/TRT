"""Verification tests for coordinate-scaled nonlinear TRT solver-behavior optimization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SOURCE_ROOT = Path(__file__).resolve().parents[1] / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import diags

jax.config.update("jax_enable_x64", True)

from trt_jfnk.benchmarks.fv_problems import FVProblem
from trt_jfnk.benchmarks.mms import MMSProblem1D
from trt_jfnk.benchmarks.mms_stiff import StiffMMSProblem1D
from trt_jfnk.benchmarks.nonequilibrium_marshak import (
    NonequilibriumMarshakConfig,
    NonequilibriumMarshakProblem1D,
)
from trt_jfnk.benchmarks.perturbed_su_olson import PerturbedSuOlsonProblem1D
from trt_jfnk.solvers.behavior_opt import (
    apply_scaled_chebyshev_schur,
    apply_scaled_chebyshev_schur_transpose_and_grad,
    apply_scaled_chebyshev_schur_with_basis,
    build_jax_schur_data,
    collect_nonlinear_snapshots,
    differentiable_right_gmres,
    explicit_dc_discrete_adjoint,
    explicit_gmres_discrete_adjoint,
    optimize_chebyshev_behavior,
    optimize_chebyshev_discrete_adjoint,
    pack_cheb_params,
    run_nonlinear_right_gmres_trajectory,
)
from trt_jfnk.solvers.scaling import ScalePolicy


def test_jax_schur_parity_across_all_nonlinear_benchmarks():
    """Verify pure-JAX Schur stencil matches sparse reference matrices to machine precision."""
    dt = 2.0e-3
    cases = [
        PerturbedSuOlsonProblem1D(nx=32),
        NonequilibriumMarshakProblem1D(nx=32),
        MMSProblem1D(nx=32),
        StiffMMSProblem1D(nx=32),
        FVProblem(case="inclusion", nx=12, ny=10, contrast=100.0),
        FVProblem(case="marshak", nx=12, ny=6),
    ]
    rng = np.random.default_rng(0)

    for prob in cases:
        u0 = prob.initial()
        pert = 1.0 + 0.15 * jnp.asarray(rng.standard_normal(u0.shape), dtype=jnp.float64)
        u_test = jnp.abs(u0 * pert) + 1.0e-4

        schur = build_jax_schur_data(prob, u_test, dt)
        a_np, b_np, c_np, d_np = [
            np.broadcast_to(np.asarray(x).ravel(), (prob.size,))
            for x in prob.local_blocks(u_test, dt)
        ]
        neg_L = (
            prob.negative_diffusion_matrix()
            if isinstance(prob, PerturbedSuOlsonProblem1D)
            else prob.negative_diffusion_matrix(u_test)
        )
        S_sparse = diags(a_np - b_np * c_np / d_np) + dt * neg_L

        v = jnp.asarray(rng.standard_normal(prob.size), dtype=jnp.float64)
        s_jax = np.asarray(schur.apply_S(v))
        s_ref = S_sparse @ np.asarray(v)

        rel_err = np.linalg.norm(s_jax - s_ref) / max(np.linalg.norm(s_ref), 1.0)
        assert rel_err < 1.0e-13, f"Mismatch on {type(prob).__name__}: {rel_err:.2e}"
        diag_err = np.linalg.norm(np.asarray(schur.s_diag) - S_sparse.diagonal()) / max(
            np.linalg.norm(S_sparse.diagonal()), 1.0
        )
        assert diag_err < 1.0e-13


def test_givens_trajectory_gradient_and_breakdown_safety():
    """Verify Givens residual identity, AD vs central FD, O(h^2) Taylor, and early breakdown."""
    prob = NonequilibriumMarshakProblem1D(nx=48, config=NonequilibriumMarshakConfig(sigma0=0.05))
    dt = 5.0e-3
    policy = ScalePolicy("state", (prob.config.cold**4, prob.config.cold))
    batch = collect_nonlinear_snapshots(prob, dt=dt, scale_policy=policy, num_steps=2, snapshots_per_step=1)

    u_s = batch.u_batch[-1]
    old_s = batch.old_batch[-1]
    off_s = batch.offset_batch[-1]
    ss_s = batch.state_scale_batch[-1]
    rs_s = batch.residual_scale_batch[-1]
    rhs_s = batch.rhs_scaled_batch[-1]

    _, jvp_fn = jax.linearize(
        lambda y: (prob.residual(ss_s * y, old_s, dt, 0.0) + off_s) / rs_s,
        u_s / ss_s,
    )
    jvp_jit = jax.jit(jvp_fn)
    schur = build_jax_schur_data(prob, u_s, dt)

    K = 5
    theta = jnp.array([0.85, 0.50, 0.25, 0.10, 0.96, 1.04], dtype=jnp.float64)
    params = pack_cheb_params(theta, K=K, learn_coupling=True)

    def apply_P(v, p):
        return apply_scaled_chebyshev_schur(v, p, schur, ss_s, rs_s)

    dy_m, rel_hist, _loss = differentiable_right_gmres(jvp_jit, apply_P, params, rhs_s, m=7)
    true_rel = float(jnp.linalg.norm(rhs_s - jvp_jit(dy_m)) / jnp.linalg.norm(rhs_s))
    assert abs(float(rel_hist[-1]) - true_rel) < 1.0e-12

    def loss_fn(th):
        p = pack_cheb_params(th, K=K, learn_coupling=True)
        return differentiable_right_gmres(jvp_jit, apply_P, p, rhs_s, m=6)[2]

    val0, grad0 = jax.jit(jax.value_and_grad(loss_fn))(theta)
    grad0_fwd = jax.jit(jax.jacfwd(loss_fn))(theta)
    assert float(jnp.linalg.norm(grad0_fwd - grad0) / jnp.linalg.norm(grad0)) < 1.0e-10
    d_vec = jax.random.normal(jax.random.PRNGKey(3), theta.shape, dtype=jnp.float64)
    d_vec = d_vec / jnp.linalg.norm(d_vec)
    slope_ad = float(jnp.dot(grad0, d_vec))

    h_fd = 1.0e-6
    slope_fd = float((loss_fn(theta + h_fd * d_vec) - loss_fn(theta - h_fd * d_vec)) / (2.0 * h_fd))
    rel_grad_err = abs(slope_ad - slope_fd) / max(abs(slope_ad), abs(slope_fd), 1.0e-12)
    assert rel_grad_err < 1.0e-6

    rems = [
        abs(float(loss_fn(theta + h * d_vec)) - float(val0) - h * slope_ad)
        for h in (1.0e-2, 5.0e-3, 2.5e-3, 1.25e-3)
    ]
    for i in range(len(rems) - 1):
        assert rems[i] / rems[i + 1] > 3.7

    val_id, grad_id = jax.value_and_grad(
        lambda th: differentiable_right_gmres(
            lambda v: 2.0 * v,
            lambda v, p: p["poly_coeffs"][0] * v + 0.0 * jnp.sum(p["poly_coeffs"]) * v,
            pack_cheb_params(th, K=4, learn_coupling=False),
            rhs_s,
            m=6,
        )[2]
    )(jnp.array([0.2, 0.1, 0.05], dtype=jnp.float64))
    assert jnp.isfinite(val_id) and bool(jnp.all(jnp.isfinite(grad_id)))


def test_explicit_discrete_adjoint_dc_and_gmres_exactness():
    """Verify hand-coded M^{-T}, Defect-Correction Discrete Adjoint, and Right-GMRES Discrete Adjoint."""
    prob = NonequilibriumMarshakProblem1D(nx=48, config=NonequilibriumMarshakConfig(sigma0=0.05))
    dt = 1.0e-2
    policy = ScalePolicy("state", (prob.config.cold**4, prob.config.cold))
    batch = collect_nonlinear_snapshots(prob, dt=dt, scale_policy=policy, num_steps=2, snapshots_per_step=1)

    u_s = batch.u_batch[-1]
    old_s = batch.old_batch[-1]
    off_s = batch.offset_batch[-1]
    ss_s = batch.state_scale_batch[-1]
    rs_s = batch.residual_scale_batch[-1]
    rhs_s = batch.rhs_scaled_batch[-1]
    y_s = u_s / ss_s

    _, jvp_fn = jax.linearize(
        lambda y: (prob.residual(ss_s * y, old_s, dt, 0.0) + off_s) / rs_s, y_s
    )
    jt_raw = jax.linear_transpose(jvp_fn, y_s)
    apply_J = jax.jit(jvp_fn)
    apply_JT = jax.jit(lambda w: jt_raw(w)[0])
    schur = build_jax_schur_data(prob, u_s, dt)

    # 1. Exact algebraic transpose check: <w, M^{-1} v> == <M^{-T} w, v>
    poly_test = jnp.array([0.9, 0.75, 0.45, 0.25, 0.12, 0.05], dtype=jnp.float64)
    v_rand = jax.random.normal(jax.random.PRNGKey(10), rhs_s.shape, dtype=jnp.float64)
    w_rand = jax.random.normal(jax.random.PRNGKey(11), rhs_s.shape, dtype=jnp.float64)
    mv, basis_v = apply_scaled_chebyshev_schur_with_basis(v_rand, poly_test, schur, ss_s, rs_s)
    mt_w, grad_p = apply_scaled_chebyshev_schur_transpose_and_grad(
        w_rand, poly_test, basis_v, schur, ss_s, rs_s
    )
    ip_fwd = float(jnp.vdot(w_rand, mv))
    ip_adj = float(jnp.vdot(mt_w, v_rand))
    assert abs(ip_fwd - ip_adj) / max(abs(ip_fwd), 1.0) < 1.0e-13

    # Verify parameter sensitivity <w, d(M^{-1} v)/d(poly)> == grad_p
    _, ad_grad_p = jax.value_and_grad(
        lambda p: jnp.vdot(
            w_rand, apply_scaled_chebyshev_schur(v_rand, {"poly_coeffs": p}, schur, ss_s, rs_s)
        )
    )(poly_test)
    assert float(jnp.linalg.norm(grad_p - ad_grad_p) / jnp.linalg.norm(ad_grad_p)) < 1.0e-13

    # 2. Explicit Defect-Correction Discrete Adjoint vs JAX AD (machine precision < 1e-12)
    def dc_forward_loss(p):
        x = jnp.zeros_like(rhs_s)
        for j in range(5):
            r = rhs_s if j == 0 else (rhs_s - apply_J(x))
            x = x + apply_scaled_chebyshev_schur(r, {"poly_coeffs": p}, schur, ss_s, rs_s)
        rm = rhs_s - apply_J(x)
        return 0.5 * jnp.log((jnp.vdot(rm, rm) + 1.0e-30) / (jnp.vdot(rhs_s, rhs_s) + 1.0e-30))

    poly_dc = jnp.array([0.65, 0.42, 0.21, 0.08, 0.02, 0.005], dtype=jnp.float64)
    loss_dc_exp, grad_dc_exp = explicit_dc_discrete_adjoint(
        apply_J, apply_JT, poly_dc, schur, ss_s, rs_s, rhs_s, m=5
    )
    loss_dc_ad, grad_dc_ad = jax.value_and_grad(dc_forward_loss)(poly_dc)
    assert abs(float(loss_dc_exp - loss_dc_ad)) < 1.0e-13
    assert float(jnp.linalg.norm(grad_dc_exp - grad_dc_ad) / jnp.linalg.norm(grad_dc_ad)) < 1.0e-12

    # 3. Explicit Right-GMRES Discrete Adjoint (Envelope Theorem) vs JAX AD & Central FD
    def gmres_terminal_loss(p):
        dy, _, _ = differentiable_right_gmres(
            apply_J,
            lambda v, par: apply_scaled_chebyshev_schur(v, par, schur, ss_s, rs_s),
            {"poly_coeffs": p},
            rhs_s,
            m=4,
            norm_floor=1.0e-15,
        )
        rm = rhs_s - apply_J(dy)
        return 0.5 * jnp.log((jnp.vdot(rm, rm) + 1.0e-30) / (jnp.vdot(rhs_s, rhs_s) + 1.0e-30))

    loss_gm_exp, grad_gm_exp = explicit_gmres_discrete_adjoint(
        apply_J, apply_JT, poly_test, schur, ss_s, rs_s, rhs_s, m=4
    )
    loss_gm_ad, grad_gm_ad = jax.value_and_grad(gmres_terminal_loss)(poly_test)
    assert abs(float(loss_gm_exp - loss_gm_ad)) < 1.0e-12
    assert float(jnp.linalg.norm(grad_gm_exp - grad_gm_ad) / jnp.linalg.norm(grad_gm_ad)) < 1.0e-10


def test_nonlinear_marshak_transfer_and_pde_invariance():
    """Verify backprop and explicit discrete adjoint both beat Jacobi & preserve PDE root invariance."""
    dt = 1.0e-2
    K = 6
    cfg = NonequilibriumMarshakConfig(cold=0.2, bath=1.0, sigma0=0.05, exponent=3.0)
    prob_coarse = NonequilibriumMarshakProblem1D(nx=48, config=cfg)
    policy = ScalePolicy("state", (cfg.cold**4, cfg.cold))

    batch = collect_nonlinear_snapshots(
        prob_coarse, dt=dt, scale_policy=policy, num_steps=4, snapshots_per_step=2, K_warmup=K
    )
    opt_bp = optimize_chebyshev_behavior(batch, K=K, m_gmres=8, grad_mode="bwd")
    opt_fwd = optimize_chebyshev_behavior(batch, K=K, m_gmres=8, grad_mode="fwd")
    opt_da = optimize_chebyshev_discrete_adjoint(batch, K=K, m_steps=6, adjoint_kind="gmres")
    assert opt_bp.final_loss < opt_bp.initial_loss
    assert opt_fwd.final_loss < opt_fwd.initial_loss
    assert abs(opt_fwd.final_loss - opt_bp.final_loss) < 1.0e-2
    assert opt_da.final_loss < opt_da.initial_loss
    assert opt_bp.min_poly_val > 0.0 and opt_fwd.min_poly_val > 0.0 and opt_da.min_poly_val > 0.0

    prob_fine = NonequilibriumMarshakProblem1D(nx=128, config=cfg)
    res_jac = run_nonlinear_right_gmres_trajectory(
        prob_fine, steps=6, dt=dt, scale_policy=policy, prec_mode="jacobi-schur", K=K
    )
    res_fwd = run_nonlinear_right_gmres_trajectory(
        prob_fine,
        steps=6,
        dt=dt,
        scale_policy=policy,
        prec_mode="behavior-cheb",
        learned_params=opt_fwd.params,
        K=K,
    )
    res_bp = run_nonlinear_right_gmres_trajectory(
        prob_fine,
        steps=6,
        dt=dt,
        scale_policy=policy,
        prec_mode="behavior-cheb",
        learned_params=opt_bp.params,
        K=K,
    )
    res_da = run_nonlinear_right_gmres_trajectory(
        prob_fine,
        steps=6,
        dt=dt,
        scale_policy=policy,
        prec_mode="behavior-cheb",
        learned_params=opt_da.params,
        K=K,
    )
    res_splu = run_nonlinear_right_gmres_trajectory(
        prob_fine, steps=6, dt=dt, scale_policy=policy, prec_mode="splu-schur", K=K
    )

    assert res_fwd.converged and res_bp.converged and res_da.converged and res_splu.converged
    assert res_fwd.gmres_iters < res_jac.gmres_iters
    assert res_bp.gmres_iters < res_jac.gmres_iters
    assert res_da.gmres_iters < res_jac.gmres_iters

    for r in (res_fwd, res_bp, res_da):
        rel_diff = float(
            jnp.linalg.norm(r.final_state - res_splu.final_state)
            / jnp.linalg.norm(res_splu.final_state)
        )
        assert rel_diff < 1.0e-7


class TestBehaviorOptNonlinear(unittest.TestCase):
    def test_schur_parity(self) -> None:
        test_jax_schur_parity_across_all_nonlinear_benchmarks()

    def test_givens_gradient_and_breakdown(self) -> None:
        test_givens_trajectory_gradient_and_breakdown_safety()

    def test_explicit_discrete_adjoints(self) -> None:
        test_explicit_discrete_adjoint_dc_and_gmres_exactness()

    def test_marshak_transfer(self) -> None:
        test_nonlinear_marshak_transfer_and_pde_invariance()


if __name__ == "__main__":
    unittest.main(verbosity=2)
