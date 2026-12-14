"""Unit and verification tests for adjoint-optimized Right-GMRES on stiff Su-Olson."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from adjoint_test.benchmark_work_and_time import evaluate_preconditioners
from adjoint_test.optimize_preconditioner import (
    build_loss_and_grad_fn,
    generate_probe_rhs_batch,
    optimize_adjoint_preconditioner,
    pack_params,
    verify_adjoint_gradient,
)
from adjoint_test.preconditioners import (
    apply_shifted_chebyshev_schur,
    apply_shifted_chebyshev_schur_transpose_and_grad,
    apply_shifted_chebyshev_schur_with_basis,
    make_diag_schur_spec,
    make_exact_schur_oracle_spec,
    make_jacobi_schur_spec,
    make_local_block_spec,
    make_parameterized_schur_spec,
    make_unpreconditioned_spec,
)
from adjoint_test.right_gmres import (
    fixed_right_gmres,
    solve_right_gmres_jax,
    solve_right_gmres_scipy,
)
from adjoint_test.stiff_su_olson import build_stiff_su_olson_problem


class TestAdjointSuOlson(unittest.TestCase):
    def test_fvm_operator_adjoint_and_schur_oracle(self) -> None:
        """Verify <w, A v> == <A^T w, v> and sparse LU oracle matches matrix-free S."""
        prob = build_stiff_su_olson_problem(
            regime="heterogeneous", nx=33, ny=4, dt=0.5, epsilon=50.0, sigma_slab=1e3
        )
        key = jax.random.PRNGKey(11)
        v = jax.random.normal(key, (prob.size,), dtype=jnp.float64)
        w = jax.random.normal(jax.random.PRNGKey(12), (prob.size,), dtype=jnp.float64)

        lhs = float(jnp.vdot(w, prob.apply_A(v)))
        rhs = float(jnp.vdot(prob.apply_AT(w), v))
        rel_adj = abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0)
        self.assertLess(rel_adj, 1e-13)

        # Exact LU Schur preconditioner must invert A in 1-2 GMRES iterations
        oracle = make_exact_schur_oracle_spec(prob)
        res = solve_right_gmres_scipy(
            prob.apply_A,
            oracle.apply_fn,
            prob.rhs,
            rtol=1e-10,
            is_jittable=oracle.is_jittable,
        )
        self.assertTrue(res.converged)
        self.assertLessEqual(res.iterations, 2)

        # Verify block-triangular SPD interior structure and real spectrum in (0, 2]
        n = prob.block_size
        eye_n = np.eye(n)
        S_dense = np.column_stack([np.asarray(prob.apply_S(jnp.asarray(eye_n[:, j]))) for j in range(n)])
        interior = ~np.asarray(prob.dirichlet_mask)
        S_II = S_dense[np.ix_(interior, interior)]
        self.assertLess(float(np.max(np.abs(S_II - S_II.T))), 1e-11)
        H = S_dense / np.asarray(prob.schur_diag)[:, None]
        eigs = np.linalg.eigvals(H)
        self.assertLess(float(np.max(np.abs(eigs.imag))), 1e-11)
        self.assertGreater(float(np.min(eigs.real)), 0.0)
        self.assertLessEqual(float(np.max(eigs.real)), 2.0 + 1e-12)

    def test_jax_and_scipy_right_gmres_agreement(self) -> None:
        """Verify pure-JAX Right-GMRES matches SciPy solution and residual."""
        prob = build_stiff_su_olson_problem(regime="uniform", nx=49, ny=4, dt=0.5, epsilon=10.0)
        jac = make_jacobi_schur_spec(prob, K=4, omega=2.0 / 3.0)

        res_scipy = solve_right_gmres_scipy(
            prob.apply_A, jac.apply_fn, prob.rhs, rtol=1e-9, restart=30, maxiter=200
        )
        res_jax = solve_right_gmres_jax(
            prob.apply_A, jac.apply_fn, prob.rhs, rtol=1e-9, restart=30, max_restarts=10
        )

        self.assertTrue(res_scipy.converged)
        self.assertTrue(res_jax.converged)
        rel_diff = float(
            jnp.linalg.norm(res_scipy.solution - res_jax.solution)
            / jnp.linalg.norm(res_scipy.solution)
        )
        self.assertLess(rel_diff, 1e-7)

    def test_discrete_adjoint_taylor_and_fd(self) -> None:
        """Verify discrete adjoint gradient through fixed-m Right-GMRES via FD & O(h^2) Taylor."""
        prob = build_stiff_su_olson_problem(
            regime="heterogeneous", nx=33, ny=4, dt=0.5, epsilon=20.0, sigma_slab=500.0
        )
        probes = generate_probe_rhs_batch(prob, num_smooth_modes=2, num_random_probes=2)
        K = 4
        learn_coupling = True

        def batch_loss(theta_vec: jax.Array) -> jax.Array:
            params = pack_params(theta_vec, K, learn_coupling=learn_coupling)

            def apply_P(v, p):
                return apply_shifted_chebyshev_schur(v, p, prob)

            losses = jax.vmap(
                lambda b: fixed_right_gmres(prob.apply_A, apply_P, params, b, m=6)[2]
            )(probes)
            return jnp.mean(losses)

        vg = jax.jit(jax.value_and_grad(batch_loss))
        theta_test = jnp.array([0.9, 0.6, 0.3, 0.1, 0.95, 1.05], dtype=jnp.float64)
        report = verify_adjoint_gradient(vg, theta_test)

        self.assertLess(report["rel_error"], 1e-6)
        for ratio in report["taylor_ratios"]:
            # O(h^2) quadratic decay upon halving h gives ratio ~ 4.0
            self.assertGreater(ratio, 3.7)

    def test_adjoint_improves_convergence_and_transfers_across_grids(self) -> None:
        """Verify adjoint optimization cuts iterations & work and transfers nx=49 -> nx=129."""
        prob_train = build_stiff_su_olson_problem(
            regime="heterogeneous", nx=49, ny=4, dt=1.0, epsilon=100.0, sigma_slab=1e4
        )
        opt_res = optimize_adjoint_preconditioner(
            prob_train, K=6, m_gmres=10, init_mode="diag", learn_coupling=False
        )
        self.assertLess(opt_res.final_loss, opt_res.initial_loss)

        # Verify dense positivity of learned polynomial across all of [0, 2]
        lam_dense = np.linspace(0.0, 2.0, 4001)
        q_vals = np.polynomial.chebyshev.chebval(1.0 - lam_dense, np.asarray(opt_res.params["poly_coeffs"]))
        self.assertGreater(float(np.min(q_vals)), 0.0)

        prob_test = build_stiff_su_olson_problem(
            regime="heterogeneous", nx=129, ny=4, dt=1.0, epsilon=100.0, sigma_slab=1e4
        )
        transferred = make_parameterized_schur_spec(
            "adjoint-transfer", prob_test, opt_res.params
        )
        specs = [
            make_unpreconditioned_spec(),
            make_local_block_spec(prob_test),
            make_diag_schur_spec(prob_test),
            make_jacobi_schur_spec(prob_test, K=6, omega=2.0 / 3.0),
            transferred,
        ]
        _sw, rows = evaluate_preconditioners(prob_test, specs, rtol=1e-8, maxiter=500, run_jax_gmres=False)
        by_name = {r.method: r.scipy_res for r in rows}

        self.assertTrue(by_name["adjoint-transfer"].converged)
        self.assertLess(
            by_name["adjoint-transfer"].iterations,
            by_name["local-block"].iterations,
        )
        self.assertLess(
            by_name["adjoint-transfer"].iterations,
            by_name["jacobi-schur (K=6, w=0.67)"].iterations,
        )
        self.assertLess(
            by_name["adjoint-transfer"].total_work_units,
            by_name["jacobi-schur (K=6, w=0.67)"].total_work_units,
        )

    def test_2d_operator_adjoint_spd_and_schur_oracle(self) -> None:
        """Verify 2D Dirichlet operator adjointness, interior SPD Schur, and 2D splu oracle."""
        prob = build_stiff_su_olson_problem(
            regime="heterogeneous",
            nx=25,
            dt=0.5,
            epsilon=50.0,
            sigma_slab=1e3,
            spatial_dim="2d",
        )
        v = jax.random.normal(jax.random.PRNGKey(21), (prob.size,), dtype=jnp.float64)
        w = jax.random.normal(jax.random.PRNGKey(22), (prob.size,), dtype=jnp.float64)
        lhs = float(jnp.vdot(w, prob.apply_A(v)))
        rhs = float(jnp.vdot(prob.apply_AT(w), v))
        self.assertLess(abs(lhs - rhs) / max(abs(lhs), abs(rhs), 1.0), 1e-13)

        oracle = make_exact_schur_oracle_spec(prob)
        res = solve_right_gmres_scipy(
            prob.apply_A, oracle.apply_fn, prob.rhs, rtol=1e-10, is_jittable=oracle.is_jittable
        )
        self.assertTrue(res.converged)
        self.assertLessEqual(res.iterations, 2)

        n = prob.block_size
        eye_n = np.eye(n)
        S_dense = np.column_stack(
            [np.asarray(prob.apply_S(jnp.asarray(eye_n[:, j]))) for j in range(n)]
        )
        interior = ~np.asarray(prob.dirichlet_mask)
        S_II = S_dense[np.ix_(interior, interior)]
        self.assertLess(float(np.max(np.abs(S_II - S_II.T))), 1e-11)
        eigs = np.linalg.eigvals(S_dense / np.asarray(prob.schur_diag)[:, None])
        self.assertLess(float(np.max(np.abs(eigs.imag))), 1e-11)
        self.assertGreater(float(np.min(eigs.real)), 0.0)
        self.assertLessEqual(float(np.max(eigs.real)), 2.0 + 1e-12)

    def test_2d_adjoint_gradient_and_transfer(self) -> None:
        """Verify 2D discrete adjoint gradient, dense positivity, and 33x33 -> 65x65 transfer."""
        prob_grad = build_stiff_su_olson_problem(
            regime="heterogeneous",
            nx=33,
            dt=0.5,
            epsilon=20.0,
            sigma_slab=500.0,
            spatial_dim="2d",
        )
        probes = generate_probe_rhs_batch(prob_grad, num_smooth_modes=2, num_random_probes=2)
        K = 4

        def batch_loss(theta_vec: jax.Array) -> jax.Array:
            params = pack_params(theta_vec, K, learn_coupling=True)

            def apply_P(v, p):
                return apply_shifted_chebyshev_schur(v, p, prob_grad)

            losses = jax.vmap(
                lambda b: fixed_right_gmres(prob_grad.apply_A, apply_P, params, b, m=6)[2]
            )(probes)
            return jnp.mean(losses)

        vg = jax.jit(jax.value_and_grad(batch_loss))
        theta_test = jnp.array([0.9, 0.6, 0.3, 0.1, 0.95, 1.05], dtype=jnp.float64)
        report = verify_adjoint_gradient(vg, theta_test)
        self.assertLess(report["rel_error"], 1e-6)
        for ratio in report["taylor_ratios"]:
            self.assertGreater(ratio, 3.7)

        prob_train = build_stiff_su_olson_problem(
            regime="heterogeneous",
            nx=33,
            dt=1.0,
            epsilon=100.0,
            sigma_slab=1e4,
            spatial_dim="2d",
        )
        opt_res = optimize_adjoint_preconditioner(
            prob_train, K=6, m_gmres=12, init_mode="diag", learn_coupling=False
        )
        self.assertLess(opt_res.final_loss, opt_res.initial_loss)

        lam_dense = np.linspace(0.0, 2.0, 4001)
        q_vals = np.polynomial.chebyshev.chebval(
            1.0 - lam_dense, np.asarray(opt_res.params["poly_coeffs"])
        )
        self.assertGreater(float(np.min(q_vals)), 0.0)

        prob_test = build_stiff_su_olson_problem(
            regime="heterogeneous",
            nx=65,
            dt=1.0,
            epsilon=100.0,
            sigma_slab=1e4,
            spatial_dim="2d",
        )
        transferred = make_parameterized_schur_spec(
            "adjoint-transfer-2d", prob_test, opt_res.params
        )
        specs = [
            make_local_block_spec(prob_test),
            make_jacobi_schur_spec(prob_test, K=6, omega=2.0 / 3.0),
            transferred,
        ]
        _sw, rows = evaluate_preconditioners(
            prob_test, specs, rtol=1e-8, maxiter=500, run_jax_gmres=False
        )
        by_name = {r.method: r.scipy_res for r in rows}

        self.assertTrue(by_name["adjoint-transfer-2d"].converged)
        self.assertLess(
            by_name["adjoint-transfer-2d"].iterations,
            by_name["local-block"].iterations,
        )
        self.assertLess(
            by_name["adjoint-transfer-2d"].iterations,
            by_name["jacobi-schur (K=6, w=0.67)"].iterations,
        )
        self.assertLess(
            by_name["adjoint-transfer-2d"].total_work_units,
            by_name["jacobi-schur (K=6, w=0.67)"].total_work_units,
        )

    def test_neumann_and_spai_adjoint_gradients_and_transfer(self) -> None:
        """Verify reverse-mode AD gradients, O(h^2) Taylor ratios, and mesh transfer for Neumann & SPAI."""
        from adjoint_test.preconditioners import (
            apply_neumann_schur,
            apply_spai_schur,
            compute_spai_cell_features,
        )

        prob_grad = build_stiff_su_olson_problem(
            regime="heterogeneous", nx=33, ny=4, dt=0.5, epsilon=20.0, sigma_slab=500.0
        )
        probes = generate_probe_rhs_batch(prob_grad, num_smooth_modes=2, num_random_probes=2)
        K = 4

        # 1. Neumann gradient verification
        def neumann_loss(theta_vec: jax.Array) -> jax.Array:
            params = pack_params(theta_vec, K, learn_coupling=False, normalize_c0=True, family="neumann")
            losses = jax.vmap(
                lambda b: fixed_right_gmres(
                    prob_grad.apply_A,
                    lambda v, p: apply_neumann_schur(v, p, prob_grad),
                    params,
                    b,
                    m=6,
                )[2]
            )(probes)
            return jnp.mean(losses)

        vg_n = jax.jit(jax.value_and_grad(neumann_loss))
        rep_n = verify_adjoint_gradient(
            vg_n, jnp.array([0.5, 0.3, 0.1], dtype=jnp.float64), h_fd=1.0e-5
        )
        self.assertLess(rep_n["rel_error"], 1e-5)
        for ratio in rep_n["taylor_ratios"]:
            self.assertGreater(ratio, 3.7)

        # 2. SPAI gradient verification
        gamma_g, alpha_sq_g = compute_spai_cell_features(prob_grad)

        def spai_loss(theta_vec: jax.Array) -> jax.Array:
            params = pack_params(theta_vec, K, learn_coupling=False, normalize_c0=True, family="spai")
            losses = jax.vmap(
                lambda b: fixed_right_gmres(
                    prob_grad.apply_A,
                    lambda v, p: apply_spai_schur(v, p, prob_grad, gamma_g, alpha_sq_g),
                    params,
                    b,
                    m=6,
                )[2]
            )(probes)
            return jnp.mean(losses)

        vg_s = jax.jit(jax.value_and_grad(spai_loss))
        rep_s = verify_adjoint_gradient(
            vg_s, jnp.array([0.5, 0.3, 0.1, -0.2, 0.2], dtype=jnp.float64), h_fd=1.0e-5
        )
        self.assertLess(rep_s["rel_error"], 1e-5)
        for ratio in rep_s["taylor_ratios"]:
            self.assertGreater(ratio, 3.65)
        self.assertGreater(rep_s["taylor_ratios"][-1], 3.85)

        # 3. Train on nx=49 and transfer to nx=129 for both Neumann and SPAI
        prob_train = build_stiff_su_olson_problem(
            regime="heterogeneous", nx=49, ny=4, dt=1.0, epsilon=100.0, sigma_slab=1e4
        )
        opt_neum = optimize_adjoint_preconditioner(
            prob_train, K=6, m_gmres=10, init_mode="diag", family="neumann"
        )
        opt_spai = optimize_adjoint_preconditioner(
            prob_train, K=6, m_gmres=10, init_mode="diag", family="spai"
        )
        self.assertLess(opt_neum.final_loss, opt_neum.initial_loss)
        self.assertLess(opt_spai.final_loss, opt_spai.initial_loss)

        prob_test = build_stiff_su_olson_problem(
            regime="heterogeneous", nx=129, ny=4, dt=1.0, epsilon=100.0, sigma_slab=1e4
        )
        trans_neum = make_parameterized_schur_spec(
            "transfer-schur-neumann", prob_test, opt_neum.params, family="neumann"
        )
        trans_spai = make_parameterized_schur_spec(
            "transfer-schur-spai", prob_test, opt_spai.params, family="spai"
        )
        specs = [
            make_local_block_spec(prob_test),
            make_jacobi_schur_spec(prob_test, K=6, omega=2.0 / 3.0),
            trans_neum,
            trans_spai,
        ]
        _sw, rows = evaluate_preconditioners(
            prob_test, specs, rtol=1e-8, maxiter=500, run_jax_gmres=False
        )
        by_name = {r.method: r.scipy_res for r in rows}
        self.assertTrue(by_name["transfer-schur-neumann"].converged)
        self.assertTrue(by_name["transfer-schur-spai"].converged)
        self.assertLess(
            by_name["transfer-schur-neumann"].iterations,
            by_name["jacobi-schur (K=6, w=0.67)"].iterations,
        )
        self.assertLess(
            by_name["transfer-schur-spai"].iterations,
            by_name["jacobi-schur (K=6, w=0.67)"].iterations,
        )

    def test_three_gradient_methods_fwd_bwd_discrete_adjoint(self) -> None:
        """Verify exact parity of Forward AD, Reverse AD, and Explicit Discrete Adjoint."""
        prob = build_stiff_su_olson_problem(
            regime="heterogeneous", nx=33, ny=4, dt=0.5, epsilon=50.0, sigma_slab=1e3
        )
        # 1. Exact algebraic transpose <w, M^{-1} v> == <M^{-T} w, v> including boundary cells
        poly = jnp.array([1.0, 0.72, 0.38, 0.14, 0.04], dtype=jnp.float64)
        v = jax.random.normal(jax.random.PRNGKey(31), (prob.size,), dtype=jnp.float64)
        w = jax.random.normal(jax.random.PRNGKey(32), (prob.size,), dtype=jnp.float64)
        mv, modes = apply_shifted_chebyshev_schur_with_basis(v, poly, prob)
        mt_w, _ = apply_shifted_chebyshev_schur_transpose_and_grad(w, poly, modes, prob)
        ip1 = float(jnp.vdot(w, mv))
        ip2 = float(jnp.vdot(mt_w, v))
        self.assertLess(abs(ip1 - ip2) / max(abs(ip1), 1.0), 1e-13)

        # 2. Loss and gradient agreement across 'fwd', 'bwd', and 'discrete_adjoint'
        probes = generate_probe_rhs_batch(prob, num_smooth_modes=2, num_random_probes=2)
        K = 4
        m_gmres = 3
        theta_test = jnp.array([0.75, 0.42, 0.18], dtype=jnp.float64)

        _, _, vg_fwd = build_loss_and_grad_fn(prob, K=K, m_gmres=m_gmres, probes=probes, grad_mode="fwd")
        _, _, vg_bwd = build_loss_and_grad_fn(prob, K=K, m_gmres=m_gmres, probes=probes, grad_mode="bwd")
        _, _, vg_da = build_loss_and_grad_fn(
            prob, K=K, m_gmres=m_gmres, probes=probes, grad_mode="discrete_adjoint"
        )

        l_fwd, g_fwd = vg_fwd(theta_test)
        l_bwd, g_bwd = vg_bwd(theta_test)
        l_da, g_da = vg_da(theta_test)

        self.assertLess(abs(float(l_fwd - l_bwd)), 1e-11)
        self.assertLess(abs(float(l_da - l_bwd)), 1e-11)
        g_norm = max(float(jnp.linalg.norm(g_bwd)), 1e-12)
        self.assertLess(float(jnp.linalg.norm(g_fwd - g_bwd)) / g_norm, 1e-9)
        self.assertLess(float(jnp.linalg.norm(g_da - g_bwd)) / g_norm, 1e-7)

        # 3. End-to-end L-BFGS-B optimization parity across all three methods
        opt_fwd = optimize_adjoint_preconditioner(
            prob, K=K, m_gmres=6, probes=probes, grad_mode="fwd"
        )
        opt_bwd = optimize_adjoint_preconditioner(
            prob, K=K, m_gmres=6, probes=probes, grad_mode="bwd"
        )
        opt_da = optimize_adjoint_preconditioner(
            prob, K=K, m_gmres=6, probes=probes, grad_mode="discrete_adjoint"
        )
        self.assertLess(abs(opt_fwd.final_loss - opt_bwd.final_loss), 1e-7)
        self.assertLess(abs(opt_da.final_loss - opt_bwd.final_loss), 1e-7)


if __name__ == "__main__":
    unittest.main(verbosity=2)

