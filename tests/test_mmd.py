"""Unit tests for the 4 Method of Manufactured Dynamics (MMD) benchmarks."""

from __future__ import annotations

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from trt_jfnk.benchmarks.mmd import MMDConfig, MMDProblem1D, SymbolicMMD
from trt_jfnk.solvers.krylov import KrylovOptions
from trt_jfnk.solvers.newton import NewtonOptions, newton_krylov
from trt_jfnk.solvers.scaling import ScalePolicy, build_scale_context


def test_mmd_symbolic_consistency():
    """Verify that all 4 dynamic manufactured fields are strictly positive, bounded, and periodic."""
    profiles = ["sinc", "super_gaussian", "tanh_ablation", "barenblatt"]
    x_test = np.linspace(0.0, 1.0, 128, endpoint=False)

    for p in profiles:
        config = MMDConfig(profile_type=p, v_peak=1.0)
        symbolic = SymbolicMMD(config)

        for t in [0.0, 0.05, 0.1]:
            E = symbolic.f_E_exact(x_test, t)
            T = symbolic.f_T_exact(x_test, t)
            phi = symbolic.f_phi(x_test, t)

            assert np.all(E >= config.E_cold * 0.99), f"[{p}] E non-positive at t={t}: min={E.min()}"
            assert np.all(T >= config.T_cold * 0.99), f"[{p}] T non-positive at t={t}: min={T.min()}"
            assert np.all(phi >= 0.0) and np.all(phi <= 1.05), f"[{p}] phi out of bounds [0, 1] at t={t}"

            # Check exact periodicity at endpoints
            assert abs(symbolic.f_phi(0.0, t) - symbolic.f_phi(1.0, t)) < 1e-12, f"[{p}] phi BC failure at t={t}"
            assert abs(symbolic.f_E_exact(0.0, t) - symbolic.f_E_exact(1.0, t)) / E.max() < 1e-12, f"[{p}] E BC failure at t={t}"
            assert abs(symbolic.f_T_exact(0.0, t) - symbolic.f_T_exact(1.0, t)) / T.max() < 1e-12, f"[{p}] T BC failure at t={t}"


def test_mmd_negative_diffusion_matches_jvp():
    """Verify that discrete periodic diffusion matrix matches JAX JVP."""
    problem = MMDProblem1D(nx=16, config=MMDConfig(profile_type="super_gaussian"))
    rng = np.random.RandomState(42)

    E_test = jnp.array(rng.uniform(1e4, 1e8, size=problem.nx))
    T_test = jnp.array(rng.uniform(10.0, 500.0, size=problem.nx))
    v_test = jnp.array(rng.uniform(-1e4, 1e4, size=problem.nx))

    action = jax.jvp(lambda E: problem.diffusion(E, T_test), (E_test,), (v_test,))[1]
    u = problem.pack(E_test, T_test)
    neg_L = problem.negative_diffusion_matrix(u)
    expected = -neg_L @ np.asarray(v_test)

    np.testing.assert_allclose(action, expected, rtol=1e-11, atol=1e-8)


def test_mmd_schur_preconditioner_inversion():
    """Verify that Schur complement preconditioner inverts the physical block Jacobian."""
    problem = MMDProblem1D(nx=16, config=MMDConfig(profile_type="tanh_ablation"))
    u = problem.initial()
    dt = 0.001
    context = build_scale_context(u, problem.size, ScalePolicy("state"))

    a, b, c, d = map(np.asarray, problem.local_blocks(u, dt))
    A = np.diag(a) + dt * problem.negative_diffusion_matrix(u).toarray()
    M = np.block([[A, np.diag(b)], [np.diag(c), np.diag(d)]])

    rhs = jnp.linspace(-1.0, 1.0, problem.total_size)
    prec_fn = problem.preconditioner(dt, kind="schur")(u, context)
    sol = prec_fn(rhs)

    scaled_rhs = np.asarray(context.residual_scale * rhs)
    unscaled_sol = np.linalg.solve(M, scaled_rhs)
    expected = jnp.asarray(unscaled_sol / np.asarray(context.state_scale))

    np.testing.assert_allclose(sol, expected, rtol=1e-9, atol=1e-9)


def test_mmd_newton_convergence():
    """Verify that JFNK with Schur preconditioner converges across dynamic steps."""
    problem = MMDProblem1D(nx=32, config=MMDConfig(profile_type="barenblatt", v_peak=1.0))
    dt = 0.001
    options = NewtonOptions(
        atol=1e-10,
        rtol=1e-8,
        krylov=KrylovOptions(rtol=1e-8, atol=1e-10, max_iterations=60),
    )

    state = problem.initial()

    for s in range(3):
        time_val = (s + 1) * dt
        old_state = state
        prec = problem.preconditioner(dt, kind="schur")
        res = newton_krylov(
            lambda u: problem.residual(u, old_state, dt, time_val),
            old_state,
            problem.size,
            ScalePolicy("state"),
            options,
            problem.admissible,
            prec,
        )
        assert res.converged, f"Newton failed at step {s + 1}"
        assert res.iterations <= 4, f"Expected <= 4 Newton iters, got {res.iterations}"
        state = res.state


if __name__ == "__main__":
    print("Running MMD unit tests on all 4 dynamic benchmarks...")
    test_mmd_symbolic_consistency()
    print("  [✓] test_mmd_symbolic_consistency passed (all 4 profiles)")
    test_mmd_negative_diffusion_matches_jvp()
    print("  [✓] test_mmd_negative_diffusion_matches_jvp passed")
    test_mmd_schur_preconditioner_inversion()
    print("  [✓] test_mmd_schur_preconditioner_inversion passed")
    test_mmd_newton_convergence()
    print("  [✓] test_mmd_newton_convergence passed")
    print("\nALL 4 DYNAMIC BENCHMARK UNIT TESTS PASSED SUCCESSFULLY!")
