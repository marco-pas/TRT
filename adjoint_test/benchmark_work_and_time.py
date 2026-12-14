"""Total Work and Wall-Clock Time benchmarks for adjoint-optimized Su-Olson solvers.

Follows the Total Work / Total Time benchmarking rule:
1. Measure empirical cost ratio ``c_S = time(apply_S) / time(apply_A)`` directly
   so inner Schur sweeps are weighted accurately relative to full outer matvecs.
2. Track outer GMRES iterations, inner diffusion sweeps ``S``, total equivalent
   operator Work Units (WUs), AND actual wall-clock solve times in BOTH:
   - SciPy Right-GMRES (integrated via ``solve_krylov``)
   - Pure-JAX device-resident Right-GMRES (``solve_right_gmres_jax``, zero host copy)
3. Evaluate zero-shot generalization across mesh sizes (``nx=65 -> nx=257``) and
   unseen source profiles.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .optimize_preconditioner import (
    AdjointOptimizationResult,
    optimize_adjoint_preconditioner,
)
from .preconditioners import (
    PreconditionerSpec,
    make_chebyshev_schur_spec,
    make_diag_schur_spec,
    make_exact_schur_oracle_spec,
    make_jacobi_schur_spec,
    make_local_block_spec,
    make_neumann_schur_spec,
    make_parameterized_schur_spec,
    make_spai_schur_spec,
    make_unpreconditioned_spec,
)
from .right_gmres import (
    GMRESBenchmarkResult,
    solve_right_gmres_jax,
    solve_right_gmres_scipy,
)
from .stiff_su_olson import LinearSuOlsonProblem, build_stiff_su_olson_problem


@dataclass(frozen=True)
class BenchmarkRow:
    method: str
    scipy_res: GMRESBenchmarkResult
    jax_res: GMRESBenchmarkResult | None


def _median_call_time_s(fn, x: jax.Array, repeats: int = 400, trials: int = 5) -> float:
    _ = jax.block_until_ready(fn(x))
    samples = []
    for _ in range(trials):
        t0 = time.perf_counter()
        out = x
        for _ in range(repeats):
            out = fn(x)
        _ = jax.block_until_ready(out)
        samples.append((time.perf_counter() - t0) / repeats)
    return float(np.median(samples))


def measure_sweep_cost_weight(
    problem: LinearSuOlsonProblem,
    repeats: int = 400,
) -> float:
    """Empirical marginal fused XLA cost ``(t(A P_6) - t(A P_1)) / (5 * t(A))`` per S sweep.

    Timing fused ``apply_A(apply_P(v))`` inside XLA measures actual in-situ compute cost
    rather than standalone Python-to-JAX dispatch overhead per ``apply_S`` call.
    """
    u2 = jnp.ones(problem.size, dtype=jnp.float64)
    p1 = make_diag_schur_spec(problem).apply_fn
    p6 = make_jacobi_schur_spec(problem, K=6).apply_fn
    ap1 = jax.jit(lambda v: problem.apply_A(p1(v)))
    ap6 = jax.jit(lambda v: problem.apply_A(p6(v)))

    t_A = _median_call_time_s(problem.apply_A, u2, repeats=repeats)
    t_AP1 = _median_call_time_s(ap1, u2, repeats=repeats)
    t_AP6 = _median_call_time_s(ap6, u2, repeats=repeats)

    marginal = (t_AP6 - t_AP1) / (5.0 * max(t_A, 1e-12))
    # Clamp at small positive compute floor in case CPU L1 cache effects mask small differences
    return float(max(marginal, 0.05))


def evaluate_preconditioners(
    problem: LinearSuOlsonProblem,
    specs: list[PreconditionerSpec],
    rtol: float = 1.0e-8,
    restart: int = 50,
    maxiter: int = 600,
    run_jax_gmres: bool = True,
) -> tuple[float, list[BenchmarkRow]]:
    """Run all preconditioner specs under SciPy and pure-JAX Right-GMRES."""
    sweep_weight = measure_sweep_cost_weight(problem)
    rows: list[BenchmarkRow] = []

    for spec in specs:
        # Run an untimed warmup pass for fast methods (< 150ms) to stabilize CPU timing
        scipy_res = solve_right_gmres_scipy(
            problem.apply_A,
            spec.apply_fn,
            problem.rhs,
            rtol=rtol,
            restart=restart,
            maxiter=maxiter,
            inner_sweeps_per_iter=spec.inner_sweeps_per_iter,
            sweep_cost_weight=sweep_weight,
            use_repo_krylov=(spec.apply_fn is not None and spec.is_jittable),
            is_jittable=spec.is_jittable,
        )
        if scipy_res.wall_time_ms < 150.0:
            samples = [scipy_res]
            for _ in range(2):
                samples.append(
                    solve_right_gmres_scipy(
                        problem.apply_A,
                        spec.apply_fn,
                        problem.rhs,
                        rtol=rtol,
                        restart=restart,
                        maxiter=maxiter,
                        inner_sweeps_per_iter=spec.inner_sweeps_per_iter,
                        sweep_cost_weight=sweep_weight,
                        use_repo_krylov=(spec.apply_fn is not None and spec.is_jittable),
                        is_jittable=spec.is_jittable,
                    )
                )
            scipy_res = min(samples, key=lambda r: r.wall_time_ms)

        jax_res = None
        if run_jax_gmres and spec.is_jittable:
            max_restarts = max(1, (maxiter + restart - 1) // restart)
            jax_res = solve_right_gmres_jax(
                problem.apply_A,
                spec.apply_fn,
                problem.rhs,
                rtol=rtol,
                restart=restart,
                max_restarts=max_restarts,
                inner_sweeps_per_iter=spec.inner_sweeps_per_iter,
                sweep_cost_weight=sweep_weight,
                stabilize_fast_timing=True,
            )

        rows.append(BenchmarkRow(method=spec.name, scipy_res=scipy_res, jax_res=jax_res))

    return sweep_weight, rows


def print_benchmark_table(
    title: str,
    sweep_weight: float,
    rows: list[BenchmarkRow],
) -> None:
    print("\n" + "=" * 120)
    print(f"BENCHMARK: {title}  |  Marginal Fused Sweep Cost (S / A) = {sweep_weight:.3f} WU")
    print("=" * 120)
    header = (
        f"{'Method':<34} | {'Conv':^4} | {'Iters':>6} | {'A-Ops':>6} | {'S-Ops':>6} | "
        f"{'Work (WU)':>9} | {'SciPy Time':>10} | {'JAX Time':>10} | {'Rel Res':>10}"
    )
    print(header)
    print("-" * len(header))
    for row in rows:
        sr = row.scipy_res
        jr = row.jax_res
        conv_s = "YES" if sr.converged else "NO"
        jax_t_s = f"{jr.wall_time_ms:8.2f}ms" if jr is not None else "    N/A   "
        print(
            f"{row.method:<34} | {conv_s:^4} | {sr.iterations:6d} | {sr.matvecs_A:6d} | "
            f"{sr.inner_sweeps_S:6d} | {sr.total_work_units:9.1f} | {sr.wall_time_ms:8.2f}ms | "
            f"{jax_t_s:>10} | {sr.rel_residual:10.2e}"
        )


def run_all_benchmarks(K: int = 6) -> dict[str, object]:
    """Run Regime 1 (uniform), Regime 2 (heterogeneous), and zero-shot grid transfer."""
    # 1. Uniform Stiff Su-Olson (uses SuOlsonLinearModel directly)
    prob_uniform = build_stiff_su_olson_problem(
        regime="uniform",
        nx=257,
        ny=8,
        dt=2.0,
        epsilon=100.0,
    )
    opt_u4: AdjointOptimizationResult = optimize_adjoint_preconditioner(
        prob_uniform, K=4, m_gmres=16, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_u6: AdjointOptimizationResult = optimize_adjoint_preconditioner(
        prob_uniform, K=K, m_gmres=16, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_u_neum: AdjointOptimizationResult = optimize_adjoint_preconditioner(
        prob_uniform, K=K, m_gmres=16, init_mode="diag", learn_coupling=False, family="neumann"
    )
    opt_u_spai: AdjointOptimizationResult = optimize_adjoint_preconditioner(
        prob_uniform, K=K, m_gmres=16, init_mode="diag", learn_coupling=False, family="spai"
    )
    print(
        f"[Uniform Cheb K=4] time={opt_u4.optimization_time_s:.2f}s | loss {opt_u4.initial_loss:.3f} -> {opt_u4.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_u4.params['poly_coeffs']), 4)}"
    )
    print(
        f"[Uniform Cheb K={K}] time={opt_u6.optimization_time_s:.2f}s | loss {opt_u6.initial_loss:.3f} -> {opt_u6.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_u6.params['poly_coeffs']), 4)}"
    )
    print(
        f"[Uniform Neum K={K}] time={opt_u_neum.optimization_time_s:.2f}s | loss {opt_u_neum.initial_loss:.3f} -> {opt_u_neum.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_u_neum.params['poly_coeffs']), 4)}"
    )
    print(
        f"[Uniform SPAI K={K}] time={opt_u_spai.optimization_time_s:.2f}s | loss {opt_u_spai.initial_loss:.3f} -> {opt_u_spai.final_loss:.3f} | "
        f"frob={float(opt_u_spai.params['spai_frob']):.3f}, gam={float(opt_u_spai.params['spai_gamma']):.3f} | "
        f"coeffs={np.round(np.asarray(opt_u_spai.params['poly_coeffs']), 4)}"
    )

    specs_uniform = [
        make_unpreconditioned_spec(),
        make_local_block_spec(prob_uniform),
        make_diag_schur_spec(prob_uniform),
        make_jacobi_schur_spec(prob_uniform, K=K, omega=2.0 / 3.0),
        make_neumann_schur_spec(prob_uniform, K=K),
        make_spai_schur_spec(prob_uniform, K=K),
        make_chebyshev_schur_spec(prob_uniform, K=K),
        opt_u4.preconditioner,
        opt_u6.preconditioner,
        opt_u_neum.preconditioner,
        opt_u_spai.preconditioner,
        make_exact_schur_oracle_spec(prob_uniform),
    ]
    sw_u, rows_u = evaluate_preconditioners(prob_uniform, specs_uniform)
    print_benchmark_table("1. Uniform Stiff Su-Olson (nx=257, dt=2.0, eps=100)", sw_u, rows_u)

    # 2. Heterogeneous Multi-Region Stiff Su-Olson (thin + optically thick slab sigma=1e4)
    prob_het = build_stiff_su_olson_problem(
        regime="heterogeneous",
        nx=129,
        ny=8,
        dt=1.0,
        epsilon=100.0,
        sigma_bg=1.0,
        sigma_slab=1.0e4,
        slab_half_width=1.5,
    )
    opt_h4 = optimize_adjoint_preconditioner(
        prob_het, K=4, m_gmres=14, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_h6 = optimize_adjoint_preconditioner(
        prob_het, K=K, m_gmres=14, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_h_neum = optimize_adjoint_preconditioner(
        prob_het, K=K, m_gmres=14, init_mode="diag", learn_coupling=False, family="neumann"
    )
    opt_h_spai = optimize_adjoint_preconditioner(
        prob_het, K=K, m_gmres=14, init_mode="diag", learn_coupling=False, family="spai"
    )
    print(
        f"\n[Heterog Cheb K=4] time={opt_h4.optimization_time_s:.2f}s | loss {opt_h4.initial_loss:.3f} -> {opt_h4.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_h4.params['poly_coeffs']), 4)}"
    )
    print(
        f"[Heterog Cheb K={K}] time={opt_h6.optimization_time_s:.2f}s | loss {opt_h6.initial_loss:.3f} -> {opt_h6.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_h6.params['poly_coeffs']), 4)}"
    )
    print(
        f"[Heterog Neum K={K}] time={opt_h_neum.optimization_time_s:.2f}s | loss {opt_h_neum.initial_loss:.3f} -> {opt_h_neum.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_h_neum.params['poly_coeffs']), 4)}"
    )
    print(
        f"[Heterog SPAI K={K}] time={opt_h_spai.optimization_time_s:.2f}s | loss {opt_h_spai.initial_loss:.3f} -> {opt_h_spai.final_loss:.3f} | "
        f"frob={float(opt_h_spai.params['spai_frob']):.3f}, gam={float(opt_h_spai.params['spai_gamma']):.3f} | "
        f"coeffs={np.round(np.asarray(opt_h_spai.params['poly_coeffs']), 4)}"
    )

    specs_het = [
        make_unpreconditioned_spec(),
        make_local_block_spec(prob_het),
        make_diag_schur_spec(prob_het),
        make_jacobi_schur_spec(prob_het, K=K, omega=2.0 / 3.0),
        make_neumann_schur_spec(prob_het, K=K),
        make_spai_schur_spec(prob_het, K=K),
        make_chebyshev_schur_spec(prob_het, K=K),
        opt_h4.preconditioner,
        opt_h6.preconditioner,
        opt_h_neum.preconditioner,
        opt_h_spai.preconditioner,
        make_exact_schur_oracle_spec(prob_het),
    ]
    sw_h, rows_h = evaluate_preconditioners(prob_het, specs_het)
    print_benchmark_table(
        "2. Heterogeneous Stiff Su-Olson (nx=129, dt=1.0, sigma=[1, 1e4], eps=100)", sw_h, rows_h
    )

    # 3. Zero-Shot Grid-Size Transfer: Train on COARSE grid (nx=65) -> Test on FINE grid (nx=257)
    prob_coarse = build_stiff_su_olson_problem(
        regime="heterogeneous",
        nx=65,
        ny=8,
        dt=1.0,
        epsilon=100.0,
        sigma_bg=1.0,
        sigma_slab=1.0e4,
    )
    prob_fine = build_stiff_su_olson_problem(
        regime="heterogeneous",
        nx=257,
        ny=8,
        dt=1.0,
        epsilon=100.0,
        sigma_bg=1.0,
        sigma_slab=1.0e4,
    )
    opt_coarse_cheb = optimize_adjoint_preconditioner(
        prob_coarse, K=K, m_gmres=12, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_coarse_neum = optimize_adjoint_preconditioner(
        prob_coarse, K=K, m_gmres=12, init_mode="diag", learn_coupling=False, family="neumann"
    )
    opt_coarse_spai = optimize_adjoint_preconditioner(
        prob_coarse, K=K, m_gmres=12, init_mode="diag", learn_coupling=False, family="spai"
    )
    print(
        f"\n[Coarse nx=65 Cheb K={K}] time={opt_coarse_cheb.optimization_time_s:.2f}s | "
        f"loss {opt_coarse_cheb.initial_loss:.3f} -> {opt_coarse_cheb.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_coarse_cheb.params['poly_coeffs']), 4)}"
    )
    print(
        f"[Coarse nx=65 Neum K={K}] time={opt_coarse_neum.optimization_time_s:.2f}s | "
        f"loss {opt_coarse_neum.initial_loss:.3f} -> {opt_coarse_neum.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_coarse_neum.params['poly_coeffs']), 4)}"
    )
    print(
        f"[Coarse nx=65 SPAI K={K}] time={opt_coarse_spai.optimization_time_s:.2f}s | "
        f"loss {opt_coarse_spai.initial_loss:.3f} -> {opt_coarse_spai.final_loss:.3f} | "
        f"frob={float(opt_coarse_spai.params['spai_frob']):.3f}, gam={float(opt_coarse_spai.params['spai_gamma']):.3f} | "
        f"coeffs={np.round(np.asarray(opt_coarse_spai.params['poly_coeffs']), 4)}"
    )
    transferred_cheb = make_parameterized_schur_spec(
        "transfer-schur-cheb (65->257)", prob_fine, opt_coarse_cheb.params, family="chebyshev"
    )
    transferred_neum = make_parameterized_schur_spec(
        "transfer-schur-neumann (65->257)", prob_fine, opt_coarse_neum.params, family="neumann"
    )
    transferred_spai = make_parameterized_schur_spec(
        "transfer-schur-spai (65->257)", prob_fine, opt_coarse_spai.params, family="spai"
    )
    specs_transfer = [
        make_local_block_spec(prob_fine),
        make_diag_schur_spec(prob_fine),
        make_jacobi_schur_spec(prob_fine, K=K, omega=2.0 / 3.0),
        make_neumann_schur_spec(prob_fine, K=K),
        make_spai_schur_spec(prob_fine, K=K),
        make_chebyshev_schur_spec(prob_fine, K=K),
        transferred_cheb,
        transferred_neum,
        transferred_spai,
        make_exact_schur_oracle_spec(prob_fine),
    ]
    sw_t, rows_t = evaluate_preconditioners(prob_fine, specs_transfer)
    print_benchmark_table(
        "3. Zero-Shot Mesh Transfer (Trained on nx=65 -> Evaluated on nx=257)", sw_t, rows_t
    )

    return {
        "uniform": (opt_u6, sw_u, rows_u),
        "heterogeneous": (opt_h6, sw_h, rows_h),
        "transfer": (opt_coarse_cheb, sw_t, rows_t),
    }


def run_2d_benchmarks(K: int = 6) -> dict[str, object]:
    """Run true 2D (nx x nx, Dirichlet-Dirichlet) benchmarks with the same grid sizes."""
    # 1. 2D Uniform Stiff Su-Olson (257x257 = 66,049 cells / 132,098 DOFs)
    prob_u2d = build_stiff_su_olson_problem(
        regime="uniform",
        nx=257,
        dt=2.0,
        epsilon=100.0,
        spatial_dim="2d",
    )
    opt_u4 = optimize_adjoint_preconditioner(
        prob_u2d, K=4, m_gmres=16, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_u6 = optimize_adjoint_preconditioner(
        prob_u2d, K=K, m_gmres=16, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_u2d_neum = optimize_adjoint_preconditioner(
        prob_u2d, K=K, m_gmres=16, init_mode="diag", learn_coupling=False, family="neumann"
    )
    opt_u2d_spai = optimize_adjoint_preconditioner(
        prob_u2d, K=K, m_gmres=16, init_mode="diag", learn_coupling=False, family="spai"
    )
    print(
        f"[2D Uniform Cheb K=4] time={opt_u4.optimization_time_s:.2f}s | loss {opt_u4.initial_loss:.3f} -> {opt_u4.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_u4.params['poly_coeffs']), 4)}"
    )
    print(
        f"[2D Uniform Cheb K={K}] time={opt_u6.optimization_time_s:.2f}s | loss {opt_u6.initial_loss:.3f} -> {opt_u6.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_u6.params['poly_coeffs']), 4)}"
    )
    print(
        f"[2D Uniform Neum K={K}] time={opt_u2d_neum.optimization_time_s:.2f}s | loss {opt_u2d_neum.initial_loss:.3f} -> {opt_u2d_neum.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_u2d_neum.params['poly_coeffs']), 4)}"
    )
    print(
        f"[2D Uniform SPAI K={K}] time={opt_u2d_spai.optimization_time_s:.2f}s | loss {opt_u2d_spai.initial_loss:.3f} -> {opt_u2d_spai.final_loss:.3f} | "
        f"frob={float(opt_u2d_spai.params['spai_frob']):.3f}, gam={float(opt_u2d_spai.params['spai_gamma']):.3f} | "
        f"coeffs={np.round(np.asarray(opt_u2d_spai.params['poly_coeffs']), 4)}"
    )

    specs_u2d = [
        make_unpreconditioned_spec(),
        make_local_block_spec(prob_u2d),
        make_diag_schur_spec(prob_u2d),
        make_jacobi_schur_spec(prob_u2d, K=K, omega=2.0 / 3.0),
        make_neumann_schur_spec(prob_u2d, K=K),
        make_spai_schur_spec(prob_u2d, K=K),
        make_chebyshev_schur_spec(prob_u2d, K=K),
        opt_u4.preconditioner,
        opt_u6.preconditioner,
        opt_u2d_neum.preconditioner,
        opt_u2d_spai.preconditioner,
        make_exact_schur_oracle_spec(prob_u2d),
    ]
    sw_u2d, rows_u2d = evaluate_preconditioners(prob_u2d, specs_u2d, maxiter=1000)
    print_benchmark_table(
        "2D-1. Uniform Stiff Su-Olson (257x257, dt=2.0, eps=100)", sw_u2d, rows_u2d
    )

    # 2. 2D Heterogeneous Stiff Su-Olson (129x129 = 16,641 cells / 33,282 DOFs, central 2D block sigma=1e4)
    prob_h2d = build_stiff_su_olson_problem(
        regime="heterogeneous",
        nx=129,
        dt=1.0,
        epsilon=100.0,
        sigma_bg=1.0,
        sigma_slab=1.0e4,
        slab_half_width=1.5,
        spatial_dim="2d",
    )
    opt_h4 = optimize_adjoint_preconditioner(
        prob_h2d, K=4, m_gmres=14, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_h6 = optimize_adjoint_preconditioner(
        prob_h2d, K=K, m_gmres=14, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_h2d_neum = optimize_adjoint_preconditioner(
        prob_h2d, K=K, m_gmres=14, init_mode="diag", learn_coupling=False, family="neumann"
    )
    opt_h2d_spai = optimize_adjoint_preconditioner(
        prob_h2d, K=K, m_gmres=14, init_mode="diag", learn_coupling=False, family="spai"
    )
    print(
        f"\n[2D Heterog Cheb K=4] time={opt_h4.optimization_time_s:.2f}s | loss {opt_h4.initial_loss:.3f} -> {opt_h4.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_h4.params['poly_coeffs']), 4)}"
    )
    print(
        f"[2D Heterog Cheb K={K}] time={opt_h6.optimization_time_s:.2f}s | loss {opt_h6.initial_loss:.3f} -> {opt_h6.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_h6.params['poly_coeffs']), 4)}"
    )
    print(
        f"[2D Heterog Neum K={K}] time={opt_h2d_neum.optimization_time_s:.2f}s | loss {opt_h2d_neum.initial_loss:.3f} -> {opt_h2d_neum.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_h2d_neum.params['poly_coeffs']), 4)}"
    )
    print(
        f"[2D Heterog SPAI K={K}] time={opt_h2d_spai.optimization_time_s:.2f}s | loss {opt_h2d_spai.initial_loss:.3f} -> {opt_h2d_spai.final_loss:.3f} | "
        f"frob={float(opt_h2d_spai.params['spai_frob']):.3f}, gam={float(opt_h2d_spai.params['spai_gamma']):.3f} | "
        f"coeffs={np.round(np.asarray(opt_h2d_spai.params['poly_coeffs']), 4)}"
    )

    specs_h2d = [
        make_unpreconditioned_spec(),
        make_local_block_spec(prob_h2d),
        make_diag_schur_spec(prob_h2d),
        make_jacobi_schur_spec(prob_h2d, K=K, omega=2.0 / 3.0),
        make_neumann_schur_spec(prob_h2d, K=K),
        make_spai_schur_spec(prob_h2d, K=K),
        make_chebyshev_schur_spec(prob_h2d, K=K),
        opt_h4.preconditioner,
        opt_h6.preconditioner,
        opt_h2d_neum.preconditioner,
        opt_h2d_spai.preconditioner,
        make_exact_schur_oracle_spec(prob_h2d),
    ]
    sw_h2d, rows_h2d = evaluate_preconditioners(prob_h2d, specs_h2d, maxiter=800)
    print_benchmark_table(
        "2D-2. Heterogeneous Stiff Su-Olson (129x129, dt=1.0, sigma=[1, 1e4], eps=100)",
        sw_h2d,
        rows_h2d,
    )

    # 3. 2D Zero-Shot Grid Transfer: Train on 65x65 -> Test on 257x257
    prob_c2d = build_stiff_su_olson_problem(
        regime="heterogeneous",
        nx=65,
        dt=1.0,
        epsilon=100.0,
        sigma_bg=1.0,
        sigma_slab=1.0e4,
        spatial_dim="2d",
    )
    prob_f2d = build_stiff_su_olson_problem(
        regime="heterogeneous",
        nx=257,
        dt=1.0,
        epsilon=100.0,
        sigma_bg=1.0,
        sigma_slab=1.0e4,
        spatial_dim="2d",
    )
    opt_c2d_cheb = optimize_adjoint_preconditioner(
        prob_c2d, K=K, m_gmres=12, init_mode="diag", learn_coupling=False, family="chebyshev"
    )
    opt_c2d_neum = optimize_adjoint_preconditioner(
        prob_c2d, K=K, m_gmres=12, init_mode="diag", learn_coupling=False, family="neumann"
    )
    opt_c2d_spai = optimize_adjoint_preconditioner(
        prob_c2d, K=K, m_gmres=12, init_mode="diag", learn_coupling=False, family="spai"
    )
    print(
        f"\n[2D Coarse 65x65 Cheb K={K}] time={opt_c2d_cheb.optimization_time_s:.2f}s | "
        f"loss {opt_c2d_cheb.initial_loss:.3f} -> {opt_c2d_cheb.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_c2d_cheb.params['poly_coeffs']), 4)}"
    )
    print(
        f"[2D Coarse 65x65 Neum K={K}] time={opt_c2d_neum.optimization_time_s:.2f}s | "
        f"loss {opt_c2d_neum.initial_loss:.3f} -> {opt_c2d_neum.final_loss:.3f} | "
        f"coeffs={np.round(np.asarray(opt_c2d_neum.params['poly_coeffs']), 4)}"
    )
    print(
        f"[2D Coarse 65x65 SPAI K={K}] time={opt_c2d_spai.optimization_time_s:.2f}s | "
        f"loss {opt_c2d_spai.initial_loss:.3f} -> {opt_c2d_spai.final_loss:.3f} | "
        f"frob={float(opt_c2d_spai.params['spai_frob']):.3f}, gam={float(opt_c2d_spai.params['spai_gamma']):.3f} | "
        f"coeffs={np.round(np.asarray(opt_c2d_spai.params['poly_coeffs']), 4)}"
    )
    transferred_2d_cheb = make_parameterized_schur_spec(
        "transfer-schur-cheb (65x65->257x257)", prob_f2d, opt_c2d_cheb.params, family="chebyshev"
    )
    transferred_2d_neum = make_parameterized_schur_spec(
        "transfer-schur-neumann (65x65->257x257)", prob_f2d, opt_c2d_neum.params, family="neumann"
    )
    transferred_2d_spai = make_parameterized_schur_spec(
        "transfer-schur-spai (65x65->257x257)", prob_f2d, opt_c2d_spai.params, family="spai"
    )
    specs_t2d = [
        make_local_block_spec(prob_f2d),
        make_diag_schur_spec(prob_f2d),
        make_jacobi_schur_spec(prob_f2d, K=K, omega=2.0 / 3.0),
        make_neumann_schur_spec(prob_f2d, K=K),
        make_spai_schur_spec(prob_f2d, K=K),
        make_chebyshev_schur_spec(prob_f2d, K=K),
        transferred_2d_cheb,
        transferred_2d_neum,
        transferred_2d_spai,
        make_exact_schur_oracle_spec(prob_f2d),
    ]
    sw_t2d, rows_t2d = evaluate_preconditioners(prob_f2d, specs_t2d, maxiter=1000)
    print_benchmark_table(
        "2D-3. Zero-Shot Mesh Transfer (Trained on 65x65 -> Evaluated on 257x257)",
        sw_t2d,
        rows_t2d,
    )

    return {
        "uniform_2d": (opt_u6, sw_u2d, rows_u2d),
        "heterogeneous_2d": (opt_h6, sw_h2d, rows_h2d),
        "transfer_2d": (opt_c2d_cheb, sw_t2d, rows_t2d),
    }


def run_gradient_mode_comparison(K: int = 6, m_gmres: int = 14) -> dict[str, AdjointOptimizationResult]:
    """Compare Forward AD ('fwd'), Reverse AD ('bwd'), and Explicit Discrete Adjoint ('discrete_adjoint')."""
    prob = build_stiff_su_olson_problem(
        regime="heterogeneous",
        nx=129,
        ny=8,
        dt=1.0,
        epsilon=100.0,
        sigma_bg=1.0,
        sigma_slab=1.0e4,
        slab_half_width=1.5,
    )
    results: dict[str, AdjointOptimizationResult] = {}
    specs: list[PreconditionerSpec] = [
        make_local_block_spec(prob),
        make_chebyshev_schur_spec(prob, K=K),
    ]
    print("\n" + "=" * 105)
    print(f"GRADIENT METHOD COMPARISON (1D Heterogeneous Su-Olson, nx=129, K={K}, m={m_gmres})")
    print("=" * 105)
    for gmode in ("fwd", "bwd", "discrete_adjoint"):
        opt_r = optimize_adjoint_preconditioner(
            prob, K=K, m_gmres=m_gmres, init_mode="diag", family="chebyshev", grad_mode=gmode
        )
        results[gmode] = opt_r
        specs.append(opt_r.preconditioner)
        print(
            f"  {gmode:<18} | opt_time={opt_r.optimization_time_s:6.3f}s ({opt_r.num_evals:2d} evals) | "
            f"loss {opt_r.initial_loss:7.3f} -> {opt_r.final_loss:7.3f} | "
            f"coeffs={np.round(np.asarray(opt_r.params['poly_coeffs']), 4)}"
        )

    sw, rows = evaluate_preconditioners(prob, specs)
    print_benchmark_table("Online Solve Parity Across 3 Gradient Methods", sw, rows)
    return results


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Adjoint Su-Olson benchmarks (1D strip / 2D / grad-modes).")
    parser.add_argument(
        "--dim",
        choices=("1d", "2d", "grad-modes", "all"),
        default="all",
        help="Which benchmark suite to run (default: all).",
    )
    parser.add_argument("-K", type=int, default=6, help="Polynomial order K (default: 6).")
    args = parser.parse_args()

    if args.dim in ("grad-modes", "all"):
        run_gradient_mode_comparison(K=args.K)
    if args.dim in ("1d", "all"):
        run_all_benchmarks(K=args.K)
    if args.dim in ("2d", "all"):
        run_2d_benchmarks(K=args.K)
