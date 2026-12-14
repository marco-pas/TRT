#!/usr/bin/env python3
"""Compare Forward AD, Backward AD, and Explicit Discrete Adjoint on Nonlinear TRT (K=10).

Head-to-head comparison across 4 coordinate-scaled nonlinear TRT benchmarks:
  1. Perturbed Su-Olson (m = 3 + delta, coarse Nx=64 -> fine Nx=256)
  2. Non-Equilibrium Marshak Wave (Kramers T^-3 + Robin BC, coarse Nx=64 -> fine Nx=256)
  3. Stiff Multiscale MMS (12-order E, 9-order sigma_a, coarse Nx=96 -> fine Nx=256)
  4. 2D Heterogeneous Inclusion FV (2D Kramers + 1000x inclusion, 24x24 -> 64x64)

Compares at Chebyshev order K=10:
  - Baselines: local-block, diagSchur (K=1), jacobiSchur (K=10), chebSchur (K=10, Gersh), spluSchur
  - Learned 1: S-AD-fwdGMRES      (jax.jacfwd Forward AD through Givens Right-GMRES trajectory)
  - Learned 2: S-AD-backpropGMRES (jax.value_and_grad Reverse AD through Givens Right-GMRES trajectory)
  - Learned 3: S-AD-discAdjGMRES  (explicit hand-derived Right-GMRES Discrete Adjoint via J^T, M^{-T})
  - Learned 4: S-AD-discAdjDC     (explicit hand-derived Defect-Correction Discrete Adjoint via J^T, M^{-T})
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)

from trt_jfnk.benchmarks.fv_problems import FVProblem
from trt_jfnk.benchmarks.mms_stiff import StiffMMSConfig, StiffMMSProblem1D
from trt_jfnk.benchmarks.nonequilibrium_marshak import (
    NonequilibriumMarshakConfig,
    NonequilibriumMarshakProblem1D,
)
from trt_jfnk.benchmarks.perturbed_su_olson import (
    PerturbedSuOlsonConfig,
    PerturbedSuOlsonProblem1D,
)
from trt_jfnk.solvers.behavior_opt import (
    BehaviorOptResult,
    RightGMRESNewtonStats,
    calibrate_marginal_sweep_cost,
    collect_nonlinear_snapshots,
    optimize_chebyshev_behavior,
    optimize_chebyshev_discrete_adjoint,
    run_nonlinear_right_gmres_trajectory,
)
from trt_jfnk.solvers.scaling import ScalePolicy


def print_opt_summary(
    case_name: str,
    fwd: BehaviorOptResult,
    bp: BehaviorOptResult,
    da_gm: BehaviorOptResult,
    da_dc: BehaviorOptResult,
) -> None:
    print(f"\n[{case_name} — Offline Optimization Summary]")
    for tag, r in (
        ("fwdAD-GMRES    (Forward AD)", fwd),
        ("backprop-GMRES (Reverse AD)", bp),
        ("discAdj-GMRES  (J^T, no AD)", da_gm),
        ("discAdj-DC     (J^T, no AD)", da_dc),
    ):
        print(
            f"  {tag:<28} | time={r.optimization_time_s:5.2f}s ({r.num_evals:2d} evals) | "
            f"loss {r.initial_loss:7.3f} -> {r.final_loss:7.3f} | min_q={r.min_poly_val:5.3f} | "
            f"c[:4]={np.round(np.asarray(r.params['poly_coeffs'][:4]), 3)}"
        )


def print_case_table(
    title: str,
    c_s: float,
    rows: list[tuple[str, RightGMRESNewtonStats, float]],
    err_label: str = "Rel L2 vs Ref",
) -> None:
    print("\n" + "=" * 126)
    print(f"{title}  |  Calibrated Marginal Sweep Cost c_S = {c_s:.3f} WU")
    print("=" * 126)
    hdr = (
        f"{'Method':<32} | {'Steps':>7} | {'Newt':>5} | {'GMRES':>6} | "
        f"{'GMRES/St':>8} | {'Work (WU)':>9} | {'Time (s)':>8} | {err_label:>13}"
    )
    print(hdr)
    print("-" * len(hdr))
    for label, st, rel_err in rows:
        steps_str = f"{st.steps_completed}/{st.total_steps}"
        gmres_per_step = st.gmres_iters / max(1, st.steps_completed)
        print(
            f"{label:<32} | {steps_str:>7} | {st.newton_iters:5d} | {st.gmres_iters:6d} | "
            f"{gmres_per_step:8.2f} | {st.work_units:9.1f} | {st.wall_time_s:8.3f} | {rel_err:13.3e}"
        )


def eval_suite(
    problem_fine,
    steps: int,
    dt: float,
    policy: ScalePolicy,
    opt_fwd: BehaviorOptResult,
    opt_bp: BehaviorOptResult,
    opt_da_gm: BehaviorOptResult,
    opt_da_dc: BehaviorOptResult,
    K: int = 10,
    krylov_max_iters: int = 200,
    exact_final_state: jnp.ndarray | None = None,
) -> tuple[float, list[tuple[str, RightGMRESNewtonStats, float]]]:
    c_s = calibrate_marginal_sweep_cost(problem_fine, dt=dt, scale_policy=policy, K_probe=K)
    configs: list[tuple[str, str, dict | None]] = [
        ("S-AD-BD (local-block)", "local-block", None),
        ("S-AD-diagSchur (K=1)", "diag-schur", None),
        (f"S-AD-jacobiSchur (K={K})", "jacobi-schur", None),
        (f"S-AD-chebSchur (K={K}, Gersh)", "cheb-schur", None),
        (f"S-AD-fwdGMRES (K={K})", "behavior-cheb", opt_fwd.params),
        (f"S-AD-backpropGMRES (K={K})", "behavior-cheb", opt_bp.params),
        (f"S-AD-discAdjGMRES (K={K})", "behavior-cheb", opt_da_gm.params),
        (f"S-AD-discAdjDC (K={K})", "behavior-cheb", opt_da_dc.params),
        ("S-AD-spluSchur (CPU LU ref)", "splu-schur", None),
    ]

    raw: list[tuple[str, RightGMRESNewtonStats]] = []
    for label, mode, p_dict in configs:
        stats = run_nonlinear_right_gmres_trajectory(
            problem_fine,
            steps=steps,
            dt=dt,
            scale_policy=policy,
            prec_mode=mode,
            learned_params=p_dict,
            K=K,
            krylov_max_iters=krylov_max_iters,
            sweep_cost_weight=c_s,
        )
        raw.append((label, stats))

    ref_state = exact_final_state if exact_final_state is not None else raw[-1][1].final_state
    ref_norm = max(float(jnp.linalg.norm(ref_state)), 1.0e-30)
    rows = [
        (lbl, st, float(jnp.linalg.norm(st.final_state - ref_state)) / ref_norm)
        for lbl, st in raw
    ]
    return c_s, rows


def run_perturbed_su_olson(K: int = 10, steps: int = 30) -> None:
    dt = 4.0e-3
    cfg_train = PerturbedSuOlsonConfig(delta=0.01)
    cfg_test = PerturbedSuOlsonConfig(delta=0.05)
    prob_c = PerturbedSuOlsonProblem1D(nx=64, config=cfg_train)
    prob_f = PerturbedSuOlsonProblem1D(nx=256, config=cfg_test)
    policy = ScalePolicy("state", (cfg_test.a * cfg_test.T_cold**4, cfg_test.T_cold))

    snaps = collect_nonlinear_snapshots(prob_c, dt=dt, scale_policy=policy, num_steps=3, snapshots_per_step=2, K_warmup=K)
    opt_fwd = optimize_chebyshev_behavior(snaps, K=K, m_gmres=7, grad_mode="fwd")
    opt_bp = optimize_chebyshev_behavior(snaps, K=K, m_gmres=7, grad_mode="bwd")
    opt_da_gm = optimize_chebyshev_discrete_adjoint(snaps, K=K, m_steps=7, adjoint_kind="gmres")
    opt_da_dc = optimize_chebyshev_discrete_adjoint(snaps, K=K, m_steps=7, adjoint_kind="dc")
    print_opt_summary(f"1. Perturbed Su-Olson (Train Nx=64, K={K})", opt_fwd, opt_bp, opt_da_gm, opt_da_dc)

    c_s, rows = eval_suite(prob_f, steps=steps, dt=dt, policy=policy, opt_fwd=opt_fwd, opt_bp=opt_bp, opt_da_gm=opt_da_gm, opt_da_dc=opt_da_dc, K=K)
    print_case_table(
        f"1. Perturbed Su-Olson Transfer (Train Nx=64,d=0.01 -> Test Nx=256,d=0.05, K={K}, {steps} steps)",
        c_s,
        rows,
    )


def run_marshak_wave(K: int = 10, steps: int = 30, insitu: bool = False) -> None:
    dt = 1.0e-2
    cfg = NonequilibriumMarshakConfig(cold=0.2, bath=1.0, sigma0=0.05, exponent=3.0)
    train_nx = 256 if insitu else 64
    prob_c = NonequilibriumMarshakProblem1D(nx=train_nx, config=cfg)
    prob_f = NonequilibriumMarshakProblem1D(nx=256, config=cfg)
    policy = ScalePolicy("state", (cfg.a * cfg.cold**4, cfg.cold))

    m_h = 12 if insitu else 6
    n_extra = 2 if insitu else 0
    snaps = collect_nonlinear_snapshots(prob_c, dt=dt, scale_policy=policy, num_steps=6, snapshots_per_step=1, K_warmup=K)
    opt_fwd = optimize_chebyshev_behavior(snaps, K=K, m_gmres=m_h, num_extra_probes=n_extra, grad_mode="fwd")
    opt_bp = optimize_chebyshev_behavior(snaps, K=K, m_gmres=m_h, num_extra_probes=n_extra, grad_mode="bwd")
    opt_da_gm = optimize_chebyshev_discrete_adjoint(snaps, K=K, m_steps=m_h, adjoint_kind="gmres", num_extra_probes=n_extra)
    opt_da_dc = optimize_chebyshev_discrete_adjoint(snaps, K=K, m_steps=m_h, adjoint_kind="dc", num_extra_probes=n_extra)
    tag = f"In-Situ Nx={train_nx}" if insitu else f"Coarse Nx={train_nx}"
    print_opt_summary(f"2. Non-Equilibrium Marshak ({tag}, K={K})", opt_fwd, opt_bp, opt_da_gm, opt_da_dc)

    c_s, rows = eval_suite(prob_f, steps=steps, dt=dt, policy=policy, opt_fwd=opt_fwd, opt_bp=opt_bp, opt_da_gm=opt_da_gm, opt_da_dc=opt_da_dc, K=K)
    print_case_table(
        f"2. Non-Equilibrium Marshak ({tag} -> Test Nx=256, K={K}, {steps} steps, dt={dt})",
        c_s,
        rows,
    )


def run_stiff_mms(K: int = 10, steps: int = 25) -> None:
    dt = 5.0e-4
    cfg = StiffMMSConfig(sigma_a0=0.01)
    prob_c = StiffMMSProblem1D(nx=96, config=cfg)
    prob_f = StiffMMSProblem1D(nx=256, config=cfg)
    E_hi, T_hi = cfg.get_E_hot(), cfg.T_hot
    policy = ScalePolicy("fixed", state_references=(E_hi, T_hi), residual_references=(E_hi, E_hi))

    snaps = collect_nonlinear_snapshots(prob_c, dt=dt, scale_policy=policy, num_steps=4, snapshots_per_step=2, K_warmup=K)
    opt_fwd = optimize_chebyshev_behavior(snaps, K=K, m_gmres=7, init_mode="jacobi", num_extra_probes=0, grad_mode="fwd")
    opt_bp = optimize_chebyshev_behavior(snaps, K=K, m_gmres=7, init_mode="jacobi", num_extra_probes=0, grad_mode="bwd")
    opt_da_gm = optimize_chebyshev_discrete_adjoint(snaps, K=K, m_steps=7, adjoint_kind="gmres", init_mode="jacobi", num_extra_probes=0)
    opt_da_dc = optimize_chebyshev_discrete_adjoint(snaps, K=K, m_steps=7, adjoint_kind="dc", num_extra_probes=0)
    print_opt_summary(f"3. Stiff Multiscale MMS (Train Nx=96, K={K})", opt_fwd, opt_bp, opt_da_gm, opt_da_dc)

    E_ex, T_ex = prob_f.exact_solution(steps * dt)
    exact_vec = prob_f.pack(E_ex, T_ex)
    c_s, rows = eval_suite(
        prob_f,
        steps=steps,
        dt=dt,
        policy=policy,
        opt_fwd=opt_fwd,
        opt_bp=opt_bp,
        opt_da_gm=opt_da_gm,
        opt_da_dc=opt_da_dc,
        K=K,
        exact_final_state=exact_vec,
    )
    print_case_table(
        f"3. Stiff Multiscale MMS Transfer (Train Nx=96 -> Test Nx=256, K={K}, {steps} steps, dt={dt})",
        c_s,
        rows,
        err_label="Rel L2 Exact",
    )


def run_2d_inclusion(K: int = 10, steps: int = 15) -> None:
    dt = 8.0e-3
    prob_c = FVProblem(
        case="inclusion", nx=24, ny=24, cold=0.35, sigma=0.05, contrast=1000.0, exponent=3.0, amplitude=20.0
    )
    prob_f = FVProblem(
        case="inclusion", nx=64, ny=64, cold=0.35, sigma=0.05, contrast=1000.0, exponent=3.0, amplitude=20.0
    )
    policy = ScalePolicy("state", (prob_f.cold**4, prob_f.cold))

    snaps = collect_nonlinear_snapshots(prob_c, dt=dt, scale_policy=policy, num_steps=3, snapshots_per_step=2, K_warmup=K)
    opt_fwd = optimize_chebyshev_behavior(snaps, K=K, m_gmres=8, grad_mode="fwd")
    opt_bp = optimize_chebyshev_behavior(snaps, K=K, m_gmres=8, grad_mode="bwd")
    opt_da_gm = optimize_chebyshev_discrete_adjoint(snaps, K=K, m_steps=8, adjoint_kind="gmres")
    opt_da_dc = optimize_chebyshev_discrete_adjoint(snaps, K=K, m_steps=8, adjoint_kind="dc")
    print_opt_summary(f"4. 2D Nonlinear Inclusion (Train 24x24, K={K})", opt_fwd, opt_bp, opt_da_gm, opt_da_dc)

    c_s, rows = eval_suite(prob_f, steps=steps, dt=dt, policy=policy, opt_fwd=opt_fwd, opt_bp=opt_bp, opt_da_gm=opt_da_gm, opt_da_dc=opt_da_dc, K=K)
    print_case_table(
        f"4. 2D Nonlinear Inclusion Transfer (Train 24x24 -> Test 64x64, K={K}, contrast=1000, {steps} steps)",
        c_s,
        rows,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--case",
        choices=("all", "su-olson", "marshak", "mms-stiff", "inclusion-2d"),
        default="all",
    )
    parser.add_argument("-K", type=int, default=10, help="Chebyshev polynomial order K (default: 10)")
    parser.add_argument("--insitu", action="store_true", help="Tune on-the-fly on the target fine grid")
    args = parser.parse_args()

    if args.case in ("all", "su-olson"):
        run_perturbed_su_olson(K=args.K)
    if args.case in ("all", "marshak"):
        run_marshak_wave(K=args.K, insitu=args.insitu)
    if args.case in ("all", "mms-stiff"):
        run_stiff_mms(K=args.K)
    if args.case in ("all", "inclusion-2d"):
        run_2d_inclusion(K=args.K)


if __name__ == "__main__":
    main()
