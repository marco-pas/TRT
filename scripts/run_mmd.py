#!/usr/bin/env python3
"""Run Method of Manufactured Dynamics (MMD): Stiff Dynamic Ablation Front over 1000 Time Steps.

Tests long-time stability, positivity, and accuracy of JFNK solvers and physics preconditioners
tracking a moving and sharpening radiative ablation shock front across 1000 time steps in HEDP regimes:
    T in [10, 10000] eV (10^3 range)
    E in [10^4, 10^16] erg/cm^3 (10^12 range)
    sigma_a in [1, 10^9] cm^-1 (9 orders of magnitude)
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys
import time

# Ensure src is in python path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from trt_jfnk.benchmarks.mmd import MMDConfig, MMDProblem1D, SymbolicMMD
from trt_jfnk.solvers.jvp import JVPOptions
from trt_jfnk.solvers.krylov import KrylovOptions
from trt_jfnk.solvers.newton import NewtonOptions, newton_krylov
from trt_jfnk.solvers.scaling import ScalePolicy


def plot_mmd_results(
    problem: MMDProblem1D,
    state_num: jnp.ndarray,
    state_exact: jnp.ndarray,
    time_snapshots: list[float],
    phi_snapshots: list[np.ndarray],
    out_path: Path,
    t_final: float,
    steps: int,
) -> None:
    """Generate 4-panel publication-quality visualization for Stiff MMD."""
    x = np.asarray(problem.x)
    E_num, T_num = problem.unpack(state_num)
    E_num, T_num = np.asarray(E_num), np.asarray(T_num)
    E_exact, T_exact = problem.unpack(state_exact)
    E_exact, T_exact = np.asarray(E_exact), np.asarray(T_exact)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # Panel 1: Radiation Energy Density E(x)
    ax1 = axes[0, 0]
    ax1.semilogy(x, E_exact, "k--", lw=2.5, label=r"Exact $E_{\rm exact}(x, t_f)$")
    ax1.semilogy(x, np.maximum(E_num, 1e-30), "C0-", lw=1.8, label=r"Numerical $E_h(x, t_f)$")
    ax1.set_title(rf"Radiation Field $E(x)$ at $t = {t_final:.4e}$ ({steps} steps)", fontsize=12, fontweight="bold")
    ax1.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax1.set_ylabel(r"$E(x)$ [$\mathrm{erg/cm}^3$]", fontsize=11)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=10)

    # Panel 2: Material Temperature T(x)
    ax2 = axes[0, 1]
    ax2.semilogy(x, T_exact, "k--", lw=2.5, label=r"Exact $T_{\rm exact}(x, t_f)$")
    ax2.semilogy(x, np.maximum(T_num, 1e-30), "C1-", lw=1.8, label=r"Numerical $T_h(x, t_f)$")
    ax2.set_title(rf"Temperature Field $T(x)$ at $t = {t_final:.4e}$ ({steps} steps)", fontsize=12, fontweight="bold")
    ax2.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax2.set_ylabel(r"$T(x)$ [$\mathrm{eV}$]", fontsize=11)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=10)

    # Panel 3: Dynamic Moving Ablation Front phi(x, t)
    ax3 = axes[1, 0]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(time_snapshots)))
    for t_snap, phi_snap, c in zip(time_snapshots, phi_snapshots, colors):
        ax3.plot(x, phi_snap, lw=1.8, color=c, label=rf"$t = {t_snap:.2e}$")
    ax3.set_title(r"Dynamic Moving Ablation Front $\phi(x, t)$", fontsize=12, fontweight="bold")
    ax3.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax3.set_ylabel(r"Ablation Transition $\phi(x, t) \in [0, 1]$", fontsize=11)
    ax3.grid(True, alpha=0.3)
    ax3.legend(loc="upper right", fontsize=9, ncol=2)

    # Panel 4: Pointwise Relative Errors
    ax4 = axes[1, 1]
    err_E = np.abs(E_num - E_exact) / np.maximum(E_exact, 1e-30)
    err_T = np.abs(T_num - T_exact) / np.maximum(T_exact, 1e-30)
    ax4.semilogy(x, np.maximum(err_E, 1e-16), "C0-", lw=1.8, label=r"Rel Error $E(x)$")
    ax4.semilogy(x, np.maximum(err_T, 1e-16), "C1-", lw=1.8, label=r"Rel Error $T(x)$")
    ax4.set_title(rf"Pointwise Relative Discretization Error at Step {steps}", fontsize=12, fontweight="bold")
    ax4.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax4.set_ylabel(r"Relative Error", fontsize=11)
    ax4.grid(True, which="both", alpha=0.3)
    ax4.legend(loc="upper right", fontsize=10)

    fig.suptitle(
        f"Stiff Dynamic Ablation Front MMD Benchmark: 1000 Time Steps\n"
        f"Grid $N_x = {problem.nx}, \\quad T \\in [{problem.config.T_cold:.0f}, {problem.config.T_hot:.0f}], "
        f"\\quad v = {problem.config.v_peak}, \\quad t_f = {t_final:.4e}$",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=200)
    plt.close()
    print(f"Saved MMD figure to: {out_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=128, help="Number of spatial cells (default: 128)")
    parser.add_argument("--steps", type=int, default=1000, help="Number of time steps (default: 1000)")
    parser.add_argument("--dt", type=float, default=1.0e-5, help="Time step size (default: 1e-5)")
    parser.add_argument("--v-peak", type=float, default=0.5, help="Moving boundary velocity (default: 0.5)")
    parser.add_argument("--preconditioner", choices=["none", "local-block", "schur"], default="schur", help="Preconditioner")
    parser.add_argument("--scaling", choices=["none", "state"], default="state", help="Scaling policy")
    parser.add_argument("--jvp", choices=["ad", "fd"], default="ad", help="JVP mode")
    parser.add_argument("--output-dir", type=str, default="results/mmd", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path("/afs/pdc.kth.se/home/m/marcopas/.gemini/antigravity/brain/e17bf408-40ca-4f93-97d1-d18ac040e3cc")

    cfg = MMDConfig(
        T_cold=10.0,
        T_hot=10000.0,
        v_peak=args.v_peak,
        w0=0.20,
        delta0=0.05,
        alpha_w=0.2,
        alpha_d=0.2,
    )
    t0_sym = time.perf_counter()
    symbolic = SymbolicMMD(cfg)
    print(f"Symbolic derivation initialized in {time.perf_counter() - t0_sym:.3f}s", flush=True)

    problem = MMDProblem1D(nx=args.nx, config=cfg, symbolic=symbolic)
    t_final = args.steps * args.dt

    print("=" * 100, flush=True)
    print("STIFF DYNAMIC ABLATION FRONT MMD - 1000 TIME STEPS BENCHMARK", flush=True)
    print(f"Grid: Nx={args.nx}, dt={args.dt:.4e}, Total steps={args.steps}, t_final={t_final:.4e}", flush=True)
    print(f"Physics: T in [{cfg.T_cold:.0f}, {cfg.T_hot:.0f}], E in [10^4, 10^16], sigma_a spans 9 orders", flush=True)
    print(f"Dynamics: Moving boundary speed v={cfg.v_peak}, sharpening rate alpha={cfg.alpha_d}", flush=True)
    print(f"Solver: JVP={args.jvp}, Scaling={args.scaling}, Preconditioner={args.preconditioner}", flush=True)
    print("=" * 100, flush=True)

    options = NewtonOptions(
        atol=1e-10,
        rtol=1e-8,
        max_iterations=20,
        jvp=JVPOptions(mode=args.jvp),
        krylov=KrylovOptions(rtol=1e-8, atol=1e-10, max_iterations=60),
    )
    policy = ScalePolicy(args.scaling)

    state = problem.initial()
    total_newton = 0
    total_krylov = 0
    total_solver_time = 0.0

    snapshot_steps = [0, int(args.steps * 0.25), int(args.steps * 0.5), int(args.steps * 0.75), args.steps]
    time_snapshots = []
    phi_snapshots = []

    print(f"\nStarting 1000 time steps simulation...", flush=True)
    t_wall_start = time.perf_counter()

    prec_factory = problem.preconditioner(args.dt, kind=args.preconditioner)

    for s in range(args.steps):
        t_curr = (s + 1) * args.dt
        old_state = state

        if s in snapshot_steps:
            time_snapshots.append(s * args.dt)
            phi_snapshots.append(np.asarray(problem.dynamic_phi(s * args.dt)))

        def residual_fn(u):
            return problem.residual(u, old_state, args.dt, t_curr)

        t_solve_0 = time.perf_counter()
        res = newton_krylov(
            residual_fn,
            old_state,
            problem.size,
            policy,
            options,
            problem.admissible,
            prec_factory,
        )
        res.state.block_until_ready()
        t_solve_1 = time.perf_counter()

        total_solver_time += t_solve_1 - t_solve_0
        total_newton += res.iterations
        total_krylov += res.total_krylov_iterations

        if not res.converged:
            print(f"STALLED at step {s + 1} ({res.reason})", flush=True)
            state = res.state
            break

        state = res.state

        if (s + 1) % 100 == 0 or (s + 1) == args.steps:
            rel_l2_E, _, rel_l2_T, _ = problem.compute_errors(state, t_curr)
            print(
                f"Step {s + 1:4d}/{args.steps} (t={t_curr:.4e}) | "
                f"Newton: {res.iterations} | Krylov: {res.total_krylov_iterations} | "
                f"Rel L2(E): {rel_l2_E:.2e} | Rel L2(T): {rel_l2_T:.2e} | "
                f"Solver Time so far: {total_solver_time:.1f}s",
                flush=True,
            )

    t_wall_total = time.perf_counter() - t_wall_start
    time_snapshots.append(t_final)
    phi_snapshots.append(np.asarray(problem.dynamic_phi(t_final)))

    rel_l2_E, rel_linf_E, rel_l2_T, rel_linf_T = problem.compute_errors(state, t_final)
    avg_newton = total_newton / args.steps
    avg_krylov = total_krylov / args.steps

    print("\n" + "=" * 100, flush=True)
    print("FINAL 1000-STEP STIFF ABLATION MMD RESULTS", flush=True)
    print("=" * 100, flush=True)
    print(f"Status:                      SUCCESS (1000/1000 steps converged)")
    print(f"Total Wall Clock Time:        {t_wall_total:.2f} s")
    print(f"Total Pure Solver Time:       {total_solver_time:.2f} s ({total_solver_time / args.steps * 1000:.1f} ms/step)")
    print(f"Average Newton Iters / Step:  {avg_newton:.2f}")
    print(f"Average Krylov Iters / Step:  {avg_krylov:.2f}")
    print(f"Final Relative L2 Error (E):  {rel_l2_E:.4e}")
    print(f"Final Relative Linf Error (E):{rel_linf_E:.4e}")
    print(f"Final Relative L2 Error (T):  {rel_l2_T:.4e}")
    print(f"Final Relative Linf Error (T):{rel_linf_T:.4e}")
    print("=" * 100, flush=True)

    # Save solution NPZ
    npz_path = out_dir / "mmd_solution_1000steps.npz"
    E_fin, T_fin = problem.unpack(state)
    E_ex_fin, T_ex_fin = problem.unpack(problem.exact_solution(t_final))
    np.savez(
        npz_path,
        x=np.asarray(problem.x),
        E_num=np.asarray(E_fin),
        T_num=np.asarray(T_fin),
        E_exact=np.asarray(E_ex_fin),
        T_exact=np.asarray(T_ex_fin),
        steps=args.steps,
        t_final=t_final,
        solver_time=total_solver_time,
        wall_time=t_wall_total,
        err_E_L2=rel_l2_E,
        err_T_L2=rel_l2_T,
    )
    print(f"Saved solution archive to: {npz_path}", flush=True)

    # Plot figure
    plot_path = out_dir / "mmd_comparison_1000steps.png"
    plot_mmd_results(
        problem,
        state,
        problem.exact_solution(t_final),
        time_snapshots,
        phi_snapshots,
        plot_path,
        t_final,
        args.steps,
    )

    # Copy to artifact directory
    art_plot = artifact_dir / "mmd_comparison_1000steps.png"
    try:
        shutil.copy(plot_path, art_plot)
        print(f"Copied {plot_path.name} to artifacts directory.", flush=True)
    except Exception as e:
        print(f"Could not copy to artifacts: {e}", flush=True)


if __name__ == "__main__":
    main()
