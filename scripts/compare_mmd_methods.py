#!/usr/bin/env python3
"""Compare all 7 solver configurations on Stiff Dynamic Ablation Front MMD benchmark.

Evaluates 7 solver configurations on the multiscale stiff ablation front problem
(128 grid points, 100 iterations/steps, T in [10, 10000], E in [10^4, 10^16], dt=1e-5):
1. FD:         JVP=finite-difference, Scale=none,  Prec=none
2. AD:         JVP=automatic-diff,    Scale=none,  Prec=none
3. S-FD:       JVP=finite-difference, Scale=state, Prec=none
4. S-AD:       JVP=automatic-diff,    Scale=state, Prec=none
5. AD-BD:      JVP=automatic-diff,    Scale=none,  Prec=block-diagonal (local-block)
6. S-AD-BD:    JVP=automatic-diff,    Scale=state, Prec=block-diagonal (local-block)
7. S-AD-Schur: JVP=automatic-diff,    Scale=state, Prec=Schur-complement (schur)

Demonstrates how unpreconditioned solvers fail at step 1 due to ill conditioning (kappa > 10^12),
while Block-Diagonal and Schur preconditioning maintain rapid convergence.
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

METHOD_SPECS = [
    {
        "label": "FD",
        "jvp_mode": "fd",
        "scale_mode": "none",
        "prec_kind": "none",
        "table_jvp": "finite difference",
        "table_scale": "none",
        "table_prec": "none",
        "desc": "Unscaled FD JVP, unpreconditioned",
    },
    {
        "label": "AD",
        "jvp_mode": "ad",
        "scale_mode": "none",
        "prec_kind": "none",
        "table_jvp": "automatic diff",
        "table_scale": "none",
        "table_prec": "none",
        "desc": "Unscaled AD JVP, unpreconditioned",
    },
    {
        "label": "S-FD",
        "jvp_mode": "fd",
        "scale_mode": "state",
        "prec_kind": "none",
        "table_jvp": "finite difference",
        "table_scale": "state",
        "table_prec": "none",
        "desc": "Scaled FD JVP, unpreconditioned",
    },
    {
        "label": "S-AD",
        "jvp_mode": "ad",
        "scale_mode": "state",
        "prec_kind": "none",
        "table_jvp": "automatic diff",
        "table_scale": "state",
        "table_prec": "none",
        "desc": "Scaled AD JVP, unpreconditioned",
    },
    {
        "label": "AD-BD",
        "jvp_mode": "ad",
        "scale_mode": "none",
        "prec_kind": "local-block",
        "table_jvp": "automatic diff",
        "table_scale": "none",
        "table_prec": "block diagonal",
        "desc": "Unscaled AD JVP, block-diagonal preconditioner",
    },
    {
        "label": "S-AD-BD",
        "jvp_mode": "ad",
        "scale_mode": "state",
        "prec_kind": "local-block",
        "table_jvp": "automatic diff",
        "table_scale": "state",
        "table_prec": "block diagonal",
        "desc": "Scaled AD JVP, block-diagonal preconditioner",
    },
    {
        "label": "S-AD-Schur",
        "jvp_mode": "ad",
        "scale_mode": "state",
        "prec_kind": "schur",
        "table_jvp": "automatic diff",
        "table_scale": "state",
        "table_prec": "Schur-AMG",
        "desc": "Scaled AD JVP, Schur-complement preconditioner",
    },
]


def plot_mmd_comparison(
    problem: MMDProblem1D,
    state_num: jnp.ndarray,
    state_exact: jnp.ndarray,
    time_snapshots: list[float],
    phi_snapshots: list[np.ndarray],
    label: str,
    status: str,
    rel_l2_E: float,
    rel_l2_T: float,
    steps_completed: int,
    t_eval: float,
    output_png: Path,
) -> None:
    """Generate 4-panel multiscale comparison plot for Stiff MMD benchmark."""
    x = np.asarray(problem.x)
    E_num, T_num = problem.unpack(state_num)
    E_num, T_num = np.asarray(E_num), np.asarray(T_num)
    E_exact, T_exact = problem.unpack(state_exact)
    E_exact, T_exact = np.asarray(E_exact), np.asarray(T_exact)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # Panel 1: Radiation E (log scale spanning 10^4 to 10^16)
    ax1 = axes[0, 0]
    ax1.semilogy(x, E_exact, "k--", lw=2.5, label=r"Exact $E_{\rm exact}(x, t)$")
    ax1.semilogy(x, np.maximum(E_num, 1e-30), "C0-", lw=1.8, label=f"Numerical $E_h$ ({label})")
    ax1.set_title(rf"Radiation Field $E(x)$ at $t = {t_eval:.4e}$ (Step {steps_completed})", fontsize=12, fontweight="bold")
    ax1.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax1.set_ylabel(r"$E(x)$ [$\mathrm{erg/cm}^3$]", fontsize=11)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=10)

    # Panel 2: Temperature T (log scale spanning 10 to 10^4)
    ax2 = axes[0, 1]
    ax2.semilogy(x, T_exact, "k--", lw=2.5, label=r"Exact $T_{\rm exact}(x, t)$")
    ax2.semilogy(x, np.maximum(T_num, 1e-30), "C1-", lw=1.8, label=f"Numerical $T_h$ ({label})")
    ax2.set_title(rf"Material Temperature $T(x)$ at $t = {t_eval:.4e}$ (Step {steps_completed})", fontsize=12, fontweight="bold")
    ax2.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax2.set_ylabel(r"$T(x)$ [$\mathrm{eV}$]", fontsize=11)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=10)

    # Panel 3: Dynamic Moving Ablation Front Envelope phi(x, t)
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
    ax4.semilogy(x, np.maximum(err_E, 1e-16), "C0-", lw=1.8, label=rf"Rel Error $E(x)$ ($L_2 = {rel_l2_E:.2e}$)")
    ax4.semilogy(x, np.maximum(err_T, 1e-16), "C1-", lw=1.8, label=rf"Rel Error $T(x)$ ($L_2 = {rel_l2_T:.2e}$)")
    ax4.set_title(rf"Pointwise Relative Discretization Error at Step {steps_completed}", fontsize=12, fontweight="bold")
    ax4.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax4.set_ylabel(r"Relative Error", fontsize=11)
    ax4.grid(True, which="both", alpha=0.3)
    ax4.legend(loc="upper right", fontsize=10)

    status_tag = "CONVERGED" if status == "Converged" else f"STALLED / FAILED ({status})"
    fig.suptitle(
        f"Stiff Dynamic Ablation Front MMD Benchmark: [{label}] ({status_tag})\n"
        f"$N_x = {problem.nx}, \\quad T \\in [{problem.config.T_cold:.0f}, {problem.config.T_hot:.0f}], "
        f"\\quad E \\in [10^4, 10^{{16}}], \\quad \\Delta t = {t_eval / max(1, steps_completed):.1e}$",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved plot: {output_png}", flush=True)


def run_single_method(
    spec: dict,
    problem: MMDProblem1D,
    n_steps: int = 100,
    dt: float = 1.0e-5,
) -> dict:
    """Run up to n_steps iterations for a given solver configuration."""
    label = spec["label"]
    jvp_mode = spec["jvp_mode"]
    scale_mode = spec["scale_mode"]
    prec_kind = spec["prec_kind"]

    print(f"\n---> Running [{label}]: JVP={jvp_mode}, Scaling={scale_mode}, Prec={prec_kind}", flush=True)

    options = NewtonOptions(
        atol=1e-10,
        rtol=1e-8,
        max_iterations=20,
        jvp=JVPOptions(mode=jvp_mode),
        krylov=KrylovOptions(rtol=1e-8, atol=1e-10, max_iterations=60),
    )
    policy = ScalePolicy(scale_mode)

    state = problem.initial()
    total_newton = 0
    total_krylov = 0
    steps_completed = 0
    status = "Converged"
    total_solver_time = 0.0

    snapshot_steps = [0, int(n_steps * 0.25), int(n_steps * 0.5), int(n_steps * 0.75), n_steps]
    time_snapshots = []
    phi_snapshots = []

    t_wall_start = time.perf_counter()

    prec_factory = problem.preconditioner(dt, kind=prec_kind)

    for s in range(n_steps):
        t_curr = (s + 1) * dt
        old_state = state

        if s in snapshot_steps:
            time_snapshots.append(s * dt)
            phi_snapshots.append(np.asarray(problem.dynamic_phi(s * dt)))

        def residual_fn(u):
            return problem.residual(u, old_state, dt, t_curr)

        t_solve_start = time.perf_counter()
        try:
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
            solve_elapsed = time.perf_counter() - t_solve_start
            total_solver_time += solve_elapsed

            if not res.converged:
                status = f"Stalled at step {s + 1} ({res.reason})"
                total_krylov += res.total_krylov_iterations
                total_newton += res.iterations
                state = res.state
                steps_completed = s + 1
                print(f"      [{label}] {status}", flush=True)
                break

            total_krylov += res.total_krylov_iterations
            total_newton += res.iterations
            state = res.state
            steps_completed = s + 1

        except Exception as exc:
            status = f"Failed at step {s + 1}: {exc}"
            steps_completed = s
            print(f"      [{label}] Exception at step {s + 1}: {exc}", flush=True)
            break

    t_wall_total = time.perf_counter() - t_wall_start
    final_time = steps_completed * dt if steps_completed > 0 else dt
    time_snapshots.append(final_time)
    phi_snapshots.append(np.asarray(problem.dynamic_phi(final_time)))

    # Compute errors against exact solution
    state_exact = problem.exact_solution(final_time)
    rel_l2_E, _, rel_l2_T, _ = problem.compute_errors(state, final_time)

    avg_newton = total_newton / steps_completed if steps_completed > 0 else 0.0
    avg_krylov = total_krylov / steps_completed if steps_completed > 0 else 0.0

    print(
        f"      [{label}] Status: {status} ({steps_completed}/{n_steps}) | "
        f"Solver Time: {total_solver_time:.2f}s | Wall Time: {t_wall_total:.2f}s | "
        f"Avg Newton: {avg_newton:.1f} | Avg GMRES: {avg_krylov:.1f} | "
        f"Rel L2(E): {rel_l2_E:.2e} | Rel L2(T): {rel_l2_T:.2e}",
        flush=True,
    )

    return {
        "spec": spec,
        "label": label,
        "status": status,
        "steps_completed": steps_completed,
        "n_steps": n_steps,
        "solver_time": total_solver_time,
        "wall_time": t_wall_total,
        "avg_newton": avg_newton,
        "avg_krylov": avg_krylov,
        "rel_l2_E": rel_l2_E,
        "rel_l2_T": rel_l2_T,
        "final_time": final_time,
        "state_num": state,
        "state_exact": state_exact,
        "time_snapshots": time_snapshots,
        "phi_snapshots": phi_snapshots,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=128, help="Number of spatial cells (default: 128)")
    parser.add_argument("--steps", type=int, default=100, help="Number of time steps (default: 100)")
    parser.add_argument("--dt", type=float, default=1.0e-5, help="Time step size (default: 1e-5)")
    parser.add_argument("--output-dir", type=str, default="results/mmd", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path("/afs/pdc.kth.se/home/m/marcopas/.gemini/antigravity/brain/e17bf408-40ca-4f93-97d1-d18ac040e3cc")

    cfg = MMDConfig(
        T_cold=10.0,
        T_hot=10000.0,
        v_peak=0.5,
        w0=0.20,
        delta0=0.05,
        alpha_w=0.2,
        alpha_d=0.2,
    )
    symbolic = SymbolicMMD(cfg)
    problem = MMDProblem1D(nx=args.nx, config=cfg, symbolic=symbolic)

    print("=" * 105, flush=True)
    print("METHOD OF MANUFACTURED DYNAMICS (MMD): STIFF ABLATION FRONT - ALL 7 SOLVERS BENCHMARK", flush=True)
    print(f"Grid: Nx={args.nx}, Steps={args.steps}, dt={args.dt:.4e}", flush=True)
    print(f"Physics: T in [{cfg.T_cold:.0f}, {cfg.T_hot:.0f}], E in [10^4, 10^16], sigma_a spans 9 orders", flush=True)
    print(f"Dynamics: Moving ablation interface speed v={cfg.v_peak}, sharpening rate alpha={cfg.alpha_d}", flush=True)
    print("=" * 105, flush=True)

    results = []
    for spec in METHOD_SPECS:
        res = run_single_method(spec, problem, n_steps=args.steps, dt=args.dt)
        results.append(res)

        # Plot comparison figure
        plot_path = out_dir / f"mmd_comparison_{spec['label']}.png"
        plot_mmd_comparison(
            problem,
            res["state_num"],
            res["state_exact"],
            res["time_snapshots"],
            res["phi_snapshots"],
            res["label"],
            res["status"],
            res["rel_l2_E"],
            res["rel_l2_T"],
            res["steps_completed"],
            res["final_time"],
            plot_path,
        )

        # Copy to artifacts directory
        if artifact_dir.exists():
            art_plot = artifact_dir / f"mmd_comparison_{spec['label']}.png"
            try:
                shutil.copy(plot_path, art_plot)
            except Exception as e:
                print(f"Artifact copy error: {e}", flush=True)

    # Print summary table
    print("\n" + "=" * 115, flush=True)
    print("FINAL STIFF ABLATION FRONT MMD BENCHMARK COMPARISON TABLE", flush=True)
    print("=" * 115, flush=True)
    header = (
        f"| {'Label':<10} | {'JVP':<16} | {'Scale policy':<14} | {'Physics preconditioner':<22} | "
        f"{'Status':<16} | {'Steps':<7} | {'Solver Time (s)':<15} | {'Avg GMRES/Step':<14} | {'Rel L2(T)':<12} |"
    )
    separator = (
        f"| :{'-'*8} | :{'-'*14} | :{'-'*12} | :{'-'*20} | "
        f":{'-'*14} | :{'-'*5}: | :{'-'*13}: | :{'-'*12}: | :{'-'*10}: |"
    )
    print(header, flush=True)
    print(separator, flush=True)

    json_records = []
    for r in results:
        spec = r["spec"]
        row = (
            f"| **{r['label']}** | {spec['table_jvp']} | {spec['table_scale']} | {spec['table_prec']} | "
            f"{r['status']} | {r['steps_completed']}/{r['n_steps']} | {r['solver_time']:.2f} | "
            f"{r['avg_krylov']:.1f} | ${r['rel_l2_T']:.3e}$ |"
        )
        print(row, flush=True)
        json_records.append({
            "label": r["label"],
            "jvp": spec["table_jvp"],
            "scale": spec["table_scale"],
            "preconditioner": spec["table_prec"],
            "status": r["status"],
            "steps_completed": r["steps_completed"],
            "n_steps": r["n_steps"],
            "solver_time": r["solver_time"],
            "wall_time": r["wall_time"],
            "avg_newton": r["avg_newton"],
            "avg_krylov": r["avg_krylov"],
            "rel_l2_E": r["rel_l2_E"],
            "rel_l2_T": r["rel_l2_T"],
        })

    print("=" * 115, flush=True)

    # Save summary JSON
    json_path = out_dir / "mmd_benchmark_100steps.json"
    with open(json_path, "w") as f:
        json.dump(json_records, f, indent=2)
    print(f"\nSaved benchmark results JSON to: {json_path}", flush=True)


if __name__ == "__main__":
    main()
