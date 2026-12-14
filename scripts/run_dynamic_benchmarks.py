#!/usr/bin/env python3
"""Run all 4 Dynamic Non-Linear TRT Benchmarks over 100 Time Steps.

Evaluates 4 distinct dynamic moving and morphing manufactured solutions:
1. 'sinc':           Dynamic Moving Sinc-Gaussian Packet
2. 'super_gaussian': Dynamic Super-Gaussian (Hohlraum / Laser Top-Hat Drive)
3. 'tanh_ablation':  Periodic Double-Tanh (Moving Radiative Ablation Shock Front)
4. 'barenblatt':     Dynamic Self-Similar Barenblatt-Marshak Wave

Across 100 time steps (Nx=128, dt=0.001, t_f=0.100, v=1.0) with multiscale thermal stiffness
(T in [10, 1000] eV, E in [10^4, 10^12], sigma_a spans 10^6).
Generates 4-panel comparison plots showing dynamic time evolution, verifies unpreconditioned
baseline failure at step 1, and saves results to `results/dynamic_benchmarks/`.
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

DYNAMIC_BENCHMARKS = [
    {
        "type": "sinc",
        "title": "1. Dynamic Moving Sinc-Gaussian Packet",
        "short_name": "Dynamic Sinc-Gaussian",
        "desc": "Solitary multiscale oscillating wave packet translating across periodic domain",
    },
    {
        "type": "super_gaussian",
        "title": "2. Dynamic Super-Gaussian (Hohlraum / Laser Top-Hat Drive)",
        "short_name": "Super-Gaussian Top-Hat",
        "desc": "Flat-top radiation bubble with near-vertical walls and steep boundary layers",
    },
    {
        "type": "tanh_ablation",
        "title": "3. Periodic Double-Tanh (Moving Radiative Ablation Shock Front)",
        "short_name": "Double-Tanh Ablation",
        "desc": "Translating and sharpening radiative ablation shock front in high-energy plasma",
    },
    {
        "type": "barenblatt",
        "title": "4. Dynamic Self-Similar Barenblatt-Marshak Wave",
        "short_name": "Barenblatt-Marshak",
        "desc": "Moving self-similar non-linear diffusion wave with finite-speed wavefront foot",
    },
]


def plot_dynamic_benchmark(
    problem: MMDProblem1D,
    state_num: jnp.ndarray,
    state_exact: jnp.ndarray,
    time_snapshots: list[float],
    phi_snapshots: list[np.ndarray],
    benchmark_meta: dict,
    status: str,
    rel_l2_E: float,
    rel_l2_T: float,
    steps_completed: int,
    t_eval: float,
    output_png: Path,
) -> None:
    """Generate 4-panel publication-quality visualization for dynamic benchmark."""
    x = np.asarray(problem.x)
    E_num, T_num = problem.unpack(state_num)
    E_num, T_num = np.asarray(E_num), np.asarray(T_num)
    E_exact, T_exact = problem.unpack(state_exact)
    E_exact, T_exact = np.asarray(E_exact), np.asarray(T_exact)

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))

    # Panel 1: Radiation E (log scale spanning 10^4 to 10^12)
    ax1 = axes[0, 0]
    ax1.semilogy(x, E_exact, "k--", lw=2.5, label=r"Exact $E_{\rm exact}(x, t_f)$")
    ax1.semilogy(x, np.maximum(E_num, 1e-30), "C0-", lw=1.8, label=r"Numerical $E_h(x, t_f)$")
    ax1.set_title(rf"Radiation Field $E(x)$ at $t = {t_eval:.4f}$ (Step {steps_completed})", fontsize=12, fontweight="bold")
    ax1.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax1.set_ylabel(r"$E(x)$ [$\mathrm{erg/cm}^3$]", fontsize=11)
    ax1.grid(True, which="both", alpha=0.3)
    ax1.legend(loc="upper right", fontsize=10)

    # Panel 2: Material Temperature T (log scale spanning 10 to 1000)
    ax2 = axes[0, 1]
    ax2.semilogy(x, T_exact, "k--", lw=2.5, label=r"Exact $T_{\rm exact}(x, t_f)$")
    ax2.semilogy(x, np.maximum(T_num, 1e-30), "C1-", lw=1.8, label=r"Numerical $T_h(x, t_f)$")
    ax2.set_title(rf"Material Temperature $T(x)$ at $t = {t_eval:.4f}$ (Step {steps_completed})", fontsize=12, fontweight="bold")
    ax2.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax2.set_ylabel(r"$T(x)$ [$\mathrm{eV}$]", fontsize=11)
    ax2.grid(True, which="both", alpha=0.3)
    ax2.legend(loc="upper right", fontsize=10)

    # Panel 3: Dynamic Profile Snapshots phi(x, t) showing visible time evolution & translation
    ax3 = axes[1, 0]
    colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(time_snapshots)))
    for t_snap, phi_snap, c in zip(time_snapshots, phi_snapshots, colors):
        ax3.plot(x, phi_snap, lw=1.8, color=c, label=rf"$t = {t_snap:.3f}$")
    ax3.set_title(r"Dynamic Moving Front Evolution $\phi(x, t) \in [0, 1]$", fontsize=12, fontweight="bold")
    ax3.set_xlabel(r"Spatial coordinate $x$", fontsize=11)
    ax3.set_ylabel(r"Dynamic Profile $\phi(x, t)$", fontsize=11)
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

    status_tag = "CONVERGED (S-AD-Schur)" if status == "Converged" else f"STALLED ({status})"
    fig.suptitle(
        f"{benchmark_meta['title']} [{status_tag}]\n"
        f"Grid $N_x = {problem.nx}, \\quad v = {problem.config.v_peak}, \\quad t_f = {t_eval:.4f}, "
        f"\\quad T \\in [{problem.config.T_cold:.0f}, {problem.config.T_hot:.0f}]\\mathrm{{eV}}$",
        fontsize=13,
        fontweight="bold",
    )
    plt.tight_layout()
    output_png.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_png, dpi=200)
    plt.close()
    print(f"Saved plot: {output_png}", flush=True)


def run_benchmark(
    meta: dict,
    n_steps: int = 100,
    dt: float = 0.001,
    nx: int = 128,
    out_dir: Path = Path("results/dynamic_benchmarks"),
    artifact_dir: Path | None = None,
) -> dict:
    """Run a single dynamic benchmark for 100 steps."""
    p_type = meta["type"]
    print("\n" + "=" * 105, flush=True)
    print(f"RUNNING BENCHMARK: {meta['title']}", flush=True)
    print(f"Description: {meta['desc']}", flush=True)
    print(f"Grid: Nx={nx}, Steps={n_steps}, dt={dt:.4e}, t_final={n_steps*dt:.4f}, Velocity v=1.0", flush=True)
    print("=" * 105, flush=True)

    if p_type == "sinc":
        cfg = MMDConfig(profile_type="sinc", v_peak=1.0, w0=0.20, alpha_w=0.5, s0=0.08, alpha_s=0.5, T_cold=10.0, T_hot=1000.0)
    elif p_type == "super_gaussian":
        cfg = MMDConfig(profile_type="super_gaussian", v_peak=1.0, w0=0.20, alpha_w=0.2, super_k=3, T_cold=10.0, T_hot=1000.0)
    elif p_type == "tanh_ablation":
        cfg = MMDConfig(profile_type="tanh_ablation", v_peak=1.0, w0=0.20, alpha_w=0.5, delta0=0.05, alpha_d=0.5, T_cold=10.0, T_hot=1000.0)
    elif p_type == "barenblatt":
        cfg = MMDConfig(profile_type="barenblatt", v_peak=1.0, w0=0.25, alpha_w=0.2, barenblatt_eps=0.08, T_cold=10.0, T_hot=1000.0)
    else:
        cfg = MMDConfig(profile_type=p_type)

    t0_sym = time.perf_counter()
    symbolic = SymbolicMMD(cfg)
    print(f"Symbolic SymPy derivation completed in {time.perf_counter() - t0_sym:.3f}s", flush=True)

    problem = MMDProblem1D(nx=nx, config=cfg, symbolic=symbolic)

    options_schur = NewtonOptions(
        atol=1e-10,
        rtol=1e-8,
        max_iterations=25,
        jvp=JVPOptions(mode="ad"),
        krylov=KrylovOptions(rtol=1e-8, atol=1e-10, max_iterations=60),
    )
    policy = ScalePolicy("state")

    # 1. First test unpreconditioned baseline to verify extreme stiffness
    print("Testing unpreconditioned baseline (AD)...", flush=True)
    u_init = problem.initial()
    res_ad = newton_krylov(
        lambda u: problem.residual(u, u_init, dt, dt),
        u_init,
        problem.size,
        ScalePolicy("none"),
        options_schur,
        problem.admissible,
        None,
    )
    ad_stalled = not res_ad.converged
    print(f"AD Baseline: converged={res_ad.converged}, Krylov={res_ad.total_krylov_iterations} ({'STALLED AT STEP 1' if ad_stalled else 'Converged'})", flush=True)

    # 2. Run full 100-step simulation with S-AD-Schur
    print(f"Running full {n_steps} steps with S-AD-Schur...", flush=True)
    state = problem.initial()
    total_newton = 0
    total_krylov = 0
    total_solver_time = 0.0

    snapshot_steps = [0, int(n_steps * 0.25), int(n_steps * 0.5), int(n_steps * 0.75), n_steps]
    time_snapshots = []
    phi_snapshots = []

    t_wall_start = time.perf_counter()
    prec_factory = problem.preconditioner(dt, kind="schur")

    steps_completed = 0
    schur_converged = True
    status = "Converged"

    for s in range(n_steps):
        t_curr = (s + 1) * dt
        old_state = state

        if s in snapshot_steps:
            time_snapshots.append(s * dt)
            phi_snapshots.append(np.asarray(problem.dynamic_phi(s * dt)))

        def residual_fn(u):
            return problem.residual(u, old_state, dt, t_curr)

        t_solve_0 = time.perf_counter()
        res = newton_krylov(
            residual_fn,
            old_state,
            problem.size,
            policy,
            options_schur,
            problem.admissible,
            prec_factory,
        )
        res.state.block_until_ready()
        t_solve_1 = time.perf_counter()

        total_solver_time += t_solve_1 - t_solve_0
        total_newton += res.iterations
        total_krylov += res.total_krylov_iterations

        if not res.converged:
            status = f"Stalled at step {s + 1} ({res.reason})"
            print(f"STALLED at step {s + 1} ({res.reason})", flush=True)
            schur_converged = False
            state = res.state
            steps_completed = s + 1
            break

        state = res.state
        steps_completed = s + 1

        if (s + 1) % 25 == 0 or (s + 1) == n_steps:
            rel_l2_E, _, rel_l2_T, _ = problem.compute_errors(state, t_curr)
            print(
                f"  Step {s + 1:3d}/{n_steps} (t={t_curr:.3f}) | "
                f"Newton: {res.iterations} | Krylov: {res.total_krylov_iterations} | "
                f"Rel L2(E): {rel_l2_E:.2e} | Rel L2(T): {rel_l2_T:.2e} | "
                f"Solver Time: {total_solver_time:.1f}s",
                flush=True,
            )

    t_wall_total = time.perf_counter() - t_wall_start
    t_eval = steps_completed * dt if steps_completed > 0 else dt
    time_snapshots.append(t_eval)
    phi_snapshots.append(np.asarray(problem.dynamic_phi(t_eval)))

    rel_l2_E, rel_linf_E, rel_l2_T, rel_linf_T = problem.compute_errors(state, t_eval)
    avg_newton = total_newton / max(1, steps_completed)
    avg_krylov = total_krylov / max(1, steps_completed)

    # Plot comparison figure
    plot_file = out_dir / f"dynamic_benchmark_{p_type}.png"
    plot_dynamic_benchmark(
        problem,
        state,
        problem.exact_solution(t_eval),
        time_snapshots,
        phi_snapshots,
        meta,
        status,
        rel_l2_E,
        rel_l2_T,
        steps_completed,
        t_eval,
        plot_file,
    )

    if artifact_dir and artifact_dir.exists():
        art_file = artifact_dir / f"dynamic_benchmark_{p_type}.png"
        try:
            shutil.copy(plot_file, art_file)
            print(f"Copied plot to artifacts: {art_file.name}", flush=True)
        except Exception as e:
            print(f"Artifact copy error: {e}", flush=True)

    return {
        "type": p_type,
        "title": meta["title"],
        "short_name": meta["short_name"],
        "ad_stalled": ad_stalled,
        "schur_converged": schur_converged,
        "steps_completed": steps_completed,
        "n_steps": n_steps,
        "t_final": t_eval,
        "wall_time": t_wall_total,
        "solver_time": total_solver_time,
        "avg_newton": avg_newton,
        "avg_krylov": avg_krylov,
        "rel_l2_E": rel_l2_E,
        "rel_l2_T": rel_l2_T,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nx", type=int, default=128, help="Number of spatial cells (default: 128)")
    parser.add_argument("--steps", type=int, default=100, help="Number of time steps (default: 100)")
    parser.add_argument("--dt", type=float, default=0.001, help="Time step size (default: 0.001)")
    parser.add_argument("--output-dir", type=str, default="results/dynamic_benchmarks", help="Output directory")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    artifact_dir = Path("/afs/pdc.kth.se/home/m/marcopas/.gemini/antigravity/brain/e17bf408-40ca-4f93-97d1-d18ac040e3cc")

    print("=" * 115, flush=True)
    print("RUNNING ALL 4 DYNAMIC NON-LINEAR TRT BENCHMARKS (100 TIME STEPS EACH)", flush=True)
    print(f"Grid: Nx={args.nx}, Steps={args.steps}, dt={args.dt:.4e}, Total Time t_f={args.steps*args.dt:.4f}", flush=True)
    print("=" * 115, flush=True)

    all_results = []
    for meta in DYNAMIC_BENCHMARKS:
        res = run_benchmark(
            meta,
            n_steps=args.steps,
            dt=args.dt,
            nx=args.nx,
            out_dir=out_dir,
            artifact_dir=artifact_dir,
        )
        all_results.append(res)

    # Print summary table
    print("\n" + "=" * 125, flush=True)
    print("SUMMARY OF ALL 4 DYNAMIC BENCHMARKS (100 TIME STEPS EACH)", flush=True)
    print("=" * 125, flush=True)
    header = (
        f"| {'Benchmark Name':<32} | {'Unpreconditioned (AD)':<22} | {'S-AD-Schur Status':<18} | "
        f"{'Steps':<7} | {'Solver Time':<12} | {'Avg Newton':<11} | {'Avg GMRES':<10} | {'Rel L2(E)':<11} | {'Rel L2(T)':<11} |"
    )
    separator = (
        f"| :{'-'*30} | :{'-'*20} | :{'-'*16} | "
        f":{'-'*5}: | :{'-'*10}: | :{'-'*9}: | :{'-'*8}: | :{'-'*9}: | :{'-'*9}: |"
    )
    print(header, flush=True)
    print(separator, flush=True)

    for r in all_results:
        ad_str = "Stalled (step 1)" if r["ad_stalled"] else "Converged"
        schur_str = "**Converged**" if r["schur_converged"] else "Stalled"
        row = (
            f"| **{r['short_name']}** | {ad_str:<22} | {schur_str:<18} | "
            f"{r['steps_completed']:3d}/{r['n_steps']:3d} | {r['solver_time']:.2f}s | "
            f"{r['avg_newton']:.2f} | {r['avg_krylov']:.1f} | {r['rel_l2_E']:.2e} | {r['rel_l2_T']:.2e} |"
        )
        print(row, flush=True)
    print("=" * 125, flush=True)

    # Save summary JSON
    json_path = out_dir / "dynamic_benchmarks_summary.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved summary JSON to: {json_path}", flush=True)


if __name__ == "__main__":
    main()

