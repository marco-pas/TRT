# Open Evaluations, Hypotheses to Test, and Roadmap

The items below are **candidate interpretations, numerical limitations, and solver extensions** that require systematic experimental testing before drawing final conclusions.

## 1. Hypotheses & Evaluations to Test

- [ ] **Spectral clustering vs. uniform-spectrum regimes**: Test across controlled opacity contrasts ($\sigma_{\text{max}} / \sigma_{\text{min}} \in [1, 10^9]$) when trajectory-optimized polynomials outperform analytical Gershgorin Chebyshev (clustered/gapped spectra across fronts and material interfaces) versus when classical minimax Chebyshev is already optimal (dense continuous spectra on uniform slabs).
- [ ] **Polynomial degree $K$ for coarse-to-fine transfer vs. target-grid tuning**: Quantify how coarse-grid spectral cutoffs ($\lambda_{\min,\text{coarse}} \propto \Delta x_{\text{coarse}}^2$) limit high-degree ($K \ge 8$) zero-shot transfer to fine grids, versus in-situ tuning directly on the fine grid.
- [ ] **Three differentiation methods (`fwd`, `bwd`, `discrete_adjoint`) scaling study**: Benchmark compile time, peak GPU memory, and per-step L-BFGS-B evaluation cost systematically as parameter dimension $p$, GMRES horizon $m$, and grid size $N$ increase to larger 2D/3D problems.
- [ ] **Terminal ($w_m = 1$) vs. cumulative Givens ($w_j \propto j$) cost functions**: Evaluate whether penalizing intermediate GMRES steps improves online restarted-GMRES stability or changes learned polynomial roots compared to terminal horizon optimization.
- [ ] **Training horizon spatial reach $m(K - 1)$ vs. grid resolution $N_x$**: Because each inner sweep exchanges information only with nearest-neighbor cells, $m$ steps of degree-$K$ GMRES span at most $m(K - 1)$ cells. Test how $m(K - 1) \ll N_x$ affects global low-frequency damping.
- [ ] **Omitted nonlinear conductivity derivative in $S_{\text{schur}}$**: Measure the outer-GMRES iteration penalty from freezing $D(T)$ inside $S_{\text{schur}}$ (which omits the exact Jacobian transport term $-\nabla \cdot (D'(T)\,\delta T\,\nabla E)$ across steep thermal fronts).
- [ ] **Training probe vector distribution**: Compare actual Newton residuals $-\hat{F}(y)$ and Jacobian image probes $\widehat{J}\delta y$ against uncorrelated random probes across $10^4\times\text{–}10^9\times$ opacity jumps.

## 2. Planned Solver & Precision Extensions

- [ ] **Complete nonlinear table coverage across all three gradient modes**: Run `fwd`, `bwd`, and `discrete_adjoint` at matched polynomial orders ($K = 6$ and $K = 10$, both coarse-transfer and in-situ) across all four nonlinear TRT benchmarks in [`results.md`](results.md).
- [ ] **Two-level differentiable geometric multigrid (`gmg-cheb-schur`)**: Pair the polynomial Schur smoother with a coarse-grid correction to test whether $\mathcal{O}(N_x)$ outer iteration growth on fine meshes can be eliminated.
- [ ] **Parameter-free 4th-kind Chebyshev baseline (Lottes 2023)**: Add $\lambda_{\text{lo}}$-free 4th-kind Chebyshev smoothing as an analytical baseline in [`preconditioners.py`](preconditioners.py) and `behavior_opt.py`.
- [ ] **Single/mixed-precision (FP32) robustness and adaptive re-tuning**: Test learned preconditioners under FP32 Krylov arithmetic (H4) and evaluate automated re-tuning triggers when outer GMRES iteration counts spike during transient wave breakouts.
