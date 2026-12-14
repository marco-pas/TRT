# Krylov Preconditioner Optimization: Forward AD, Backward AD, and Discrete Adjoint

This module tests whether an iterative Right-GMRES solve can be accelerated by optimizing a small vector of matrix-free Schur preconditioner weights $\theta \in \mathbb{R}^p$ ($p = K - 1 \le 9$) using **three exact differentiation methods**:
1. **Forward-mode AD** (`grad_mode="fwd"`, `jax.jacfwd`)
2. **Reverse-mode AD** (`grad_mode="bwd"`, `jax.value_and_grad`)
3. **Explicit Discrete Adjoint** (`grad_mode="discrete_adjoint"`, hand-derived via $\tilde{A}^T, \tilde{M}^{-T}$, zero Krylov AD)

Because $\theta$ only parameterizes the right preconditioner while GMRES multiplies by the exact operator, the converged solution $F(u^*) = 0$ is **strictly invariant**. Benchmark tables are reported in [`results.md`](results.md); open evaluations and hypotheses to test are tracked in [`TODO.md`](TODO.md).

## 1. Coupled System and Shifted-Chebyshev Schur Preconditioner

Implicit thermal radiative transfer couples radiation energy density $E$ (spatial diffusion + local exchange) to material temperature $T$ (cell-local exchange):

$$J = \begin{pmatrix} A_{EE} & B_{ET} \\ C_{TE} & D_{TT} \end{pmatrix}, \qquad M_{\text{phys}}(\theta)^{-1} = \begin{pmatrix} I & 0 \\ -D_{TT}^{-1} C_{TE} & I \end{pmatrix} \begin{pmatrix} \widetilde{S}(\theta)^{-1} & 0 \\ 0 & D_{TT}^{-1} \end{pmatrix} \begin{pmatrix} I & -B_{ET} D_{TT}^{-1} \\ 0 & I \end{pmatrix}.$$

Because $D_{TT}$ is diagonal, exact block-LDU elimination reduces preconditioning to approximating the scalar radiation **Schur complement** $S_{\text{schur}} = A_{EE} - B_{ET} D_{TT}^{-1} C_{TE}$. Let $S_{\text{diag}} = \operatorname{diag}(S_{\text{schur}})$ and $Z = I - S_{\text{diag}}^{-1} S_{\text{schur}}$ (where eigenvalues of $S_{\text{diag}}^{-1} S_{\text{schur}}$ lie in $(0, 2]$). We apply $K - 1$ matrix-free sweeps in the shifted Chebyshev basis $T_k(Z)$ with fixed $c_0 \equiv 1$:

$$t_0 = S_{\text{diag}}^{-1} r_S, \qquad t_1 = Z t_0, \qquad t_k = 2 Z t_{k-1} - t_{k-2}, \qquad \widetilde{S}(\theta)^{-1} r_S = t_0 + \sum_{k=1}^{K-1} \theta_k t_k.$$

## 2. Exact Cost Function Definition

Differentiating a fully converged linear solve $\tilde{A}\tilde{u}^* = \tilde{b}$ gives $\partial \tilde{u}^* / \partial \theta = 0$. Instead, we unroll a **fixed horizon of $m$ Right-GMRES iterations** from $\tilde{u}_0 = 0$, solving $(\tilde{A}\tilde{M}(\theta)^{-1}) v = \tilde{b}$ with $\tilde{u}_j = \tilde{M}(\theta)^{-1} v_j$. Right preconditioning ensures $\tilde{r}_j(\theta) = \tilde{b} - \tilde{A}\tilde{u}_j(\theta)$ is the **true unpreconditioned residual** (preventing Left-GMRES scaling cheats $\tilde{M}^{-1} \to 0$). Bounded L-BFGS-B minimizes:

$$\mathcal{J}(\theta) = \frac{1}{N_p}\sum_{s=1}^{N_p}\sum_{j=1}^{m} w_j \, \frac{1}{2}\log\!\left(\frac{\|\tilde{r}_j^{(s)}(\theta)\|_2^2 + \varepsilon_{\text{sq}}}{\|\tilde{b}^{(s)}\|_2^2 + \varepsilon_{\text{sq}}}\right) + \lambda_{\text{pos}} \sum_{q=1}^{N_q} \frac{1}{\beta}\log\!\Big(1 + e^{\beta(\varepsilon_{\text{pos}} - p_\theta(\lambda_q))}\Big) + \frac{\lambda_{\text{reg}}}{2}\|\theta - \theta_0\|_2^2$$

Every symbol in $\mathcal{J}(\theta)$ is defined explicitly:
- $\theta = (\theta_1, \dots, \theta_{K-1}) \in [-4, 4]^{K-1}$: free polynomial weights ($c_0 \equiv 1$ fixed; $\theta_0$ is the initial vector, $\theta_0 = 0$ for diagonal Schur or damped Jacobi projection).
- $s \in \{1, \dots, N_p\}$: index over independent linear training systems $\tilde{A}^{(s)} \tilde{u} = \tilde{b}^{(s)}$ with $\|\tilde{b}^{(s)}\|_2 = 1$ (see Section 3 for how $(\tilde{A}^{(s)}, \tilde{b}^{(s)})$ are constructed in the linear vs. nonlinear cases).
- $m \in \mathbb{N}$: fixed GMRES training horizon; $j \in \{1, \dots, m\}$: GMRES iteration index; $\varepsilon_{\text{sq}} = 10^{-30}$: safeguard floor against $\log(0)$.
- $w_j \ge 0$ ($\sum_{j=1}^m w_j = 1$): step weights. **Terminal weighting** sets $w_m = 1,\, w_{j<m} = 0$ (`adjoint_test/` and `discAdjGMRES`); **cumulative Givens weighting** sets $w_j = j / \sum_{l=1}^m l$ (AD trajectory option in `behavior_opt.py`).
- $p_\theta(\lambda) = 1 + \sum_{k=1}^{K-1} \theta_k T_k(1 - \lambda)$: preconditioner polynomial evaluated at $N_q$ Gauss-Lobatto nodes $\lambda_q = 1 - \cos\!\big(\frac{(q-1)\pi}{N_q - 1}\big) \in [0, 2]$.
- $\lambda_{\text{pos}} > 0,\, \beta > 0,\, \varepsilon_{\text{pos}} > 0$: softplus barrier weight, sharpness, and positivity floor enforcing $p_\theta(\lambda_q) \ge \varepsilon_{\text{pos}} > 0$ (symmetric positive definite $\widetilde{S}(\theta)^{-1}$).
- $\lambda_{\text{reg}} \ge 0$: Tikhonov $L_2$ regularization weight around $\theta_0$.

## 3. Linear vs. Nonlinear Case (How Nonlinearity Is Handled)

### Linear Case (`adjoint_test/`)
- Single fixed matrix $\tilde{A}^{(s)} \equiv A$ and preconditioner $\tilde{M}^{(s)}(\theta)^{-1} \equiv M_{\text{phys}}(\theta)^{-1}$ for all $s = 1, \dots, N_p$.
- $s$ indexes $N_p$ normalized smooth and random probe right-hand sides $\tilde{b}^{(s)}$. Once L-BFGS-B finds $\theta^*$, $\theta^*$ is frozen for full-convergence Right-GMRES solves (`rtol = 1e-8`) on the training mesh or zero-shot finer meshes.

### Nonlinear JFNK Case (`src/trt_jfnk/solvers/behavior_opt.py`)
At Newton iteration $k$, JFNK solves $\widehat{J}(y^{(k)})\,\Delta y = -\hat{F}(y^{(k)})$ with coordinate scaling $\widehat{J} = R^{-1} J S$ and $\widehat{M}(\theta)^{-1} = S^{-1} M_{\text{phys}}(\theta)^{-1} R$, using energy-consistent scales $S = \operatorname{diag}(E_{\text{ref}}, T_{\text{ref}})$ and $R = \operatorname{diag}(E_{\text{ref}}, E_{\text{ref}})$. **We do not backpropagate sequentially across outer Newton updates ($y^{(k)} \to y^{(k+1)}$), nor do we train on a single Newton step.** Instead, we use three decoupled stages:
1. **Record multiple Newton iterations (`collect_nonlinear_snapshots`)**: A short baseline run (3–6 time steps, recording 1–2 Newton iterations per step) stores $N_{\text{snap}} \approx 6\text{–}8$ states $u^{(s)}$ and normalized Newton residuals $\hat{b}^{(s)} = -\hat{F}(y^{(s)}) / \|\hat{F}(y^{(s)})\|_2$ (optionally paired with probes $\widehat{J}(y^{(s)})\,\delta y$, yielding $N_p$ systems). Sampling several Newton steps captures both steep initial wave-front residuals and smoother mid-Newton corrections so $\theta$ does not overfit one linearization.
2. **Optimize in parallel on frozen linearizations**: Each recorded Newton iterate $u^{(s)}$ defines an **independent, frozen linear system** with $\tilde{A}^{(s)} = \widehat{J}(y^{(s)})$ and $\tilde{M}^{(s)}(\theta)^{-1} = \widehat{M}(u^{(s)}; \theta)^{-1}$. During L-BFGS-B, `jax.vmap` differentiates $m$-step Right-GMRES independently on all $N_p$ frozen systems and averages their losses in $\mathcal{J}(\theta)$—no outer Newton re-solving occurs during training.
3. **Online JFNK solve (`run_nonlinear_right_gmres_trajectory`)**: Only the $K - 1$ scalar weights $\theta^*$ are frozen. At every online time step and Newton iteration $k$, the nonlinear physics inside the preconditioner—local blocks $(a, b, c, d)$ and conductivity $D(T^{(k)})$ in $S_{\text{schur}}(u^{(k)})$—is still recomputed dynamically from the current state $u^{(k)}$.

## 4. Three Differentiation Methods: Pros and Cons

| Method (`grad_mode`) | Mechanism for $\nabla_\theta \mathcal{J}$ | Memory | Pros | Cons |
| :--- | :--- | :---: | :--- | :--- |
| **Forward AD** (`fwd`) | `jax.jacfwd` propagates $p$ tangents in parallel through $m$-step GMRES | $\mathcal{O}(N_p (m + p) N)$ | No reverse tape; works directly on any loss or preconditioner; fast for small $p \lesssim 10$ | Compute scales linearly with parameter count $p$ |
| **Backward AD** (`bwd`) | `jax.value_and_grad` backpropagates through Arnoldi, QR/Givens, and $T_k$ sweeps | $\mathcal{O}(N_p m K N)$ | Cost independent of $p$; supports arbitrary step weights $w_j$ and preconditioner families | Stores forward sweep and QR tape; higher memory and XLA compile time |
| **Discrete Adjoint** (`discrete_adjoint`) | Pulls $\xi = -\tilde{A}^T \tilde{r}_m / \|\tilde{r}_m\|_2^2$ through transposed MGS, $\tilde{A}^T$, $\tilde{M}^{-T}$; QR derivative vanishes ($\partial \mathcal{J}/\partial y^* = 0$, Envelope Theorem) | $\mathcal{O}(N_p (m + K) N)$ | Zero AD inside GMRES; fastest compile/eval; ports to C++/Fortran/CuPy codes exposing $J^T$ | Requires hand-derived $\tilde{M}(\theta)^{-T}$ per preconditioner family; terminal loss $w_m = 1$ |

## 5. Diagnostic Figures and Quick Commands

![Inner Chebyshev diffusion sweeps and spatial radiation residual at m=10](figures/marshak_sweeps_and_adjoint.png)
![Polynomial spectral damping and Right-GMRES convergence across all 3 gradient methods](figures/spectral_and_gmres_trajectory.png)

```bash
# Linear Su-Olson tests (verifies fwd, bwd, discrete_adjoint parity, O(h^2) Taylor, 1D & 2D transfer)
/scratch/marcopas/.venv/bin/python3 adjoint_test/test_adjoint_su_olson.py -v

# Linear benchmarks (--dim grad-modes | 1d | 2d | all) & Nonlinear TRT tests/benchmarks
/scratch/marcopas/.venv/bin/python3 -m adjoint_test.benchmark_work_and_time --dim grad-modes
/scratch/marcopas/.venv/bin/python3 tests/test_behavior_opt_nonlinear.py
/scratch/marcopas/.venv/bin/python3 scripts/run_behavior_opt_nonlinear.py --case all

# Regenerate diagnostic figures
/scratch/marcopas/.venv/bin/python3 scripts/plot_gmres_sweep_adjoint.py
```
