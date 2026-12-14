# Thermal Radiative Transfer (TRT) Non-Linear Benchmarks

The gray TRT system couples radiation energy density $E(x, t)$ and material temperature $T(x, t)$:
$$\frac{\partial E}{\partial t} - \frac{\partial}{\partial x}\left(D(T)\frac{\partial E}{\partial x}\right) = -c \sigma_a(T)\left(E - a T^4\right) + Q_E$$
$$\frac{\partial e(T)}{\partial t} = c \sigma_a(T)\left(E - a T^4\right) + Q_T$$
with diffusion coefficient $D(T) = \frac{c}{3\sigma_a(T)}$, power-law opacity $\sigma_a(T) = \sigma_0 (T_{\text{ref}}/T_{\text{eff}})^p$, heat capacity $c_v(T) = c_{v0} + c_{v1} T^m$, and internal energy $e(T) = \int_0^T c_v(T') dT'$.

Four complementary benchmarks evaluate the Jacobian-Free Newton–Krylov (JFNK) solver across all 9 configurations ($N_x = 128$, 100 time steps). **Solver Time** measures cumulative time inside `newton_krylov`.

---

## Summary Overview of the 4 Benchmarks

| Benchmark | Primary Role | Active Non-Linearities | Reference Ground Truth | Key Solver Challenge |
| :--- | :--- | :--- | :--- | :--- |
| **1. Perturbed Su-Olson** | Physical Benchmarking | Non-linear EOS ($m = 3 + \delta$), cubic emission $T^4$ | Base linear state ($\delta = 0$) | FD difference quotient breakdown on $T^{4+\delta}$ |
| **2. Perturbed Marshak** | Physical Benchmarking | $E \ne a T^4$ decoupling, Kramers opacity ($p=3$), Robin BC | Converged Schur reference | Multiscale non-equilibrium precursor wave |
| **3. MMS Sine** | Code Verification | All 4 mechanisms ($D(T), \sigma(T), aT^4, c_v(T)$) | Exact analytic ($< 10^{-16}$) | Asymptotic $\mathcal{O}(\Delta x^2)$ order verification |
| **4. MMS Stiff** | Extreme Stress Test | 9 orders in $\sigma_a$, 12 orders in $E$, sinc peak | Exact analytic ($< 10^{-16}$) | Ill-conditioning ($\kappa > 10^{12}$); unpreconditioned stall |

---

## Solver Configurations: Scaling Policies & Physics Preconditioners

Each benchmark systematically evaluates 9 solver configurations combining **JVP evaluation**, **Scale Policy**, and **Physics Preconditioning**.

### 1. Scaling Policy (`ScalePolicy`)
In TRT, radiation energy density $E \sim a T^4$ and material temperature $T$ differ by orders of magnitude (e.g., $E \sim 10^{16}$ vs. $T \sim 10^4$ in stiff regimes). In unscaled Newton-Krylov, the residual norm is dominated by $E$, leaving $T$ corrections unconstrained.
- **`none`**: Identity scaling ($S = I, R = I$). Newton updates and GMRES residuals operate directly in raw physical units.
- **`global / state`**: Two-block frozen state and residual equilibration:
  $$x = S y, \quad \hat{F}(y) = R^{-1} F(S y), \quad S = \text{diag}(S_E I, S_T I)$$
  $$S_E = \max\left(E_{\text{ref}}, \|E\|_\infty, \text{floor}\right), \qquad S_T = \max\left(T_{\text{ref}}, \|T\|_\infty, \text{floor}\right)$$
  The scaled Jacobian $\hat{J} = R^{-1} J S$ operates on dimensionless variables $y \sim \mathcal{O}(1)$. GMRES minimizes the relative residual across both physics fields. Preconditioners receive physical vectors $v_{\text{phys}} = R v$, solve in physical units, and return scaled updates $\Delta y = S^{-1} \Delta u_{\text{phys}}$.

### 2. Physics Preconditioners
The discrete TRT Jacobian block structure is:
$$J = \begin{pmatrix} A & B \\ C & D_m \end{pmatrix} = \begin{pmatrix} I + \Delta t c \sigma_a + \Delta t (-\mathcal{L}_E) & \Delta t \frac{\partial}{\partial T}[-c \sigma_a(E - a T^4)] \\ -\Delta t c \sigma_a & c_v - \Delta t \frac{\partial}{\partial T}[c \sigma_a(E - a T^4)] \end{pmatrix}$$
where $A = \text{diag}(a) + \Delta t (-\mathcal{L}_E)$ contains spatial diffusion $-\mathcal{L}_E$, and $B = \text{diag}(b), C = \text{diag}(c), D_m = \text{diag}(d)$ are cell-local diagonals.

- **`none` ($P = I$)**: Unpreconditioned GMRES. Fails whenever optical thickness $\tau = \sigma_a \Delta x \gg 1$ or condition number $\kappa(J) > 10^6$.
- **`block diagonal` (`local-block`)**: Inverts the cell-local $2 \times 2$ matter-radiation coupling point-wise in $\mathcal{O}(N)$ operations, ignoring spatial diffusion:
  $$P_{\text{BD}}^{-1} \begin{pmatrix} r_E \\ r_T \end{pmatrix} = \begin{pmatrix} \frac{d}{ad - bc} r_E - \frac{b}{ad - bc} r_T \\ -\frac{c}{ad - bc} r_E + \frac{a}{ad - bc} r_T \end{pmatrix}$$
  *Role*: Analytically removes the stiff local absorption/emission timescale $\tau_{\text{relax}} \sim (\sigma_a c)^{-1}$. Clusters coupling eigenvalues around 1.
- **`Schur-Complement Preconditioners`**: Exact block LDU factorization eliminating the material temperature perturbation analytically:
  $$\delta T = D_m^{-1} (r_T - C \delta E)$$
  Substituting into the radiation block $A$ yields the reduced **Schur complement diffusion-reaction operator**:
  $$S = A - B D_m^{-1} C = \text{diag}\left(a - \frac{bc}{d}\right) + \Delta t (-\mathcal{L}_E)$$
  where $a - \frac{bc}{d} > 0$ is the effective absorption diagonal and $-\mathcal{L}_E$ is the spatial diffusion stencil. Solving $S \delta E = r_E - B D_m^{-1} r_T$ (followed by diagonal back-substitution for $\delta T$) simultaneously removes stiff local exchange **and** stiff spatial diffusion.

  We compare **three distinct methods to invert $S$**:

  | Schur Method | Mechanism for $S^{-1}$ | Pros | Cons |
  | :--- | :--- | :--- | :--- |
  | **`spluSchur`** (`schur-splu`) | **Sparse Direct LU** (`scipy.sparse.linalg.splu`) | • Exact machine-precision inverse of $S$.<br>• Fewest GMRES iterations (2.0–7.7/step).<br>• $\mathcal{O}(N)$ tridiagonal solve in 1D. | • Severe $\mathcal{O}(N^{1.5})\text{–}\mathcal{O}(N^2)$ fill-in and memory blowup in 2D/3D.<br>• Sequential factorization; poorly suited for GPUs. |
  | **`AMGSchur`** (`schur-amg`) | **Algebraic Multigrid** V-cycle (`pyamg` smoothed aggregation) | • Optimal $\mathcal{O}(N)$ work and memory in 1D, 2D, and 3D.<br>• Mesh-independent GMRES convergence (4.0–7.7/step).<br>• Handles unstructured grids and large jumps in $D(T)$. | • Non-trivial hierarchy setup cost per Newton step.<br>• Coarse-grid graph coarsening and communication bottleneck on GPUs. |
  | **`chebSchur`** (`schur-cheb`) | **Shifted Chebyshev Polynomial** ($K=6$ terms on $\tilde{S} = S_{\text{diag}}^{-1} S$) | • **100% matrix-free**: only $K-1=5$ stencil sweeps, zero setup/factorization.<br>• Native GPU/JAX vectorization & minimal communication.<br>• Matches AMG/SPLU on stiff & Marshak problems (5.0–7.7/step) with faster wall time than AMG. | • Fixed degree $K$ damps local/mid-frequency modes; iteration count grows as $\mathcal{O}(\sqrt{\kappa(S)})$ on very fine meshes unless $K$ is increased or paired with coarse correction. |

  Specifically, `chebSchur` evaluates the 3-term Chebyshev recurrence on the normalized neighbor-exchange operator $Z = I - S_{\text{diag}}^{-1} S$:
  $$\delta E \approx \sum_{k=0}^{K-1} c_k T_k(Z) \left( S_{\text{diag}}^{-1} r_S \right), \qquad \lambda(S_{\text{diag}}^{-1} S) \in [\lambda_{\text{lo}}, 2]$$
  where the spectral lower bound $\lambda_{\text{lo}}$ is estimated automatically via Gershgorin's circle theorem.

### 3. Summary of the 9 Configurations
1. **`FD`**: Finite Difference JVP ($\frac{F(u+\epsilon v) - F(u)}{\epsilon}$), No scaling, No preconditioner. Baseline; expensive and prone to truncation breakdown.
2. **`AD`**: Automatic Differentiation JVP (exact JAX JVP), No scaling, No preconditioner. Machine-precision derivatives; $1.5\times - 3.5\times$ faster per action than FD.
3. **`S-FD`**: Finite Difference JVP, State scaling, No preconditioner. Equilibrates dimensional norms before difference quotient evaluation.
4. **`S-AD`**: Automatic Differentiation JVP, State scaling, No preconditioner. Exact directional derivatives in balanced Krylov metric.
5. **`AD-BD`**: Automatic Differentiation JVP, No scaling, Local Block-Diagonal preconditioner. Pre-inverts point-wise emission/absorption in $\mathcal{O}(N)$ work.
6. **`S-AD-BD`**: Automatic Differentiation JVP, State scaling, Local Block-Diagonal preconditioner. Combines dimensional norm balance with local thermal pre-inversion.
7. **`S-AD-spluSchur`**: Automatic Differentiation JVP, State scaling, Schur complement preconditioner with sparse direct LU (`spluSchur`). Eliminates stiff local coupling and exactly solves 1D spatial diffusion.
8. **`S-AD-AMGSchur`**: Automatic Differentiation JVP, State scaling, Schur complement preconditioner with Algebraic Multigrid V-cycles (`AMGSchur`). Scalable multigrid formulation generalizing to 2D/3D radiation transfer.
9. **`S-AD-chebSchur`**: Automatic Differentiation JVP, State scaling, Schur complement preconditioner with $K=6$ shifted Chebyshev polynomial (`chebSchur`). Purely stencil-based, factorization-free approximate Schur inverse ideal for GPUs and extreme stiffness.

---

## 1. Perturbed Su-Olson Benchmark ($m = 3 + \delta, \delta = 0.01$)

### Theory
The standard Su-Olson problem assumes a cubic Debye heat capacity ($c_v = \alpha T^3, m=3$), which linearizes the material equation under $v = a T^4$. Real high-energy-density media deviate from Debye scaling due to ionization. We introduce an exponent perturbation:
$$m = 3 + \delta, \quad \delta = 0.01 \implies c_v(T) = c_{v0} + \alpha T^{3+\delta}, \quad e(T) = c_{v0} T + \frac{\alpha}{4+\delta} T^{4+\delta}$$
Taylor expansion around $\delta = 0$ reveals the non-linear logarithmic sensitivity:
$$e_\delta(T) = e_0(T) + \delta \left[ \frac{\alpha}{4} T^4 \left( \ln T - \frac{1}{4} \right) \right] + \mathcal{O}(\delta^2)$$

- **Setup**: Periodic domain $x \in [-5, 5]$, $N_x = 128$, $\Delta t = 5 \times 10^{-4}$ (100 steps to $t=0.05$), $D = 1/3, \sigma_0 = 1.0, c_{v0} = 0.05, \alpha = 4.0$, Gaussian source pulse active for $t \in [0, 0.02]$.

### Results (128 points, 100 steps)
| Label | JVP | Scale policy | Physics preconditioner | Status | Steps | Solver Time (s) | Avg GMRES/Step | $\Delta T$ ($L_2$) |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **FD** | finite difference | none | none | Stalled (step 14) | 14/100 | 5.71 | 29.8 | $2.639 \times 10^{-2}$ |
| **AD** | automatic diff | none | none | **Converged** | 100/100 | 25.59 | 26.7 | $1.316 \times 10^{-4}$ |
| **S-FD** | finite difference | global | none | Stalled (step 14) | 14/100 | 5.73 | 29.8 | $2.639 \times 10^{-2}$ |
| **S-AD** | automatic diff | global/local | none | **Converged** | 100/100 | 26.43 | 26.8 | $1.316 \times 10^{-4}$ |
| **AD-BD** | automatic diff | none | block diagonal | **Converged** | 100/100 | 27.95 | 13.1 | $1.316 \times 10^{-4}$ |
| **S-AD-BD** | automatic diff | global/local | block diagonal | **Converged** | 100/100 | 28.51 | 13.1 | $1.316 \times 10^{-4}$ |
| **S-AD-spluSchur** | automatic diff | global/local | spluSchur | **Converged** | 100/100 | 26.45 | **2.0** | $1.316 \times 10^{-4}$ |
| **S-AD-AMGSchur** | automatic diff | global/local | AMGSchur | **Converged** | 100/100 | 28.59 | **5.1** | $1.316 \times 10^{-4}$ |
| **S-AD-chebSchur** | automatic diff | global/local | chebSchur | **Converged** | 100/100 | 27.04 | **5.3** | $1.316 \times 10^{-4}$ |

- **Key Takeaways**:
  1. Finite difference JVP fails at step 14 because difference quotient errors on $T^{4+\delta}$ corrupt GMRES orthogonalization. Exact AD JVP converges smoothly.
  2. Block-diagonal preconditioning cuts GMRES iterations in half (26.8 $\to$ 13.1).
  3. All three Schur methods dramatically reduce Krylov iterations: **2.0** (`spluSchur`), **5.1** (`AMGSchur`), and **5.3** (`chebSchur`), with `chebSchur` executing faster than `AMGSchur` (27.04s vs 28.59s).
- **Plots**: `results/perturbed_su_olson/su_olson_perturbed_comparison_<LABEL>.png`
- **Run Command**:
  ```bash
  PYTHONPATH=src /scratch/marcopas/.venv/bin/python3 scripts/compare_perturbed_su_olson.py --nx 128 --steps 100 --dt 0.0005 --delta 0.01
  ```

---

## 2. Perturbed (Non-Equilibrium) Marshak Wave Benchmark

### Theory
Classical Marshak diffusion assumes equilibrium ($E = a T^4$). When **equilibrium is not reached yet** ($E \ne a T^4$), radiation and matter decouple into two separate equations coupled by finite exchange rate $c \sigma_a(T)(E - a T^4)$:
$$\frac{\partial E}{\partial t} - \frac{\partial}{\partial x}\left(D(T)\frac{\partial E}{\partial x}\right) = -c \sigma_a(T)\left(E - a T^4\right), \qquad c_v \frac{\partial T}{\partial t} = c \sigma_a(T)\left(E - a T^4\right)$$
with Kramers opacity $\sigma_a(T) = \sigma_0 T^{-3} \implies D(T) \propto T^3$ and non-linear Marshak Robin boundary condition at $x = 0$:
$$E(0, t) - 2 D(T(0, t)) \left.\frac{\partial E}{\partial x}\right|_{x=0} = a T_{\text{bath}}^4$$
Radiation diffuses ahead of the thermal wave, creating a non-equilibrium precursor where $E \gg a T^4$ (up to $40\times$).

- **Setup**: Domain $x \in [0, 1.0]$, $N_x = 128$, $\Delta t = 0.001$ (100 steps to $t=0.10$), $T_{\text{cold}} = 0.2, T_{\text{bath}} = 1.0, c_v = 1.0, \sigma_0 = 1.0, p = 3.0$.

### Results (128 points, 100 steps)
| Label | JVP | Scale policy | Physics preconditioner | Status | Steps | Solver Time (s) | Avg GMRES/Step | Rel $L_2(T)$ |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **FD** | finite difference | none | none | **Converged** | 100/100 | 59.84 | 16.2 | $2.264 \times 10^{-10}$ |
| **AD** | automatic diff | none | none | **Converged** | 100/100 | **50.97** | 16.2 | $2.259 \times 10^{-10}$ |
| **S-FD** | finite difference | global | none | **Converged** | 100/100 | 64.80 | 17.2 | $1.068 \times 10^{-10}$ |
| **S-AD** | automatic diff | global/local | none | **Converged** | 100/100 | 55.23 | 16.9 | $1.065 \times 10^{-10}$ |
| **AD-BD** | automatic diff | none | block diagonal | **Converged** | 100/100 | 54.63 | 15.2 | $1.814 \times 10^{-10}$ |
| **S-AD-BD** | automatic diff | global/local | block diagonal | **Converged** | 100/100 | 58.74 | 15.8 | $9.424 \times 10^{-11}$ |
| **S-AD-spluSchur** | automatic diff | global/local | spluSchur | **Converged** | 100/100 | 59.04 | **7.7** | $0.000 \times 10^{00}$ |
| **S-AD-AMGSchur** | automatic diff | global/local | AMGSchur | **Converged** | 100/100 | 59.78 | **7.7** | $2.291 \times 10^{-12}$ |
| **S-AD-chebSchur** | automatic diff | global/local | chebSchur | **Converged** | 100/100 | 57.50 | **7.7** | $3.315 \times 10^{-11}$ |

- **Key Takeaways**:
  1. AD evaluates exact directional derivatives without perturbation error, outperforming FD in runtime (50.97s vs 59.84s).
  2. All three Schur preconditioners (`spluSchur`, `AMGSchur`, and `chebSchur`) achieve the exact same GMRES iteration count (**7.7 iterations/step**, more than $2\times$ fewer than unpreconditioned), with `S-AD-chebSchur` achieving the fastest wall-clock time among all Schur methods (57.50s).
- **Plots**: `results/marshak/marshak_comparison_<LABEL>.png`
- **Run Command**:
  ```bash
  PYTHONPATH=src /scratch/marcopas/.venv/bin/python3 scripts/compare_nonequilibrium_marshak.py --nx 128 --steps 100 --dt 0.001
  ```

---

## 3. MMS Sine Benchmark (Smooth Manufactured Solution)

### Theory
The Method of Manufactured Solutions (MMS) prescribes smooth trigonometric fields:
$$T_{\text{exact}}(x, t) = T_0 + T_1 \sin\left(\frac{2\pi x}{L}\right) e^{-\lambda_T t}, \qquad E_{\text{exact}}(x, t) = E_0 + E_1 \cos\left(\frac{2\pi x}{L}\right) e^{-\lambda_E t}$$
with $T_0 = 1.0, T_1 = 0.2, E_0 = 1.0, E_1 = 0.3$. Exact source terms $Q_E, Q_T$ derived via SymPy provide machine-precision ground truth ($< 10^{-16}$) to verify spatial second-order accuracy $\mathcal{O}(\Delta x^2)$.

- **Setup**: Periodic domain $x \in [0, 1.0]$, $N_x = 128$, $\Delta t = 2 \times 10^{-4}$ (100 steps to $t=0.02$), $p = 3, m = 3$.

### Results (128 points, 100 steps)
| Label | JVP | Scale policy | Physics preconditioner | Status | Steps | Solver Time (s) | Avg GMRES/Step | Rel $L_2(T)$ |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **FD** | finite difference | none | none | **Converged** | 100/100 | 49.96 | 23.0 | $2.018 \times 10^{-7}$ |
| **AD** | automatic diff | none | none | **Converged** | 100/100 | **38.81** | 23.0 | $2.018 \times 10^{-7}$ |
| **S-FD** | finite difference | global | none | **Converged** | 100/100 | 53.99 | 23.0 | $2.018 \times 10^{-7}$ |
| **S-AD** | automatic diff | global/local | none | **Converged** | 100/100 | 44.34 | 22.8 | $2.018 \times 10^{-7}$ |
| **AD-BD** | automatic diff | none | block diagonal | **Converged** | 100/100 | 40.49 | 7.6 | $2.018 \times 10^{-7}$ |
| **S-AD-BD** | automatic diff | global/local | block diagonal | **Converged** | 100/100 | 45.49 | 7.7 | $2.018 \times 10^{-7}$ |
| **S-AD-spluSchur** | automatic diff | global/local | spluSchur | **Converged** | 100/100 | 44.50 | **3.0** | $2.018 \times 10^{-7}$ |
| **S-AD-AMGSchur** | automatic diff | global/local | AMGSchur | **Converged** | 100/100 | 47.32 | **4.0** | $2.018 \times 10^{-7}$ |
| **S-AD-chebSchur** | automatic diff | global/local | chebSchur | **Converged** | 100/100 | 45.43 | **5.0** | $2.018 \times 10^{-7}$ |

- **Key Takeaways**:
  1. In the smooth regime, all 9 methods converge with identical discretization error ($L_2(E) = 2.025 \times 10^{-5}, L_2(T) = 2.018 \times 10^{-7}$).
  2. AD is faster per step than FD, saving substantial runtime across 100 steps (38.81s vs 49.96s).
  3. Schur preconditioning cuts GMRES iterations from 23.0 down to **3.0** (`spluSchur`), **4.0** (`AMGSchur`), and **5.0** (`chebSchur`), with `chebSchur` outperforming `AMGSchur` in total solve time (45.43s vs 47.32s).
- **Plots**: `results/mms/mms_comparison_<LABEL>.png` and `results/mms/mms_convergence_rates.png`
- **Run Command**:
  ```bash
  PYTHONPATH=src /scratch/marcopas/.venv/bin/python3 scripts/compare_normal_mms_methods.py --nx 128 --steps 100 --dt 0.0002
  ```

---

## 4. MMS Stiff Benchmark (Multiscale Sinc-Exponential Solution)

### Theory
Models extreme High-Energy-Density Physics (HEDP) contrasts ($T \in [10, 10^4]$, $E \in [10^4, 10^{16}]$, $\sigma_a \in [1, 10^9]$) using a squared sinc function modulated by a Gaussian envelope:
$$\phi(x) = \left[ \frac{\sin(z)}{z} \exp\left(-\frac{(x - x_0)^2}{2 w^2}\right) \right]^2, \quad z = \frac{x - x_0}{s}$$
$$T_{\text{exact}}(x, t) = T_{\text{cold}} + (T_{\text{hot}} - T_{\text{cold}}) \phi(x) e^{-\lambda_T t}, \qquad E_{\text{exact}}(x, t) = E_{\text{cold}} + (E_{\text{hot}} - E_{\text{cold}}) \phi(x) e^{-\lambda_E t}$$
with $x_0 = 0.5, s = 0.06, w = 0.10$. Guarantees strict positivity, $C^\infty$ smoothness, and machine-zero periodic boundaries. The 9-order variation in opacity produces Jacobian condition numbers $\kappa > 10^{12}$.

- **Setup**: Periodic domain $x \in [0, 1.0]$, $N_x = 128$, $\Delta t = 10^{-5}$ (100 steps to $t=10^{-3}$), $p = 3, m = 3$.

### Results (128 points, 100 steps)
| Label | JVP | Scale policy | Physics preconditioner | Status | Steps | Solver Time (s) | Avg GMRES/Step | Rel $L_2(T)$ |
| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **FD** | finite difference | none | none | Stalled (step 1) | 1/100 | 1.20 | 60.0 | $4.993 \times 10^{-7}$ |
| **AD** | automatic diff | none | none | Stalled (step 1) | 1/100 | 0.32 | 60.0 | $4.993 \times 10^{-7}$ |
| **S-FD** | finite difference | global | none | Stalled (step 1) | 1/100 | 0.40 | 60.0 | $4.993 \times 10^{-7}$ |
| **S-AD** | automatic diff | global/local | none | Stalled (step 1) | 1/100 | 0.49 | 60.0 | $4.993 \times 10^{-7}$ |
| **AD-BD** | automatic diff | none | block diagonal | **Converged** | 100/100 | **48.94** | 10.5 | $4.262 \times 10^{-4}$ |
| **S-AD-BD** | automatic diff | global/local | block diagonal | **Converged** | 100/100 | 53.78 | 9.6 | $4.262 \times 10^{-4}$ |
| **S-AD-spluSchur** | automatic diff | global/local | spluSchur | **Converged** | 100/100 | 52.85 | **6.0** | $4.262 \times 10^{-4}$ |
| **S-AD-AMGSchur** | automatic diff | global/local | AMGSchur | **Converged** | 100/100 | 54.68 | **6.0** | $4.262 \times 10^{-4}$ |
| **S-AD-chebSchur** | automatic diff | global/local | chebSchur | **Converged** | 100/100 | 52.87 | **6.0** | $4.262 \times 10^{-4}$ |

- **Key Takeaways**:
  1. All 4 unpreconditioned solvers (`FD`, `AD`, `S-FD`, `S-AD`) fail at step 1 due to the condition number $\kappa > 10^{12}$. Automatic differentiation alone cannot overcome ill-conditioning; physics preconditioning is mathematically mandatory in stiff TRT.
  2. Block-diagonal preconditioning eliminates the stiff point coupling $\tau_{\text{relax}} \sim (\sigma_a c)^{-1}$, enabling robust 100-step convergence.
  3. All three Schur preconditioners (`spluSchur`, `AMGSchur`, and `chebSchur`) achieve the exact same **6.0 GMRES iterations/step** (a 40% reduction over Block-Diagonal), proving that a matrix-free 6-term Chebyshev polynomial matches exact direct LU and Algebraic Multigrid iteration-for-iteration even under extreme 9-order opacity variation.
- **Plots**: `results/mms_stiff/mms_stiff_comparison_<LABEL>.png` and `results/mms_stiff/mms_stiff_convergence.png`
- **Run Command**:
  ```bash
  PYTHONPATH=src /scratch/marcopas/.venv/bin/python3 scripts/compare_stiff_methods.py --nx 128 --steps 100 --dt 1e-5
  ```
