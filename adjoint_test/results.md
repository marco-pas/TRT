# Benchmark Results Tables

This document reports empirical solver metrics and gradient-method timings for the experiments described in [`README.md`](README.md). Open evaluations and hypotheses to test are listed in [`TODO.md`](TODO.md).

---

## 1. Cost Metric Definition: Calibrated Work Units (WU)

Outer GMRES iteration counts alone do not account for the inner diffusion sweeps performed inside a degree-$K$ polynomial preconditioner: Diagonal Schur ($K = 1$) performs $0$ inner sweeps per GMRES iteration, whereas degree-$K$ Schur preconditioners perform $K - 1$ inner scalar diffusion sweeps per GMRES iteration.

To compare total computational work fairly alongside wall-clock time, we report **calibrated Work Units**:

$$\text{WU} = N_A + c_S N_S, \qquad c_S = \frac{t(\tilde{A}\tilde{M}_K^{-1}) - t(\tilde{A}\tilde{M}_1^{-1})}{(K - 1)\,t(\tilde{A})},$$

where every term is defined as:
- $N_A$: total number of full coupled operator or Jacobian-vector products (`A-Ops` / `J-Ops`, equal to $N_{\text{GMRES}} + N_{\text{cycles}}$).
- $N_S = (K - 1)\,N_{\text{GMRES}}$: total number of inner scalar Schur complement sweeps `apply_S` (`S-Ops`).
- $t(\cdot)$: median device execution time of the fused operator call after XLA compilation warm-up.
- $c_S$: empirically measured marginal cost of one inner scalar Schur sweep relative to one full coupled matvec on the target hardware (clamped at a minimum floor of $0.050$).

---

## 2. Differentiation Modes: Compile Time, Evaluation Time, and Memory

All three gradient modes (`fwd`, `bwd`, `discrete_adjoint`) agree in gradient to $10^{-13}\text{–}10^{-9}$ in FP64:

| Gradient Mode | Mechanism | Memory Complexity | Marshak 1D ($N_x=256, K=10$) Compile / Eval | 2D Inclusion ($64^2, K=10$) Compile / Eval |
| :--- | :--- | :---: | :---: | :---: |
| **Forward AD** (`fwd`) | `jax.jacfwd` ($p = K - 1$ tangents) | $\mathcal{O}(N_p (m + p) N)$ | `52.39 s` / `4.79 ms` | `38.41 s` / `4.19 ms` |
| **Backward AD** (`bwd`) | `jax.value_and_grad` through Right-GMRES | $\mathcal{O}(N_p m K N)$ | `40.29 s` / `3.62 ms` | `33.01 s` / `4.15 ms` |
| **Discrete Adjoint** (`discrete_adjoint`) | Envelope Theorem + transposed MGS + $\widehat{J}^T, \widehat{M}^{-T}$ | $\mathcal{O}(N_p (m + K) N)$ | `29.92 s` / `3.76 ms` | `21.23 s` / `3.22 ms` |

---

## 3. Linear Stiff Su-Olson Benchmarks (`adjoint_test/`, $K = 6$, $\text{rtol} = 10^{-8}$)

Preconditioner baselines and optimized families (`chebyshev`, `neumann`, `spai`):
- `local-block`: pointwise $2 \times 2$ cell block inverse (neglects spatial radiation diffusion).
- `jacobi-schur`: exact block-LDU temperature elimination + $K$-step damped Jacobi ($\omega = 2/3$) on $S_{\text{schur}}$.
- `chebyshev-schur`: exact block-LDU + analytical Gershgorin-interval Chebyshev polynomial on $[\lambda_{\text{lo}}, 2]$.
- `adjoint-schur`: exact block-LDU + L-BFGS-B optimized polynomial/SPAI parameters $\theta^*$.
- `exact-schur`: CPU sparse direct `splu` factorization of $S_{\text{schur}}$ (reference iteration lower bound).

### Online Solve Iterations, Work Units, and Wall-Clock Time

| Benchmark Case | $c_S$ | `local-block` | `jacobi-schur` | `chebyshev-schur` | `adjoint-schur` *(Cheb / SPAI)* | `exact-schur` *(CPU `splu`)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1D Uniform** ($N_x=257, \Delta t=2, \epsilon=100$) | `0.050` | 410 it / 1535 ms | 36 it / 18.0 ms | 21 it / 27.2 WU (7.09 ms) | 23 it / 29.8 WU (8.32 ms) | 1 it / 5.58 ms *(92.7 ms LU)* |
| **1D Heterog.** ($N_x=129, \sigma\in[1,10^4]$) | `0.063` | 46 it / 187 ms | 22 it / 7.69 ms | 19 it / 26.0 WU (6.11 ms) | 14 it / 18.5–19.4 WU (3.58–3.65 ms) | 1 it / 1.90 ms *(83.3 ms LU)* |
| **1D Transfer** ($65 \to 257, \sigma\in[1,10^4]$) | `0.050` | 215 it / 771 ms | 33 it / 17.2 ms | 27 it / 37.0 WU (14.0 ms) | 25 it / 35.6 WU (9.95 ms, SPAI) | 1 it / 2.31 ms *(90.6 ms LU)* |
| **2D Uniform** ($257^2$, GPU) | `0.050` | 645 it / 2911 ms | 157 it / 126.6 ms | 57 it / 72.2 WU (63.4 ms) | 69–80 it / 87–101 WU (59.6–70.4 ms) | 1 it / 212.9 ms *(379 ms LU)* |
| **2D Heterog.** ($129^2, \sigma\in[1,10^4]$, GPU) | `0.077` | 154 it / 534 ms | 44 it / 39.7 ms | 23 it / 30.0 WU (13.5 ms) | 23 it / 30.0 WU (13.42 ms, SPAI) | 1 it / 159.2 ms *(76.1 ms LU)* |
| **2D Transfer** ($65^2 \to 257^2$, GPU) | `0.050` | 345 it / 1554 ms | 99 it / 81.9 ms | 46 it / 58.5 WU (51.9 ms) | 46 it / 58.5 WU (52.1 ms, SPAI) | 1 it / 389.8 ms *(369 ms LU)* |

### Offline Optimization Cost (Linear Heterogeneous & Coarse-Grid Training)

| Training Configuration | Preconditioner Family | $\dim\theta$ | L-BFGS-B Time | Function/Grad Evals | Test Solve Result |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **1D Heterogeneous** ($N_x=129, m=14$) | `adjoint-schur-cheb` | 5 | `0.87 s` | 18 | 14 it / 19.4 WU (3.65 ms) |
| | `adjoint-schur-neumann` | 5 | `0.74 s` | 16 | 14 it / 18.5 WU (3.58 ms) |
| | `adjoint-schur-spai` | 5 | `0.85 s` | 17 | 14 it / 18.5 WU (3.60 ms) |
| **1D Coarse Transfer** ($65 \to 257, m=12$) | `transfer-schur-cheb` | 5 | `0.72 s` | 14 | 26 it / 37.0 WU (10.42 ms) |
| | `transfer-schur-neumann` | 5 | `0.74 s` | 15 | 26 it / 37.0 WU (10.45 ms) |
| | `transfer-schur-spai` | 5 | `0.85 s` | 16 | 25 it / 35.6 WU (9.95 ms) |
| **2D Heterogeneous** ($129^2, m=14$) | `adjoint-schur-cheb` | 5 | `1.69 s` | 19 | 24 it / 31.2 WU (14.30 ms) |
| | `adjoint-schur-neumann` | 5 | `0.62 s` | 15 | 28 it / 36.3 WU (18.41 ms) |
| | `adjoint-schur-spai` | 5 | `1.34 s` | 18 | 23 it / 30.0 WU (13.42 ms) |
| **2D Coarse Transfer** ($65^2 \to 257^2, m=12$) | `transfer-schur-cheb` | 5 | `0.93 s` | 17 | 49 it / 62.2 WU (42.92 ms) |
| | `transfer-schur-neumann` | 5 | `0.66 s` | 15 | 58 it / 73.5 WU (57.30 ms) |
| | `transfer-schur-spai` | 5 | `0.79 s` | 16 | 46 it / 58.5 WU (52.06 ms) |

---

## 4. Coordinate-Scaled Nonlinear Gray TRT Benchmarks (`behavior_opt.py`)

Cumulative Right-GMRES iterations, Work Units, and total nonlinear JFNK wall-clock solve time across multi-step time integrations (converged PDE states match `spluSchur` to $10^{-12}\text{–}10^{-8}$ relative $L_2$ error):

| Nonlinear Benchmark Case | `local-block` | `jacobiSchur` | `chebSchur` (Gersh) | `backpropGMRES` (`bwd` / `fwd`) | `discAdjGMRES` (`discrete_adjoint`) | `spluSchur` *(CPU LU)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Perturbed Su-Olson** ($K=6, 64\to 256, 30$ steps) | 4493 it (5.59 s) | 1256 it (0.91 s) | 655 it (1.69 s) | 862 it (0.74 s) | — | 87 it (4.60 s) |
| **2a. Marshak Transfer** ($K=6, 64\to 256, 30$ steps, $c_S=0.050$) | *Stalled 18/30* | 3411 it (2.11 s) | 2498 it (2.94 s) | 2186 it (2835 WU, 1.63 s) | — | 343 it (12.69 s) |
| **2b. Marshak In-Situ** ($K=10, 256\to 256, 30$ steps) | *Stalled 18/30* | 2513 it (1.72 s) | 1521 it (1.48 s) | 1144 it (1981 WU, 1.20 s) | 1211 it (2092 WU, 1.29 s) | 343 it (11.43 s) |
| **3. Stiff MMS** ($K=6, 96\to 256, 25$ steps, $10^9\times\sigma$) | *Stalled 0/25* | 721 it (0.70 s) | 1658 it | 775 it (0.71 s) | 682 it *(K=10, 0.73 s)* | 165–369 it (6.78 s) |
| **4. 2D Inclusion** ($K=6, 24^2\to 64^2, 15$ steps, $10^3\times\sigma$) | 2842 it (7.35 s) | 972 it (0.84 s) | 508 it (1.92 s) | 661 it (0.72 s) | — | 156 it (10.66 s) |
