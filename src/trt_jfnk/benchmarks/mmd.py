"""Method of Manufactured Dynamics (MMD) Suite for Thermal Radiative Transfer.

Provides 4 distinct dynamic, moving, and morphing non-linear TRT benchmarks:
1. 'sinc':           Dynamic Moving Sinc-Gaussian Packet
2. 'super_gaussian': Dynamic Super-Gaussian (Hohlraum / Laser Top-Hat Drive)
3. 'tanh_ablation':  Periodic Double-Tanh (Moving Radiative Ablation Shock Front)
4. 'barenblatt':     Dynamic Self-Similar Barenblatt-Marshak Wave

Each benchmark evaluates moving internal interfaces with velocity v, contraction rate alpha,
and multiscale thermal stiffness (T in [10, 1000] eV, E in [10^4, 10^12], sigma_a spans 10^6).
Exact analytical conservation sources Q_E(x, t) and Q_T(x, t) derived via SymPy guarantee machine-precision
ground truth (< 10^-16) while evaluating whether JFNK solvers and physics preconditioners can stably
track rapid non-linear dynamics without stalling or losing positivity.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal, Tuple

import jax
import jax.numpy as jnp
import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import splu
import sympy as sp

from trt_jfnk.discretization.diffusion import harmonic_mean

MMDProfileType = Literal["sinc", "super_gaussian", "tanh_ablation", "barenblatt"]


@dataclass(frozen=True)
class MMDConfig:
    """Configuration for Method of Manufactured Dynamics (MMD)."""

    profile_type: MMDProfileType = "tanh_ablation"
    L: float = 1.0
    x0: float = 0.5
    v_peak: float = 1.0
    w0: float = 0.20
    alpha_w: float = 0.5
    delta0: float = 0.05
    alpha_d: float = 0.5
    s0: float = 0.08
    alpha_s: float = 0.5
    super_k: int = 3
    barenblatt_eps: float = 0.08
    T_cold: float = 10.0
    T_hot: float = 1000.0
    p: int = 3
    m: int = 3
    sigma0: float = 1.0
    c: float = 1.0
    a: float = 1.0
    cv0: float = 0.1
    cv1: float = 1.0
    lambda_E: float = 0.1
    lambda_T: float = 0.2
    floor: float = 1.0e-4

    @property
    def T_ref(self) -> float:
        return self.T_hot

    @property
    def E_cold(self) -> float:
        return self.a * (self.T_cold**4)

    @property
    def E_hot(self) -> float:
        return self.a * (self.T_hot**4)


class SymbolicMMD:
    """Symbolic derivation of exact manufactured dynamic fields and balance sources via SymPy."""

    def __init__(self, config: MMDConfig | None = None) -> None:
        self.config = config if config is not None else MMDConfig()
        cfg = self.config

        x_sym, t_sym = sp.symbols("x t", real=True)

        xc = cfg.x0 + cfg.v_peak * t_sym
        w_t = cfg.w0 * (1.0 - cfg.alpha_w * t_sym)
        dx_periodic = (cfg.L / sp.pi) * sp.sin(sp.pi * (x_sym - xc) / cfg.L)
        s_x = sp.sin(sp.pi * (x_sym - xc) / cfg.L)

        # 1. Profile formulation based on profile_type
        if cfg.profile_type == "sinc":
            s_t = cfg.s0 * (1.0 - cfg.alpha_s * t_sym)
            z = dx_periodic / s_t
            phi_sym = (sp.sinc(z) * sp.exp(-(dx_periodic**2) / (2.0 * w_t**2))) ** 2

        elif cfg.profile_type == "super_gaussian":
            phi_sym = sp.exp(-((dx_periodic / w_t) ** 2) ** cfg.super_k)

        elif cfg.profile_type == "tanh_ablation":
            delta_t = cfg.delta0 * (1.0 - cfg.alpha_d * t_sym)
            s_edge = sp.sin(sp.pi * w_t / cfg.L)
            delta_s = (2.0 * sp.pi**2 * w_t / cfg.L**2) * delta_t
            arg = (s_edge**2 - s_x**2) / delta_s
            phi_sym = 0.5 * (1.0 + sp.tanh(arg))

        elif cfg.profile_type == "barenblatt":
            s_edge = sp.sin(sp.pi * w_t / cfg.L)
            u_bar = 1.0 - (s_x / s_edge) ** 2
            eps = cfg.barenblatt_eps
            u_reg = 0.5 * (u_bar + sp.sqrt(u_bar**2 + eps**2))
            norm_val = (0.5 * (1.0 + sp.sqrt(1.0 + eps**2))) ** (1.0 / 3.0)
            phi_sym = (u_reg ** sp.Rational(1, 3)) / norm_val

        else:
            raise ValueError(f"Unknown profile_type: {cfg.profile_type}")

        # 2. Non-linear temperature and radiation fields
        T_sym = cfg.T_cold + (cfg.T_hot - cfg.T_cold) * phi_sym * sp.exp(-cfg.lambda_T * t_sym)
        E_sym = cfg.E_cold + (cfg.E_hot - cfg.E_cold) * phi_sym * sp.exp(-cfg.lambda_E * t_sym)

        # 3. Constitutive models
        T_eff = sp.sqrt(T_sym**2 + cfg.floor**2)
        sigma_sym = cfg.sigma0 * (cfg.T_ref / T_eff) ** cfg.p
        D_sym = cfg.c / (3.0 * sigma_sym)

        cv_sym = cfg.cv0 + cfg.cv1 * (T_sym / cfg.T_ref) ** cfg.m
        de_dt = cv_sym * sp.diff(T_sym, t_sym)

        # 4. Conservation source terms
        dE_dx = sp.diff(E_sym, x_sym)
        flux = D_sym * dE_dx
        div_flux = sp.diff(flux, x_sym)
        coupling = sigma_sym * (E_sym - cfg.a * T_sym**4)

        QE_sym = sp.diff(E_sym, t_sym) - div_flux + coupling
        QT_sym = de_dt - coupling

        # Lambdify to fast NumPy functions
        self.f_E_exact = sp.lambdify((x_sym, t_sym), E_sym, modules="numpy")
        self.f_T_exact = sp.lambdify((x_sym, t_sym), T_sym, modules="numpy")
        self.f_QE = sp.lambdify((x_sym, t_sym), QE_sym, modules="numpy")
        self.f_QT = sp.lambdify((x_sym, t_sym), QT_sym, modules="numpy")
        self.f_phi = sp.lambdify((x_sym, t_sym), phi_sym, modules="numpy")


class MMDProblem1D:
    """1D Cell-Centered Finite-Volume Problem for Method of Manufactured Dynamics (MMD)."""

    def __init__(
        self,
        nx: int = 128,
        config: MMDConfig | None = None,
        symbolic: SymbolicMMD | None = None,
    ) -> None:
        self.nx = int(nx)
        self.config = config if config is not None else MMDConfig()
        self.symbolic = symbolic if symbolic is not None else SymbolicMMD(self.config)
        self.dx = self.config.L / self.nx
        self.size = self.nx
        self.total_size = 2 * self.nx
        self.x = (jnp.arange(self.nx) + 0.5) * self.dx

    def pack(self, E: jnp.ndarray, T: jnp.ndarray) -> jnp.ndarray:
        return jnp.concatenate((E, T))

    def unpack(self, u: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        return u[: self.nx], u[self.nx :]

    def exact_solution(self, t: float) -> jnp.ndarray:
        x_np = np.asarray(self.x)
        E = jnp.asarray(self.symbolic.f_E_exact(x_np, t))
        T = jnp.asarray(self.symbolic.f_T_exact(x_np, t))
        return self.pack(E, T)

    def initial(self) -> jnp.ndarray:
        return self.exact_solution(0.0)

    def dynamic_phi(self, time: float) -> jnp.ndarray:
        return jnp.asarray(self.symbolic.f_phi(np.asarray(self.x), time))

    def internal_energy(self, T: jnp.ndarray) -> jnp.ndarray:
        cfg = self.config
        return cfg.cv0 * T + (cfg.cv1 * cfg.T_ref / (cfg.m + 1.0)) * (T / cfg.T_ref) ** (
            cfg.m + 1.0
        )

    def heat_capacity(self, T: jnp.ndarray) -> jnp.ndarray:
        cfg = self.config
        return cfg.cv0 + cfg.cv1 * (T / cfg.T_ref) ** cfg.m

    def coefficients(self, T: jnp.ndarray) -> tuple[jnp.ndarray, jnp.ndarray]:
        T_eff = jnp.sqrt(T**2 + self.config.floor**2)
        sigma = self.config.sigma0 * (self.config.T_ref / T_eff) ** self.config.p
        D = self.config.c / (3.0 * sigma)
        return sigma, D

    def diffusion(self, E: jnp.ndarray, T: jnp.ndarray) -> jnp.ndarray:
        """Periodic cell-centered diffusion with harmonic face averaging."""
        _, D = self.coefficients(T)
        D_faces = harmonic_mean(D, jnp.roll(D, -1))
        flux = -D_faces * (jnp.roll(E, -1) - E) / self.dx
        return -(flux - jnp.roll(flux, 1)) / self.dx

    def residual(
        self,
        new_state: jnp.ndarray,
        old_state: jnp.ndarray,
        dt: float,
        time: float,
    ) -> jnp.ndarray:
        E, T = self.unpack(new_state)
        E0, T0 = self.unpack(old_state)

        sigma, _ = self.coefficients(T)
        g = sigma * (E - self.config.a * (T**4))
        diff = self.diffusion(E, T)

        x_np = np.asarray(self.x)
        q_E = jnp.asarray(self.symbolic.f_QE(x_np, time))
        q_T = jnp.asarray(self.symbolic.f_QT(x_np, time))

        res_E = E - E0 - dt * (diff - g + q_E)
        res_T = self.internal_energy(T) - self.internal_energy(T0) - dt * (g + q_T)
        return self.pack(res_E, res_T)

    def admissible(self, u: jnp.ndarray) -> jnp.ndarray:
        E, T = self.unpack(u)
        return jnp.all(jnp.isfinite(u)) & jnp.all(E > 0.0) & jnp.all(T > 0.0)

    def local_blocks(self, u: jnp.ndarray, dt: float):
        """Cell-local 2x2 physical Jacobian blocks."""
        E, T = self.unpack(u)
        sigma, _ = self.coefficients(T)
        T_eff = jnp.sqrt(T**2 + self.config.floor**2)

        sp = -self.config.p * sigma * T / (T_eff**2)
        g_T = sp * (E - self.config.a * (T**4)) - 4.0 * self.config.a * sigma * (T**3)
        cv = self.heat_capacity(T)

        a = 1.0 + dt * sigma
        b = dt * g_T
        c = -dt * sigma
        d = cv - dt * g_T
        return a, b, c, d

    def negative_diffusion_matrix(self, u: jnp.ndarray):
        """Sparse periodic negative diffusion matrix -L_E with harmonic face conductances."""
        _, T = self.unpack(u)
        _, D = self.coefficients(T)
        D_np = np.asarray(D)
        w = 2.0 * D_np * np.roll(D_np, -1) / (D_np + np.roll(D_np, -1)) / (self.dx**2)

        rows, cols, vals = [], [], []
        for i in range(self.nx):
            ip = (i + 1) % self.nx
            im = (i - 1 + self.nx) % self.nx
            rows.extend([i, i, i])
            cols.extend([i, ip, im])
            vals.extend([w[i] + w[im], -w[i], -w[im]])
        return coo_matrix((vals, (rows, cols)), shape=(self.nx, self.nx)).tocsc()

    def preconditioner(self, dt: float, kind: str = "schur") -> Callable | None:
        if kind == "none":
            return None

        def factory(u, context):
            a, b, c, d = self.local_blocks(u, dt)
            if kind == "local-block":
                det = a * d - b * c
                if bool(jnp.any(jnp.abs(det) < 1e-20)):
                    raise RuntimeError("singular local preconditioner")

                def physical(v):
                    x, y = v[: self.nx], v[self.nx :]
                    return jnp.concatenate(((d * x - b * y) / det, (-c * x + a * y) / det))

            elif kind == "schur":
                a_np, b_np, c_np, d_np = map(np.asarray, (a, b, c, d))
                if np.any(np.abs(d_np) < 1e-20):
                    raise RuntimeError("singular material block in Schur complement")

                neg_L = self.negative_diffusion_matrix(u)
                S = diags(a_np - b_np * c_np / d_np) + dt * neg_L
                factor = splu(S.tocsc())

                def physical(v):
                    v_np = np.asarray(v)
                    x, y = v_np[: self.nx], v_np[self.nx :]
                    rhs_e = x - (b_np / d_np) * y
                    e = factor.solve(rhs_e)
                    t = (y - c_np * e) / d_np
                    return jnp.asarray(np.concatenate((e, t)))

            else:
                raise ValueError(f"Unknown preconditioner kind: {kind}")

            return lambda v: physical(context.residual_scale * v) / context.state_scale

        return factory

    def compute_errors(self, state: jnp.ndarray, time: float) -> Tuple[float, float, float, float]:
        """Compute relative L2 and Linf errors against exact manufactured solution."""
        E_num, T_num = map(np.asarray, self.unpack(state))
        E_ex, T_ex = map(np.asarray, self.unpack(self.exact_solution(time)))

        rel_l2_E = float(np.linalg.norm(E_num - E_ex) / (np.linalg.norm(E_ex) + 1e-30))
        rel_linf_E = float(np.max(np.abs(E_num - E_ex)) / (np.max(np.abs(E_ex)) + 1e-30))
        rel_l2_T = float(np.linalg.norm(T_num - T_ex) / (np.linalg.norm(T_ex) + 1e-30))
        rel_linf_T = float(np.max(np.abs(T_num - T_ex)) / (np.max(np.abs(T_ex)) + 1e-30))
        return rel_l2_E, rel_linf_E, rel_l2_T, rel_linf_T
