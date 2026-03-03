from __future__ import annotations

from typing import Any

import numpy as np

from src.config import SimConfig
from src.sim.lfc4_linear import (
    IDX_P12,
    IDX_P23,
    IDX_P34,
    LFC4LinearPlant,
    StepResult,
    idx_f,
    idx_pg,
    idx_pt,
    state_to_y7,
    tie_links_from_state,
    tie_net_from_links,
    y7_to_y8,
)


def deadband(value: float, db_hz: float) -> float:
    threshold = db_hz / 2.0
    if abs(value) <= threshold:
        return 0.0
    return np.sign(value) * (abs(value) - threshold)


def _stabilize_state(x: np.ndarray) -> np.ndarray:
    # Keep simulation numerically stable under strong-stress diagnostics.
    x = np.nan_to_num(x, nan=0.0, posinf=1e3, neginf=-1e3)
    # Frequency states
    x[idx_f(0)] = np.clip(x[idx_f(0)], -2.0, 2.0)
    x[idx_f(1)] = np.clip(x[idx_f(1)], -2.0, 2.0)
    x[idx_f(2)] = np.clip(x[idx_f(2)], -2.0, 2.0)
    x[idx_f(3)] = np.clip(x[idx_f(3)], -2.0, 2.0)
    # Turbine/governor states
    x[idx_pt(0)] = np.clip(x[idx_pt(0)], -10.0, 10.0)
    x[idx_pt(1)] = np.clip(x[idx_pt(1)], -10.0, 10.0)
    x[idx_pt(2)] = np.clip(x[idx_pt(2)], -10.0, 10.0)
    x[idx_pt(3)] = np.clip(x[idx_pt(3)], -10.0, 10.0)
    x[idx_pg(0)] = np.clip(x[idx_pg(0)], -10.0, 10.0)
    x[idx_pg(1)] = np.clip(x[idx_pg(1)], -10.0, 10.0)
    x[idx_pg(2)] = np.clip(x[idx_pg(2)], -10.0, 10.0)
    x[idx_pg(3)] = np.clip(x[idx_pg(3)], -10.0, 10.0)
    # Tie states
    x[IDX_P12] = np.clip(x[IDX_P12], -10.0, 10.0)
    x[IDX_P23] = np.clip(x[IDX_P23], -10.0, 10.0)
    x[IDX_P34] = np.clip(x[IDX_P34], -10.0, 10.0)
    return x


class LFC4NonlinearPlant(LFC4LinearPlant):
    def __init__(self, cfg: SimConfig):
        super().__init__(cfg)
        self._step_idx = 0
        self.theta = np.zeros(cfg.n_area, dtype=float)

    def reset(self, x0: np.ndarray | None = None) -> np.ndarray:
        out = super().reset(x0)
        self._step_idx = 0
        self.theta[:] = 0.0
        return out

    def _effective_params(self, step_idx: int) -> tuple[float, float, float, float]:
        tp = self.cfg.tp
        tt = self.cfg.tt
        tg = self.cfg.tg
        r = self.cfg.r_droop
        if step_idx >= self.cfg.param_jump_step():
            tp *= self.cfg.param_jump_tp_scale
            tt *= self.cfg.param_jump_tt_scale
            tg *= self.cfg.param_jump_tg_scale
            r *= self.cfg.param_jump_r_scale
        # Keep numerics stable in stress tests.
        tp = float(max(tp, 1e-6))
        tt = float(max(tt, 1e-6))
        tg = float(max(tg, 1e-6))
        r = float(max(r, 1e-6))
        return tp, tt, tg, r

    def _tie_gain(self, base: float, delta_f: float) -> float:
        if not self.cfg.enable_nonlinear_tie:
            return base
        return base * (1.0 + self.cfg.nonlinear_tie_gain * np.tanh(abs(delta_f)))

    def _dynamics(self, x: np.ndarray, u: np.ndarray, d: np.ndarray, step_idx: int) -> np.ndarray:
        dx = np.zeros_like(x)
        p12, p23, p34 = tie_links_from_state(x)
        tie_net = tie_net_from_links(p12, p23, p34)
        tp, tt, tg, r = self._effective_params(step_idx)

        for i in range(self.cfg.n_area):
            fi = idx_f(i)
            pti = idx_pt(i)
            pgi = idx_pg(i)
            f_i = x[fi]
            pt_i = x[pti]
            pg_i = x[pgi]

            f_for_gov = deadband(f_i, self.cfg.db_hz) if self.cfg.enable_db else f_i
            raw_dpt = (pg_i - pt_i) / tt
            if self.cfg.enable_grc:
                delta_pt = np.clip(raw_dpt * self.cfg.dt, -self.cfg.grc_limit_step, self.cfg.grc_limit_step)
                dpt = delta_pt / self.cfg.dt
            else:
                dpt = raw_dpt

            dx[fi] = (
                -(1.0 / tp) * f_i
                + (self.cfg.kp_plant / tp) * pt_i
                - (self.cfg.kp_plant / tp) * (d[i] + tie_net[i])
                - self.cfg.freq_cubic_damping * (f_i**3)
            )
            dx[pti] = dpt
            dx[pgi] = -(pg_i / tg) - f_for_gov / (r * tg) + u[i] / tg

        f1, f2, f3, f4 = (x[idx_f(0)], x[idx_f(1)], x[idx_f(2)], x[idx_f(3)])
        t12, t23, t34 = self.cfg.tie_base
        g12 = self._tie_gain(t12, f1 - f2)
        g23 = self._tie_gain(t23, f2 - f3)
        g34 = self._tie_gain(t34, f3 - f4)
        if self.cfg.tie_sine_scale > 0.0:
            s = self.cfg.tie_sine_scale
            d12 = s * np.sin((f1 - f2) / s)
            d23 = s * np.sin((f2 - f3) / s)
            d34 = s * np.sin((f3 - f4) / s)
        else:
            d12 = f1 - f2
            d23 = f2 - f3
            d34 = f3 - f4
        a12 = 0.0
        a23 = 0.0
        a34 = 0.0
        if self.cfg.enable_angle_sine_tie and self.cfg.angle_sine_gain != 0.0:
            a12 = self.cfg.angle_sine_gain * np.sin(self.theta[0] - self.theta[1])
            a23 = self.cfg.angle_sine_gain * np.sin(self.theta[1] - self.theta[2])
            a34 = self.cfg.angle_sine_gain * np.sin(self.theta[2] - self.theta[3])
        dx[IDX_P12] = 2.0 * np.pi * g12 * d12 + a12
        dx[IDX_P23] = 2.0 * np.pi * g23 * d23 + a23
        dx[IDX_P34] = 2.0 * np.pi * g34 * d34 + a34
        return dx

    def step(self, u: np.ndarray, d: np.ndarray) -> StepResult:
        u = np.asarray(u, dtype=float).reshape(self.cfg.n_area)
        d = np.asarray(d, dtype=float).reshape(self.cfg.n_area)
        dt = self.cfg.dt
        x0 = self.x
        step_idx = self._step_idx
        k1 = self._dynamics(x0, u, d, step_idx=step_idx)
        k2 = self._dynamics(x0 + 0.5 * dt * k1, u, d, step_idx=step_idx)
        k3 = self._dynamics(x0 + 0.5 * dt * k2, u, d, step_idx=step_idx)
        k4 = self._dynamics(x0 + dt * k3, u, d, step_idx=step_idx)
        dx = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        self.x = _stabilize_state(x0 + dt * dx)
        # Rotor-angle proxy from frequency integral for stronger nonlinear tie coupling.
        f = np.array([self.x[idx_f(0)], self.x[idx_f(1)], self.x[idx_f(2)], self.x[idx_f(3)]], dtype=float)
        self.theta = self.theta + 2.0 * np.pi * dt * f
        self.theta = (self.theta + np.pi) % (2.0 * np.pi) - np.pi
        self._step_idx += 1
        y7 = state_to_y7(self.x)
        y8 = y7_to_y8(y7)
        info: dict[str, Any] = {"dx": dx}
        return StepResult(x=self.x.copy(), y7=y7, y8=y8, info=info)

