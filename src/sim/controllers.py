from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.config import SimConfig
from src.sim.lfc4_linear import linear_state_space


def solve_dare_iterative(
    a: np.ndarray,
    b: np.ndarray,
    q: np.ndarray,
    r: np.ndarray,
    max_iter: int = 500,
    tol: float = 1e-9,
) -> np.ndarray:
    p = q.copy()
    for _ in range(max_iter):
        bt_p = b.T @ p
        gain_term = np.linalg.inv(r + bt_p @ b)
        p_next = a.T @ p @ a - a.T @ p @ b @ gain_term @ bt_p @ a + q
        if np.max(np.abs(p_next - p)) < tol:
            return p_next
        p = p_next
    return p


def dlqr_gain(a: np.ndarray, b: np.ndarray, q: np.ndarray, r: np.ndarray) -> np.ndarray:
    p = solve_dare_iterative(a, b, q, r)
    return np.linalg.inv(r + b.T @ p @ b) @ (b.T @ p @ a)


def kalman_gain(a: np.ndarray, c: np.ndarray, qn: np.ndarray, rn: np.ndarray) -> np.ndarray:
    p = qn.copy()
    for _ in range(500):
        s = c @ p @ c.T + rn
        k = a @ p @ c.T @ np.linalg.inv(s)
        p_next = a @ p @ a.T - k @ s @ k.T + qn
        if np.max(np.abs(p_next - p)) < 1e-9:
            return k
        p = p_next
    s = c @ p @ c.T + rn
    return a @ p @ c.T @ np.linalg.inv(s)


@dataclass(slots=True)
class PIACEController:
    n_area: int
    dt: float
    beta: float
    kp: float
    ki: float
    anti_windup_limit: float
    integral: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.integral = np.zeros(self.n_area, dtype=float)

    def reset(self) -> None:
        self.integral[:] = 0.0

    def step(self, y8: np.ndarray) -> np.ndarray:
        y8 = np.asarray(y8, dtype=float).reshape(8)
        freq = np.array([y8[0], y8[2], y8[4], y8[6]], dtype=float)
        tie_net = np.array([y8[1], y8[3], y8[5], y8[7]], dtype=float)
        ace = self.beta * freq + tie_net
        self.integral = np.clip(
            self.integral + ace * self.dt,
            -self.anti_windup_limit,
            self.anti_windup_limit,
        )
        return -(self.kp * ace + self.ki * self.integral)


class LQRKFController:
    def __init__(self, cfg: SimConfig):
        a, b, _, c7, _ = linear_state_space(cfg)
        q = np.eye(a.shape[0])
        r = 0.1 * np.eye(b.shape[1])
        self.k = dlqr_gain(a, b, q, r)
        qn = 1e-4 * np.eye(a.shape[0])
        rn = 1e-5 * np.eye(c7.shape[0])
        self.l = kalman_gain(a, c7, qn, rn)
        self.a = a
        self.b = b
        self.c = c7
        self.xhat = np.zeros(a.shape[0], dtype=float)
        self.u_prev = np.zeros(b.shape[1], dtype=float)

    def reset(self) -> None:
        self.xhat[:] = 0.0
        self.u_prev[:] = 0.0

    def step(self, y7: np.ndarray) -> np.ndarray:
        y7 = np.asarray(y7, dtype=float).reshape(self.c.shape[0])
        x_pred = self.a @ self.xhat + self.b @ self.u_prev
        self.xhat = x_pred + self.l @ (y7 - self.c @ x_pred)
        u = -self.k @ self.xhat
        self.u_prev = u
        return u


def build_controller(cfg: SimConfig):
    mode = cfg.controller_mode.lower()
    if mode == "pi_ace":
        return PIACEController(
            n_area=cfg.n_area,
            dt=cfg.dt,
            beta=cfg.beta,
            kp=cfg.pi_kp,
            ki=cfg.pi_ki,
            anti_windup_limit=cfg.anti_windup_limit,
        )
    if mode == "lqr_kf":
        return LQRKFController(cfg)
    raise ValueError(f"Unsupported controller_mode={cfg.controller_mode}")

