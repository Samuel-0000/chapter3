from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.config import SimConfig


def idx_f(i: int) -> int:
    return 3 * i


def idx_pt(i: int) -> int:
    return 3 * i + 1


def idx_pg(i: int) -> int:
    return 3 * i + 2


IDX_P12 = 12
IDX_P23 = 13
IDX_P34 = 14


def tie_links_from_state(x: np.ndarray) -> tuple[float, float, float]:
    return float(x[IDX_P12]), float(x[IDX_P23]), float(x[IDX_P34])


def tie_net_from_links(p12: float, p23: float, p34: float) -> np.ndarray:
    return np.array([+p12, -p12 + p23, -p23 + p34, -p34], dtype=float)


def state_to_y7(x: np.ndarray) -> np.ndarray:
    y = np.zeros(7, dtype=float)
    y[0] = x[idx_f(0)]
    y[1] = x[idx_f(1)]
    y[2] = x[idx_f(2)]
    y[3] = x[idx_f(3)]
    y[4] = x[IDX_P12]
    y[5] = x[IDX_P23]
    y[6] = x[IDX_P34]
    return y


def y7_to_y8(y7: np.ndarray) -> np.ndarray:
    p12, p23, p34 = float(y7[4]), float(y7[5]), float(y7[6])
    pnet = tie_net_from_links(p12, p23, p34)
    return np.array(
        [
            y7[0],
            pnet[0],
            y7[1],
            pnet[1],
            y7[2],
            pnet[2],
            y7[3],
            pnet[3],
        ],
        dtype=float,
    )


def linear_state_space(cfg: SimConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = cfg.state_dim
    m = cfg.n_area
    a_c = np.zeros((n, n), dtype=float)
    b_c = np.zeros((n, m), dtype=float)
    f_c = np.zeros((n, m), dtype=float)

    for i in range(cfg.n_area):
        fi = idx_f(i)
        pti = idx_pt(i)
        pgi = idx_pg(i)
        a_c[fi, fi] = -1.0 / cfg.tp
        a_c[fi, pti] = cfg.kp_plant / cfg.tp
        f_c[fi, i] = -cfg.kp_plant / cfg.tp

        a_c[pti, pti] = -1.0 / cfg.tt
        a_c[pti, pgi] = 1.0 / cfg.tt

        a_c[pgi, fi] = -1.0 / (cfg.r_droop * cfg.tg)
        a_c[pgi, pgi] = -1.0 / cfg.tg
        b_c[pgi, i] = 1.0 / cfg.tg

    t12, t23, t34 = cfg.tie_base

    a_c[idx_f(0), IDX_P12] += -(cfg.kp_plant / cfg.tp) * (+1.0)
    a_c[idx_f(1), IDX_P12] += -(cfg.kp_plant / cfg.tp) * (-1.0)
    a_c[idx_f(1), IDX_P23] += -(cfg.kp_plant / cfg.tp) * (+1.0)
    a_c[idx_f(2), IDX_P23] += -(cfg.kp_plant / cfg.tp) * (-1.0)
    a_c[idx_f(2), IDX_P34] += -(cfg.kp_plant / cfg.tp) * (+1.0)
    a_c[idx_f(3), IDX_P34] += -(cfg.kp_plant / cfg.tp) * (-1.0)

    a_c[IDX_P12, idx_f(0)] = 2.0 * np.pi * t12
    a_c[IDX_P12, idx_f(1)] = -2.0 * np.pi * t12
    a_c[IDX_P23, idx_f(1)] = 2.0 * np.pi * t23
    a_c[IDX_P23, idx_f(2)] = -2.0 * np.pi * t23
    a_c[IDX_P34, idx_f(2)] = 2.0 * np.pi * t34
    a_c[IDX_P34, idx_f(3)] = -2.0 * np.pi * t34

    a_d = np.eye(n) + cfg.dt * a_c
    b_d = cfg.dt * b_c
    f_d = cfg.dt * f_c

    c7 = np.zeros((7, n), dtype=float)
    c7[0, idx_f(0)] = 1.0
    c7[1, idx_f(1)] = 1.0
    c7[2, idx_f(2)] = 1.0
    c7[3, idx_f(3)] = 1.0
    c7[4, IDX_P12] = 1.0
    c7[5, IDX_P23] = 1.0
    c7[6, IDX_P34] = 1.0

    m78 = np.array(
        [
            [1, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 1, 0, 0],
            [0, 1, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, -1, 1, 0],
            [0, 0, 1, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, -1, 1],
            [0, 0, 0, 1, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, -1],
        ],
        dtype=float,
    )
    c8 = m78 @ c7
    return a_d, b_d, f_d, c7, c8


@dataclass(slots=True)
class StepResult:
    x: np.ndarray
    y7: np.ndarray
    y8: np.ndarray
    info: dict[str, Any]


class LFC4LinearPlant:
    def __init__(self, cfg: SimConfig):
        self.cfg = cfg
        self.x = np.zeros(cfg.state_dim, dtype=float)

    def reset(self, x0: np.ndarray | None = None) -> np.ndarray:
        if x0 is None:
            self.x = np.zeros(self.cfg.state_dim, dtype=float)
        else:
            self.x = np.asarray(x0, dtype=float).copy()
        return self.x

    def _dynamics(self, x: np.ndarray, u: np.ndarray, d: np.ndarray) -> np.ndarray:
        dx = np.zeros_like(x)
        p12, p23, p34 = tie_links_from_state(x)
        tie_net = tie_net_from_links(p12, p23, p34)
        for i in range(self.cfg.n_area):
            fi = idx_f(i)
            pti = idx_pt(i)
            pgi = idx_pg(i)
            f_i = x[fi]
            pt_i = x[pti]
            pg_i = x[pgi]
            dx[fi] = (
                -(1.0 / self.cfg.tp) * f_i
                + (self.cfg.kp_plant / self.cfg.tp) * pt_i
                - (self.cfg.kp_plant / self.cfg.tp) * (d[i] + tie_net[i])
            )
            dx[pti] = (pg_i - pt_i) / self.cfg.tt
            dx[pgi] = -(pg_i / self.cfg.tg) - f_i / (self.cfg.r_droop * self.cfg.tg) + u[i] / self.cfg.tg

        t12, t23, t34 = self.cfg.tie_base
        f1, f2, f3, f4 = (x[idx_f(0)], x[idx_f(1)], x[idx_f(2)], x[idx_f(3)])
        dx[IDX_P12] = 2.0 * np.pi * t12 * (f1 - f2)
        dx[IDX_P23] = 2.0 * np.pi * t23 * (f2 - f3)
        dx[IDX_P34] = 2.0 * np.pi * t34 * (f3 - f4)
        return dx

    def step(self, u: np.ndarray, d: np.ndarray) -> StepResult:
        u = np.asarray(u, dtype=float).reshape(self.cfg.n_area)
        d = np.asarray(d, dtype=float).reshape(self.cfg.n_area)
        dt = self.cfg.dt
        x0 = self.x
        k1 = self._dynamics(x0, u, d)
        k2 = self._dynamics(x0 + 0.5 * dt * k1, u, d)
        k3 = self._dynamics(x0 + 0.5 * dt * k2, u, d)
        k4 = self._dynamics(x0 + dt * k3, u, d)
        dx = (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0
        self.x = x0 + dt * dx
        y7 = state_to_y7(self.x)
        y8 = y7_to_y8(y7)
        info = {"dx": dx}
        return StepResult(x=self.x.copy(), y7=y7, y8=y8, info=info)

