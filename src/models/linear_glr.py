from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.episode_generator import Episode


@dataclass(slots=True)
class LinearGLRModel:
    a: np.ndarray
    b: np.ndarray
    sigma: np.ndarray
    sigma_inv: np.ndarray


def fit_linear_glr(episodes: list[Episode], reg: float = 1e-6, use_tilde: bool = False) -> LinearGLRModel:
    x_rows = []
    y_rows = []
    for ep in episodes:
        y = ep.y_tilde if use_tilde else ep.y8
        e = ep.e
        for k in range(1, y.shape[0]):
            x_rows.append(np.concatenate([y[k - 1], e[k - 1]], axis=0))
            y_rows.append(y[k])
    x = np.asarray(x_rows, dtype=float)
    y = np.asarray(y_rows, dtype=float)
    theta = np.linalg.solve(x.T @ x + reg * np.eye(x.shape[1]), x.T @ y)
    y_hat = x @ theta
    residual = y - y_hat
    sigma = residual.T @ residual / max(1, residual.shape[0] - 1)
    sigma = 0.5 * (sigma + sigma.T) + reg * np.eye(sigma.shape[0])
    sigma_inv = np.linalg.inv(sigma)
    a = theta[:8, :].T
    b = theta[8:, :].T
    return LinearGLRModel(a=a, b=b, sigma=sigma, sigma_inv=sigma_inv)


def score_episode(model: LinearGLRModel, episode: Episode, window_size: int = 10, use_tilde: bool = True) -> tuple[np.ndarray, np.ndarray]:
    y = episode.y_tilde if use_tilde else episode.y8
    e = episode.e
    t = y.shape[0]
    stat = np.zeros(t, dtype=float)
    s = np.zeros(t, dtype=float)
    ring = np.zeros(window_size, dtype=float)
    ring_sum = 0.0
    ridx = 0
    for k in range(1, t):
        r = y[k] - model.a @ y[k - 1] - model.b @ e[k - 1]
        stat[k] = float(r.T @ model.sigma_inv @ r)
        ring_sum -= ring[ridx]
        ring[ridx] = stat[k]
        ring_sum += stat[k]
        ridx = (ridx + 1) % window_size
        s[k] = ring_sum
    return stat, s


def calibrate_maxpre_threshold(
    model: LinearGLRModel,
    h0_episodes: list[Episode],
    q: float,
    pre_range: tuple[int, int],
    window_size: int = 10,
) -> float:
    vals = []
    lo, hi = pre_range
    for ep in h0_episodes:
        _, s = score_episode(model, ep, window_size=window_size, use_tilde=False)
        vals.append(float(np.max(s[lo:hi])))
    return float(np.quantile(np.asarray(vals, dtype=float), q))

