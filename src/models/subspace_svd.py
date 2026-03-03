from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.feature_adapter import y8_to_y7_compatible
from src.data.episode_generator import Episode


@dataclass(slots=True)
class SubspaceSVDModel:
    window_length: int
    rank: int
    y_dim: int
    e_dim: int
    dim_e_window: int
    z_mean: np.ndarray
    u_perp: np.ndarray
    sigma: np.ndarray
    sigma_inv: np.ndarray


def _window_vector(y: np.ndarray, e: np.ndarray, k: int, s: int) -> np.ndarray:
    e_win = e[k - s : k + 1].reshape(-1)
    y_win = y[k - s : k + 1].reshape(-1)
    return np.concatenate([e_win, y_win], axis=0)


def _episode_observation(ep: Episode, use_tilde: bool, y_mode: str) -> np.ndarray:
    if y_mode == "y8":
        return ep.y_tilde if use_tilde else ep.y8
    if y_mode == "y7":
        if use_tilde:
            return np.asarray([y8_to_y7_compatible(row, check_consistency=False) for row in ep.y_tilde], dtype=float)
        return ep.y7
    raise ValueError(f"Unsupported y_mode={y_mode}")


def _stack_windows(episodes: list[Episode], s: int, use_tilde: bool) -> np.ndarray:
    rows: list[np.ndarray] = []
    for ep in episodes:
        y = _episode_observation(ep, use_tilde=use_tilde, y_mode="y7")
        e = ep.e
        for k in range(s, y.shape[0]):
            rows.append(_window_vector(y, e, k, s))
    if not rows:
        raise ValueError("No windows available for subspace SVD fit; increase horizon or reduce window length")
    return np.asarray(rows, dtype=float)


def _make_spd_inverse(sigma: np.ndarray, min_eig_scale: float = 1e-8) -> tuple[np.ndarray, np.ndarray]:
    sigma = 0.5 * (sigma + sigma.T)
    d = sigma.shape[0]
    if d == 0:
        raise ValueError("sigma must be non-empty")
    mu = float(np.trace(sigma) / d)
    if not np.isfinite(mu) or mu <= 0.0:
        mu = 1.0
    floor = min_eig_scale * mu
    w, v = np.linalg.eigh(sigma)
    w = np.maximum(np.real(w), floor)
    sigma_spd = (v * w) @ v.T
    sigma_spd = 0.5 * (sigma_spd + sigma_spd.T)
    sigma_inv = (v * (1.0 / w)) @ v.T
    sigma_inv = 0.5 * (sigma_inv + sigma_inv.T)
    return sigma_spd, sigma_inv


def fit_subspace_svd(
    episodes: list[Episode],
    window_length: int = 30,
    rank_mode: str = "input_dim",
    energy_keep: float = 0.99,
    r_fixed: int | None = None,
    use_tilde: bool = False,
    y_mode: str = "y7",
) -> SubspaceSVDModel:
    if window_length < 1:
        raise ValueError("window_length must be >= 1")

    if y_mode not in {"y7", "y8"}:
        raise ValueError("y_mode must be 'y7' or 'y8'")

    rows: list[np.ndarray] = []
    for ep in episodes:
        y = _episode_observation(ep, use_tilde=use_tilde, y_mode=y_mode)
        e = ep.e
        for k in range(window_length, y.shape[0]):
            rows.append(_window_vector(y, e, k, window_length))
    if not rows:
        raise ValueError("No windows available for subspace SVD fit; increase horizon or reduce window length")
    z_rows = np.asarray(rows, dtype=float)  # (N, D)
    z_mean = np.mean(z_rows, axis=0)
    zc = (z_rows - z_mean).T  # (D, N)

    u, svals, _ = np.linalg.svd(zc, full_matrices=False)
    e_dim = episodes[0].e.shape[1]
    y_dim = 7 if y_mode == "y7" else 8
    dim_e_window = e_dim * (window_length + 1)

    if r_fixed is not None:
        rank = int(r_fixed)
    elif rank_mode.lower() == "energy":
        energy = np.cumsum(svals**2)
        energy = energy / max(float(energy[-1]), 1e-12)
        idx = np.where(energy >= float(energy_keep))[0]
        rank = int(idx[0] + 1) if idx.size > 0 else dim_e_window
    else:
        rank = dim_e_window

    max_rank = max(1, u.shape[1] - 1)
    rank = max(1, min(rank, max_rank))
    u_perp = u[:, rank:]
    if u_perp.shape[1] == 0:
        u_perp = u[:, -1:]

    rr = u_perp.T @ zc
    rr = rr - np.mean(rr, axis=1, keepdims=True)
    sigma = (rr @ rr.T) / max(1, rr.shape[1])
    sigma, sigma_inv = _make_spd_inverse(sigma, min_eig_scale=1e-8)

    return SubspaceSVDModel(
        window_length=window_length,
        rank=rank,
        y_dim=y_dim,
        e_dim=e_dim,
        dim_e_window=dim_e_window,
        z_mean=z_mean,
        u_perp=u_perp,
        sigma=sigma,
        sigma_inv=sigma_inv,
    )


def score_subspace_episode(
    model: SubspaceSVDModel,
    episode: Episode,
    window_size: int = 10,
    use_tilde: bool = True,
    y_mode: str = "y7",
) -> tuple[np.ndarray, np.ndarray]:
    y = _episode_observation(episode, use_tilde=use_tilde, y_mode=y_mode)
    e = episode.e
    t = y.shape[0]
    stat = np.zeros(t, dtype=float)
    s = np.zeros(t, dtype=float)
    ring = np.zeros(window_size, dtype=float)
    ring_sum = 0.0
    ridx = 0

    s_len = model.window_length
    for k in range(s_len, t):
        z = _window_vector(y, e, k, s_len)
        rr = model.u_perp.T @ (z - model.z_mean)
        stat[k] = float(rr.T @ model.sigma_inv @ rr)
        ring_sum -= ring[ridx]
        ring[ridx] = stat[k]
        ring_sum += stat[k]
        ridx = (ridx + 1) % window_size
        s[k] = ring_sum
    return stat, s


def calibrate_subspace_threshold(
    model: SubspaceSVDModel,
    h0_episodes: list[Episode],
    q: float,
    pre_range: tuple[int, int],
    window_size: int = 10,
    use_tilde: bool = False,
    y_mode: str = "y7",
) -> float:
    vals = []
    lo, hi = pre_range
    for ep in h0_episodes:
        _, s = score_subspace_episode(model, ep, window_size=window_size, use_tilde=use_tilde, y_mode=y_mode)
        vals.append(float(np.max(s[lo:hi])))
    return float(np.quantile(np.asarray(vals, dtype=float), q))

