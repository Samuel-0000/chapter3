from __future__ import annotations

from dataclasses import dataclass
from dataclasses import asdict
from typing import Sequence

import numpy as np

from src.config import AttackConfig, SimConfig
from src.data.episode_generator import Episode, generate_episode
from src.data.normalization import NormalizationStats, normalize_e, normalize_y


@dataclass(slots=True)
class WindowDataset:
    y_window: np.ndarray
    y_window_next: np.ndarray
    y_window_future: np.ndarray
    e_window: np.ndarray
    e_window_next: np.ndarray
    e_window_future: np.ndarray
    y_curr: np.ndarray
    e_curr: np.ndarray
    e_future: np.ndarray

    @property
    def n_samples(self) -> int:
        return int(self.y_window.shape[0])


def build_dataset(
    sim_cfg: SimConfig,
    attack_cfg: AttackConfig,
    n_episodes: int,
    scenario: str,
    start_seed: int = 0,
) -> list[Episode]:
    episodes: list[Episode] = []
    for i in range(n_episodes):
        ep_cfg = SimConfig(**asdict(sim_cfg))
        ep_cfg.seed = int(sim_cfg.seed + start_seed + i)
        episodes.append(generate_episode(ep_cfg, attack_cfg, scenario=scenario))
    return episodes


def build_window_dataset(
    episodes: Sequence[Episode],
    l: int,
    pred_steps: int = 5,
    use_tilde: bool = False,
    normalizer: NormalizationStats | None = None,
) -> WindowDataset:
    y_window = []
    y_window_next = []
    y_window_future = []
    e_window = []
    e_window_next = []
    e_window_future = []
    y_curr = []
    e_curr = []
    e_future = []

    for ep in episodes:
        y = ep.y_tilde if use_tilde else ep.y8
        e = ep.e
        if normalizer is not None:
            y = normalize_y(y, normalizer)
            e = normalize_e(e, normalizer)
        t = y.shape[0]
        for k in range(l, t - pred_steps - 1):
            y_window.append(y[k - l : k + 1])
            y_window_next.append(y[k + 1 - l : k + 2])
            y_window_future.append(np.stack([y[k + s - l : k + s + 1] for s in range(1, pred_steps + 1)], axis=0))
            e_window.append(e[k - l : k + 1])
            e_window_next.append(e[k + 1 - l : k + 2])
            e_window_future.append(np.stack([e[k + s - l : k + s + 1] for s in range(1, pred_steps + 1)], axis=0))
            y_curr.append(y[k])
            e_curr.append(e[k])
            e_future.append(np.stack([e[k + s] for s in range(1, pred_steps + 1)], axis=0))

    if not y_window:
        raise ValueError("No samples produced. Check horizon/window lengths.")

    return WindowDataset(
        y_window=np.asarray(y_window, dtype=float),
        y_window_next=np.asarray(y_window_next, dtype=float),
        y_window_future=np.asarray(y_window_future, dtype=float),
        e_window=np.asarray(e_window, dtype=float),
        e_window_next=np.asarray(e_window_next, dtype=float),
        e_window_future=np.asarray(e_window_future, dtype=float),
        y_curr=np.asarray(y_curr, dtype=float),
        e_curr=np.asarray(e_curr, dtype=float),
        e_future=np.asarray(e_future, dtype=float),
    )

