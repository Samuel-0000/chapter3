from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.data.episode_generator import Episode


@dataclass(slots=True)
class NormalizationStats:
    y_mean: np.ndarray
    y_std: np.ndarray
    e_mean: np.ndarray
    e_std: np.ndarray


def fit_normalization_stats(episodes: list[Episode], eps: float = 1e-6) -> NormalizationStats:
    y = np.concatenate([ep.y8 for ep in episodes], axis=0)
    e = np.concatenate([ep.e for ep in episodes], axis=0)
    y_mean = y.mean(axis=0)
    y_std = np.maximum(y.std(axis=0), eps)
    e_mean = e.mean(axis=0)
    e_std = np.maximum(e.std(axis=0), eps)
    return NormalizationStats(y_mean=y_mean, y_std=y_std, e_mean=e_mean, e_std=e_std)


def normalize_y(y: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    return (np.asarray(y, dtype=float) - stats.y_mean) / stats.y_std


def normalize_e(e: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    return (np.asarray(e, dtype=float) - stats.e_mean) / stats.e_std


def denormalize_y(y_norm: np.ndarray, stats: NormalizationStats) -> np.ndarray:
    return np.asarray(y_norm, dtype=float) * stats.y_std + stats.y_mean

