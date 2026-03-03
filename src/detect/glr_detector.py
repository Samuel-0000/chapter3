from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.config import DetectConfig
from src.data.episode_generator import Episode
from src.data.normalization import normalize_e, normalize_y
from src.train.postfit_kb import KBArtifact


@dataclass(slots=True)
class DetectionTrace:
    stat_t: np.ndarray
    s_t: np.ndarray
    alarm_t: np.ndarray
    first_alarm_idx: int | None
    threshold: float | None


def _encode_windows(model, y: np.ndarray, e: np.ndarray, l: int, device: str) -> np.ndarray:
    import torch

    y_windows = [y[k - l : k + 1] for k in range(l, y.shape[0])]
    e_windows = [e[k - l : k + 1] for k in range(l, y.shape[0])]
    yw = torch.tensor(np.asarray(y_windows, dtype=float), dtype=torch.float32, device=device)
    ew = torch.tensor(np.asarray(e_windows, dtype=float), dtype=torch.float32, device=device)
    if hasattr(model, "h") and getattr(model.h, "y_dim", 8) == 12:
        yw = torch.cat([yw, ew], dim=-1)
    model.eval()
    with torch.no_grad():
        z = model.encode(yw).detach().cpu().numpy()
    return z


def run_detector(kb_artifact: KBArtifact, episode: Episode, det_cfg: DetectConfig) -> DetectionTrace:
    model = kb_artifact.model
    l = int(model.h.window_length) if hasattr(model, "h") else 30
    y = normalize_y(episode.y_tilde, kb_artifact.normalizer)
    e_norm = normalize_e(episode.e, kb_artifact.normalizer)
    z = _encode_windows(model, y=y, e=e_norm, l=l, device=str(next(model.parameters()).device))
    t = y.shape[0]
    stat_t = np.zeros(t, dtype=float)
    s_t = np.zeros(t, dtype=float)
    alarm_t = np.zeros(t, dtype=bool)
    ring = np.zeros(det_cfg.window_size, dtype=float)
    ring_sum = 0.0
    ridx = 0

    for j in range(1, z.shape[0]):
        k_abs = l + j
        e_prev = e_norm[k_abs - 1]
        r = z[j] - kb_artifact.k @ z[j - 1] - kb_artifact.b @ e_prev
        stat_t[k_abs] = float(r.T @ kb_artifact.sigma_inv @ r)
        ring_sum -= ring[ridx]
        ring[ridx] = stat_t[k_abs]
        ring_sum += stat_t[k_abs]
        ridx = (ridx + 1) % det_cfg.window_size
        s_t[k_abs] = ring_sum
        if det_cfg.lambda_threshold is not None and s_t[k_abs] > det_cfg.lambda_threshold:
            alarm_t[k_abs] = True

    first = None
    idx = np.where(alarm_t)[0]
    if idx.size > 0:
        first = int(idx[0])
    return DetectionTrace(
        stat_t=stat_t,
        s_t=s_t,
        alarm_t=alarm_t,
        first_alarm_idx=first,
        threshold=det_cfg.lambda_threshold,
    )


def calibrate_threshold_maxpre(
    kb_artifact: KBArtifact,
    h0_episodes: list[Episode],
    det_cfg: DetectConfig,
    pre_range: tuple[int, int],
) -> float:
    lo, hi = pre_range
    maxima = []
    for ep in h0_episodes:
        tr = run_detector(kb_artifact, ep, det_cfg=DetectConfig(window_size=det_cfg.window_size))
        maxima.append(float(np.max(tr.s_t[lo:hi])))
    return float(np.quantile(np.asarray(maxima, dtype=float), det_cfg.threshold_quantile))

