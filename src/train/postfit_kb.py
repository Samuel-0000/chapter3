from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from src.data.normalization import NormalizationStats, normalize_e, normalize_y
from src.data.episode_generator import Episode
from src.train.train_te_kln import TrainArtifact


@dataclass(slots=True)
class KBArtifact:
    model: Any
    k: np.ndarray
    b: np.ndarray
    sigma_hat: np.ndarray
    sigma_inv: np.ndarray
    delta_hat: float
    normalizer: NormalizationStats


def _encode_episode_windows(model: Any, y: np.ndarray, e: np.ndarray, l: int, device: str) -> np.ndarray:
    import torch

    y_windows = []
    e_windows = []
    for k in range(l, y.shape[0]):
        y_windows.append(y[k - l : k + 1])
        e_windows.append(e[k - l : k + 1])
    yw = torch.tensor(np.asarray(y_windows, dtype=float), dtype=torch.float32, device=device)
    ew = torch.tensor(np.asarray(e_windows, dtype=float), dtype=torch.float32, device=device)
    if hasattr(model, "h") and getattr(model.h, "y_dim", 8) == 12:
        yw = torch.cat([yw, ew], dim=-1)
    model.eval()
    with torch.no_grad():
        z = model.encode(yw).detach().cpu().numpy()
    return z


def postfit_kb(artifact: TrainArtifact, h0_set: list[Episode], rho: float) -> KBArtifact:
    try:
        import torch
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("PyTorch is required for postfit_kb") from exc

    model = artifact.model
    norm = artifact.normalizer
    l = artifact.model_cfg.window_length
    device = artifact.device
    z_prev_rows = []
    e_prev_rows = []
    z_rows = []

    for ep in h0_set:
        y = normalize_y(ep.y8, norm)
        e = normalize_e(ep.e, norm)
        z_seq = _encode_episode_windows(model, y, e, l=l, device=device)
        for k in range(1, z_seq.shape[0]):
            z_prev_rows.append(z_seq[k - 1])
            e_prev_rows.append(e[l + k - 1])
            z_rows.append(z_seq[k])

    z_prev = np.asarray(z_prev_rows, dtype=float)
    e_prev = np.asarray(e_prev_rows, dtype=float)
    z_cur = np.asarray(z_rows, dtype=float)
    x = np.concatenate([z_prev, e_prev], axis=1)
    reg = rho * np.eye(x.shape[1])
    theta = np.linalg.solve(x.T @ x + reg, x.T @ z_cur)  # (n_z+4, n_z)
    pred = x @ theta
    eps = z_cur - pred
    sigma_hat = eps.T @ eps / max(1, eps.shape[0] - 1)
    sigma_hat = 0.5 * (sigma_hat + sigma_hat.T) + 1e-6 * np.eye(sigma_hat.shape[0])
    sigma_inv = np.linalg.inv(sigma_hat)
    delta_hat = float(np.sqrt(np.mean(eps**2)))

    n_z = z_prev.shape[1]
    k = theta[:n_z, :].T
    b = theta[n_z:, :].T
    with torch.no_grad():
        model.k.copy_(torch.tensor(k, dtype=model.k.dtype, device=model.k.device))
        model.b.copy_(torch.tensor(b, dtype=model.b.dtype, device=model.b.device))
    return KBArtifact(
        model=model,
        k=k,
        b=b,
        sigma_hat=sigma_hat,
        sigma_inv=sigma_inv,
        delta_hat=delta_hat,
        normalizer=norm,
    )

