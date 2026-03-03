from __future__ import annotations

from dataclasses import dataclass

try:
    import torch
    from torch import nn
except ModuleNotFoundError:  # pragma: no cover - environment dependent
    torch = None
    nn = None


def require_torch() -> None:
    if torch is None or nn is None:
        raise RuntimeError("PyTorch is required for MLP-Koopman. Install: pip install torch")


@dataclass(slots=True)
class MLPKoopmanHyperParams:
    window_length: int = 30
    y_dim: int = 8
    decode_dim: int = 8
    e_dim: int = 4
    n_z: int = 64
    hidden_dim: int = 256
    depth: int = 3


if torch is not None and nn is not None:

    class MLPKoopmanModel(nn.Module):
        def __init__(self, h: MLPKoopmanHyperParams):
            super().__init__()
            self.h = h
            in_dim = (h.window_length + 1) * h.y_dim
            layers: list[nn.Module] = []
            d = in_dim
            for _ in range(max(1, h.depth)):
                layers.extend([nn.Linear(d, h.hidden_dim), nn.ReLU()])
                d = h.hidden_dim
            layers.append(nn.Linear(d, h.n_z))
            self.encoder = nn.Sequential(*layers)
            self.z_norm = nn.LayerNorm(h.n_z)
            self.decoder = nn.Sequential(
                nn.Linear(h.n_z, 128),
                nn.ReLU(),
                nn.Linear(128, h.decode_dim),
            )
            self.k = nn.Parameter(torch.eye(h.n_z))
            self.b = nn.Parameter(torch.zeros(h.n_z, h.e_dim))

        def encode(self, y_window: torch.Tensor) -> torch.Tensor:
            flat = y_window.reshape(y_window.shape[0], -1)
            z = self.encoder(flat)
            return torch.tanh(self.z_norm(z))

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return self.decoder(z)

        def linear_step(self, z: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
            return z @ self.k.T + e @ self.b.T

        def multi_step_linear(self, z0: torch.Tensor, e_future: torch.Tensor) -> torch.Tensor:
            preds = []
            z = z0
            for s in range(e_future.shape[1]):
                z = self.linear_step(z, e_future[:, s, :])
                preds.append(z)
            return torch.stack(preds, dim=1)

        def project_stable_k(self, max_norm: float = 0.99) -> None:
            with torch.no_grad():
                try:
                    svals = torch.linalg.svdvals(self.k)
                    max_s = torch.max(svals)
                    if torch.isfinite(max_s) and max_s > max_norm:
                        self.k.mul_(max_norm / max_s)
                    elif not torch.isfinite(max_s):
                        self.k.copy_(torch.nan_to_num(self.k).clamp(-max_norm, max_norm))
                except RuntimeError:
                    self.k.copy_(torch.nan_to_num(self.k).clamp(-max_norm, max_norm))
                self.b.copy_(torch.nan_to_num(self.b).clamp(-1.0, 1.0))

else:

    class MLPKoopmanModel:  # pragma: no cover - only when torch is missing
        def __init__(self, *_args, **_kwargs):
            require_torch()

