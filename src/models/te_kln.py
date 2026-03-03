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
        raise RuntimeError("PyTorch is required for TE-KLN. Install: pip install torch")


@dataclass(slots=True)
class TEKLNHyperParams:
    window_length: int = 30
    y_dim: int = 8
    decode_dim: int = 8
    e_dim: int = 4
    n_z: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ffn_ratio: int = 4
    dropout: float = 0.1


if torch is not None and nn is not None:

    class TEKLNModel(nn.Module):
        def __init__(self, h: TEKLNHyperParams):
            super().__init__()
            self.h = h
            self.input_proj = nn.Linear(h.y_dim, h.d_model)
            self.pos_embed = nn.Parameter(torch.zeros(h.window_length + 1, h.d_model))
            encoder_layer = nn.TransformerEncoderLayer(
                d_model=h.d_model,
                nhead=h.n_heads,
                dim_feedforward=h.d_model * h.ffn_ratio,
                dropout=h.dropout,
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=h.n_layers)
            self.out_proj = nn.Linear(h.d_model, h.n_z)
            self.z_norm = nn.LayerNorm(h.n_z)
            self.decoder = nn.Sequential(
                nn.Linear(h.n_z, 128),
                nn.ReLU(),
                nn.Linear(128, h.decode_dim),
            )
            self.k = nn.Parameter(torch.eye(h.n_z))
            self.b = nn.Parameter(torch.zeros(h.n_z, h.e_dim))

        def encode(self, y_window: torch.Tensor) -> torch.Tensor:
            x = self.input_proj(y_window) + self.pos_embed.unsqueeze(0)
            h = self.encoder(x)
            z = self.out_proj(h[:, -1, :])
            z = torch.tanh(self.z_norm(z))
            return z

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

    class TEKLNModel:  # pragma: no cover - only when torch is missing
        def __init__(self, *_args, **_kwargs):
            require_torch()

