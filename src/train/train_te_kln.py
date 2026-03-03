from __future__ import annotations

from dataclasses import dataclass
import os
import time
from typing import Any

import numpy as np

from src.config import ExperimentConfig, ModelConfig, TrainConfig
from src.data import NormalizationStats, WindowDataset, build_window_dataset, fit_normalization_stats
from src.models.mlp_koopman import MLPKoopmanHyperParams, MLPKoopmanModel
from src.models.te_kln import TEKLNHyperParams, TEKLNModel, require_torch


@dataclass(slots=True)
class TrainArtifact:
    model: Any
    encoder_type: str
    history: dict[str, list[float]]
    val_metrics: dict[str, float]
    model_cfg: ModelConfig
    train_cfg: TrainConfig
    device: str
    normalizer: NormalizationStats


def _resolve_cfg(cfg: ExperimentConfig | dict[str, Any]) -> tuple[ModelConfig, TrainConfig, str]:
    if isinstance(cfg, ExperimentConfig):
        return cfg.model, cfg.train, "te_kln"
    if isinstance(cfg, dict):
        model = cfg.get("model", {})
        train = cfg.get("train", {})
        encoder = cfg.get("encoder_type", "te_kln")
        model_cfg = ModelConfig(**model) if not isinstance(model, ModelConfig) else model
        train_cfg = TrainConfig(**train) if not isinstance(train, TrainConfig) else train
        return model_cfg, train_cfg, str(encoder)
    raise TypeError("cfg must be ExperimentConfig or dict")


def _build_model(encoder_type: str, model_cfg: ModelConfig):
    y_dim = 12 if encoder_type == "te_kln_e" else 8
    if encoder_type in {"te_kln", "te_kln_e"}:
        h = TEKLNHyperParams(
            window_length=model_cfg.window_length,
            n_z=model_cfg.n_z,
            d_model=model_cfg.d_model,
            n_heads=model_cfg.n_heads,
            n_layers=model_cfg.n_layers,
            ffn_ratio=model_cfg.ffn_ratio,
            dropout=model_cfg.dropout,
            y_dim=y_dim,
            decode_dim=8,
        )
        return TEKLNModel(h)
    if encoder_type == "mlp_koopman":
        h = MLPKoopmanHyperParams(
            window_length=model_cfg.window_length,
            y_dim=y_dim,
            decode_dim=8,
            n_z=model_cfg.n_z,
            hidden_dim=model_cfg.d_model * 2,
            depth=max(2, model_cfg.n_layers),
        )
        return MLPKoopmanModel(h)
    raise ValueError(f"Unsupported encoder_type={encoder_type}")


def _to_window_dataset(
    source: Any,
    l: int,
    pred_steps: int,
    normalizer: NormalizationStats | None = None,
) -> WindowDataset:
    if isinstance(source, WindowDataset):
        return source
    if isinstance(source, list):
        return build_window_dataset(source, l=l, pred_steps=pred_steps, use_tilde=False, normalizer=normalizer)
    raise TypeError("train/val set must be WindowDataset or list[Episode]")


def _pick_device(device_flag: str) -> str:
    import torch

    if device_flag != "auto":
        return device_flag
    return "cuda" if torch.cuda.is_available() else "cpu"


def _compose_encoder_input(encoder_type: str, y_window, e_window):
    if encoder_type == "te_kln_e":
        import torch

        return torch.cat([y_window, e_window], dim=-1)
    return y_window


def _evaluate(model, val_ds: WindowDataset, alpha: float, beta: float, gamma_y_next: float) -> dict[str, float]:
    import torch
    import torch.nn.functional as f

    model.eval()
    with torch.no_grad():
        yw = torch.tensor(val_ds.y_window, dtype=torch.float32, device=next(model.parameters()).device)
        ywn = torch.tensor(val_ds.y_window_next, dtype=torch.float32, device=yw.device)
        ew = torch.tensor(val_ds.e_window, dtype=torch.float32, device=yw.device)
        ewn = torch.tensor(val_ds.e_window_next, dtype=torch.float32, device=yw.device)
        yc = torch.tensor(val_ds.y_curr, dtype=torch.float32, device=yw.device)
        ec = torch.tensor(val_ds.e_curr, dtype=torch.float32, device=yw.device)
        enc_type = "te_kln_e" if yw.shape[-1] + ew.shape[-1] == model.h.y_dim else "te_kln"
        z = model.encode(_compose_encoder_input(enc_type, yw, ew))
        z_next = model.encode(_compose_encoder_input(enc_type, ywn, ewn)).detach()
        y_rec = model.decode(z)
        z_lin = model.linear_step(z, ec)
        y_next_tgt = ywn[:, -1, :]
        y_next_pred = model.decode(z_lin)
        loss_rec = f.mse_loss(y_rec, yc).item()
        loss_lin = f.mse_loss(z_lin, z_next).item()
        loss_y_next = f.mse_loss(y_next_pred, y_next_tgt).item()
        delta_hat = float(torch.sqrt(torch.mean((z_next - z_lin) ** 2)).item())
    return {
        "val_loss_rec": loss_rec,
        "val_loss_lin": loss_lin,
        "val_loss_y_next": loss_y_next,
        "val_loss_total": alpha * loss_rec + beta * loss_lin + gamma_y_next * loss_y_next,
        "delta_hat": delta_hat,
    }


def train_te_kln(train_set: Any, val_set: Any, cfg: ExperimentConfig | dict[str, Any]) -> TrainArtifact:
    require_torch()
    import torch
    import torch.nn.functional as f
    from torch.utils.data import DataLoader, TensorDataset

    model_cfg, train_cfg, encoder_type = _resolve_cfg(cfg)
    torch.manual_seed(train_cfg.seed)
    np.random.seed(train_cfg.seed)
    if torch.cuda.is_available() and train_cfg.tf32:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    if isinstance(train_set, list):
        normalizer = fit_normalization_stats(train_set)
    elif isinstance(val_set, list):
        normalizer = fit_normalization_stats(val_set)
    else:
        # WindowDataset input has no episode-level stats, use identity scaling.
        normalizer = NormalizationStats(
            y_mean=np.zeros(8, dtype=float),
            y_std=np.ones(8, dtype=float),
            e_mean=np.zeros(4, dtype=float),
            e_std=np.ones(4, dtype=float),
        )

    train_ds = _to_window_dataset(
        train_set,
        l=model_cfg.window_length,
        pred_steps=model_cfg.pred_steps,
        normalizer=normalizer,
    )
    val_ds = _to_window_dataset(
        val_set,
        l=model_cfg.window_length,
        pred_steps=model_cfg.pred_steps,
        normalizer=normalizer,
    )

    model = _build_model(encoder_type, model_cfg)
    device = _pick_device(train_cfg.device)
    model.to(device)

    tensor_ds = TensorDataset(
        torch.tensor(train_ds.y_window, dtype=torch.float32),
        torch.tensor(train_ds.y_window_next, dtype=torch.float32),
        torch.tensor(train_ds.y_window_future, dtype=torch.float32),
        torch.tensor(train_ds.e_window, dtype=torch.float32),
        torch.tensor(train_ds.e_window_next, dtype=torch.float32),
        torch.tensor(train_ds.e_window_future, dtype=torch.float32),
        torch.tensor(train_ds.y_curr, dtype=torch.float32),
        torch.tensor(train_ds.e_curr, dtype=torch.float32),
        torch.tensor(train_ds.e_future, dtype=torch.float32),
    )
    num_workers = max(0, min(int(train_cfg.num_workers), max(1, (os.cpu_count() or 4) - 1)))
    pin_memory = bool(train_cfg.pin_memory)
    loader = DataLoader(
        tensor_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        drop_last=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
        persistent_workers=(num_workers > 0),
    )
    opt = torch.optim.Adam(model.parameters(), lr=train_cfg.learning_rate)
    use_amp = bool(train_cfg.amp and device.startswith("cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    history: dict[str, list[float]] = {
        "loss": [],
        "loss_rec": [],
        "loss_lin": [],
        "loss_pred": [],
        "loss_y_next": [],
        "loss_wmk": [],
    }

    total_epochs = train_cfg.epochs_stage1 + train_cfg.epochs_stage2
    t0 = time.time()
    for epoch in range(total_epochs):
        if epoch < train_cfg.epochs_stage1:
            eta = train_cfg.eta_stage1
        else:
            eta = train_cfg.eta_stage2
            stage2_ep = epoch - train_cfg.epochs_stage1
            if train_cfg.warmup_epochs_stage2 > 0 and stage2_ep < train_cfg.warmup_epochs_stage2:
                warm = (stage2_ep + 1) / train_cfg.warmup_epochs_stage2
                for g in opt.param_groups:
                    g["lr"] = train_cfg.learning_rate * warm
            else:
                for g in opt.param_groups:
                    g["lr"] = train_cfg.learning_rate

        model.train()
        acc_total = 0.0
        acc_rec = 0.0
        acc_lin = 0.0
        acc_pred = 0.0
        acc_y_next = 0.0
        acc_wmk = 0.0
        n_batches = 0
        n_skipped_nonfinite = 0
        for yw, ywn, ywf, ew, ewn, ewf, yc, ec, ef in loader:
            yw = yw.to(device, non_blocking=pin_memory)
            ywn = ywn.to(device, non_blocking=pin_memory)
            ywf = ywf.to(device, non_blocking=pin_memory)
            ew = ew.to(device, non_blocking=pin_memory)
            ewn = ewn.to(device, non_blocking=pin_memory)
            ewf = ewf.to(device, non_blocking=pin_memory)
            yc = yc.to(device, non_blocking=pin_memory)
            ec = ec.to(device, non_blocking=pin_memory)
            ef = ef.to(device, non_blocking=pin_memory)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type="cuda", enabled=use_amp):
                enc_yw = _compose_encoder_input(encoder_type, yw, ew)
                enc_ywn = _compose_encoder_input(encoder_type, ywn, ewn)
                z = model.encode(enc_yw)
                z_next = model.encode(enc_ywn).detach()
                z_lin = model.linear_step(z, ec)
                y_rec = model.decode(z)
                y_next_tgt = ywn[:, -1, :]
                y_next_pred = model.decode(z_lin)
                loss_rec = f.mse_loss(y_rec, yc)
                loss_lin = f.mse_loss(z_lin, z_next)
                loss_y_next = f.mse_loss(y_next_pred, y_next_tgt)
                loss_pred = torch.zeros((), device=device)
                loss_wmk = torch.zeros((), device=device)
                lambda_wmk = float(getattr(train_cfg, "lambda_wmk_contrast", 0.0))
                wmk_margin = float(getattr(train_cfg, "wmk_margin", 0.0))
                if eta > 0.0:
                    bsz, s_steps = ywf.shape[0], ywf.shape[1]
                    enc_ywf = _compose_encoder_input(
                        encoder_type,
                        ywf.reshape(bsz * s_steps, ywf.shape[2], ywf.shape[3]),
                        ewf.reshape(bsz * s_steps, ewf.shape[2], ewf.shape[3]),
                    )
                    z_future_target = model.encode(enc_ywf).detach()
                    z_future_target = z_future_target.reshape(bsz, s_steps, -1)
                    z_future_pred = model.multi_step_linear(z, ef)
                    loss_pred = f.mse_loss(z_future_pred, z_future_target)
                if lambda_wmk > 0.0 and ec.shape[0] > 1:
                    perm = torch.randperm(ec.shape[0], device=ec.device)
                    ec_shuf = ec[perm]
                    z_lin_shuf = model.linear_step(z, ec_shuf)
                    y_next_shuf = model.decode(z_lin_shuf)
                    loss_y_next_shuf = f.mse_loss(y_next_shuf, y_next_tgt)
                    loss_wmk = torch.relu(wmk_margin + loss_y_next - loss_y_next_shuf)
                loss = (
                    train_cfg.alpha * loss_rec
                    + train_cfg.beta * loss_lin
                    + train_cfg.gamma_y_next * loss_y_next
                    + eta * loss_pred
                    + lambda_wmk * loss_wmk
                )
            if not torch.isfinite(loss):
                n_skipped_nonfinite += 1
                opt.zero_grad(set_to_none=True)
                continue

            scaler.scale(loss).backward()
            if train_cfg.grad_clip > 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg.grad_clip)
            scaler.step(opt)
            scaler.update()
            if hasattr(model, "project_stable_k"):
                model.project_stable_k(max_norm=0.99)

            n_batches += 1
            acc_total += float(loss.item())
            acc_rec += float(loss_rec.item())
            acc_lin += float(loss_lin.item())
            acc_y_next += float(loss_y_next.item())
            acc_pred += float(loss_pred.item()) if eta > 0 else 0.0
            acc_wmk += float(loss_wmk.item()) if float(getattr(train_cfg, "lambda_wmk_contrast", 0.0)) > 0 else 0.0

        history["loss"].append(acc_total / max(1, n_batches))
        history["loss_rec"].append(acc_rec / max(1, n_batches))
        history["loss_lin"].append(acc_lin / max(1, n_batches))
        history["loss_y_next"].append(acc_y_next / max(1, n_batches))
        history["loss_pred"].append(acc_pred / max(1, n_batches))
        history["loss_wmk"].append(acc_wmk / max(1, n_batches))
        log_every = int(getattr(train_cfg, "log_every_epochs", 0))
        if log_every > 0 and ((epoch + 1) % log_every == 0 or epoch == 0 or epoch + 1 == total_epochs):
            elapsed = time.time() - t0
            print(
                f"[train] epoch {epoch+1}/{total_epochs} "
                f"loss={history['loss'][-1]:.6f} rec={history['loss_rec'][-1]:.6f} "
                f"lin={history['loss_lin'][-1]:.6f} ynext={history['loss_y_next'][-1]:.6f} "
                f"pred={history['loss_pred'][-1]:.6f} wmk={history['loss_wmk'][-1]:.6f} elapsed={elapsed:.1f}s",
                flush=True,
            )
        if n_skipped_nonfinite > 0 and (epoch == 0 or epoch % 5 == 0):
            print(f"[warn] skipped non-finite batches at epoch {epoch+1}: {n_skipped_nonfinite}")

    val_metrics = _evaluate(
        model,
        val_ds,
        alpha=train_cfg.alpha,
        beta=train_cfg.beta,
        gamma_y_next=train_cfg.gamma_y_next,
    )
    return TrainArtifact(
        model=model,
        encoder_type=encoder_type,
        history=history,
        val_metrics=val_metrics,
        model_cfg=model_cfg,
        train_cfg=train_cfg,
        device=device,
        normalizer=normalizer,
    )

