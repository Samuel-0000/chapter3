from __future__ import annotations

from copy import deepcopy
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from src.config import AttackConfig, DetectConfig, ExperimentConfig, SimConfig
from src.data import build_dataset
from src.data.episode_generator import Episode
from src.data.normalization import normalize_e, normalize_y
from src.detect import calibrate_threshold_maxpre, run_detector
from src.models import (
    calibrate_maxpre_threshold,
    calibrate_subspace_threshold,
    fit_linear_glr,
    fit_subspace_svd,
    score_episode,
    score_subspace_episode,
)
from src.train import KBArtifact, TrainArtifact, postfit_kb, train_te_kln


@dataclass(slots=True)
class ExperimentResult:
    exp_id: str
    rho: float = float("nan")
    t_det: float = float("nan")
    dr: float = float("nan")
    far: float = float("nan")
    delta_hat: float = float("nan")
    c_a8: float = float("nan")
    slope_fit: float = float("nan")
    slope_theory: float = float("nan")
    details: dict[str, Any] = field(default_factory=dict)


def _clone_sim(cfg: SimConfig) -> SimConfig:
    return SimConfig(**asdict(cfg))


def _none_attack_cfg() -> AttackConfig:
    return AttackConfig(mode="none", attack_start_sec=80.0, record_sec=20.0, attack_sec=40.0)


def _estimate_nominal_control_power(sim_cfg: SimConfig, n_episodes: int = 20) -> float:
    no_wmk = _clone_sim(sim_cfg)
    no_wmk.watermark_sigma2 = 0.0
    h0_eps = build_dataset(no_wmk, _none_attack_cfg(), n_episodes=n_episodes, scenario="h0", start_seed=700000)
    val = np.mean([np.mean(np.sum(ep.u**2, axis=1)) for ep in h0_eps])
    return float(max(val, 1e-8))


def _set_wcr_sigma(sim_cfg: SimConfig, wcr: float, p_nom: float) -> SimConfig:
    c = _clone_sim(sim_cfg)
    c.watermark_sigma2 = float(max(1e-10, wcr * p_nom))
    return c


def _train_pipeline(
    exp_cfg: ExperimentConfig,
    sim_cfg: SimConfig,
    encoder_type: str = "te_kln",
) -> tuple[TrainArtifact, KBArtifact, DetectConfig, list, list]:
    train_eps = build_dataset(sim_cfg, _none_attack_cfg(), exp_cfg.n_train_episodes, "h0", start_seed=0)
    val_eps = build_dataset(sim_cfg, _none_attack_cfg(), exp_cfg.n_val_episodes, "h0", start_seed=10000)
    train_art = train_te_kln(
        train_eps,
        val_eps,
        {
            "model": asdict(exp_cfg.model),
            "train": asdict(exp_cfg.train),
            "encoder_type": encoder_type,
        },
    )
    kb = postfit_kb(train_art, train_eps + val_eps, rho=exp_cfg.train.ridge_rho)
    calib_eps = build_dataset(sim_cfg, _none_attack_cfg(), exp_cfg.n_calib_episodes, "h0", start_seed=20000)

    det_cfg = DetectConfig(**asdict(exp_cfg.detect))
    pre_start = exp_cfg.model.window_length + exp_cfg.detect.window_size + sim_cfg.warmup_steps
    pre_end = exp_cfg.attack.attack_start_step(sim_cfg.dt)
    det_cfg.lambda_threshold = calibrate_threshold_maxpre(kb, calib_eps, det_cfg, pre_range=(pre_start, pre_end))
    return train_art, kb, det_cfg, train_eps, val_eps


def _eval_kb_detector(
    kb: KBArtifact,
    det_cfg: DetectConfig,
    h0_eps: list,
    h1_eps: list,
    attack_start_step: int,
    dt: float,
    warmup: int,
) -> dict[str, float]:
    l = int(kb.model.h.window_length) if hasattr(kb.model, "h") else 30
    pre_lo = l + det_cfg.window_size + warmup
    pre_hi = attack_start_step
    post_lo = attack_start_step

    far_flags = []
    h0_stat = []
    for ep in h0_eps:
        tr = run_detector(kb, ep, det_cfg)
        far_flags.append(bool(np.any(tr.alarm_t[pre_lo:pre_hi])))
        h0_stat.append(float(np.mean(tr.stat_t[post_lo:])))

    det_flags = []
    delays = []
    h1_stat = []
    for ep in h1_eps:
        tr = run_detector(kb, ep, det_cfg)
        h1_stat.append(float(np.mean(tr.stat_t[post_lo:])))
        hits = np.where(tr.alarm_t[post_lo:])[0]
        if hits.size > 0:
            det_flags.append(True)
            delays.append(float(hits[0] * dt))
        else:
            det_flags.append(False)

    far = float(np.mean(np.asarray(far_flags, dtype=float)))
    dr = float(np.mean(np.asarray(det_flags, dtype=float)))
    t_det = float(np.mean(delays)) if delays else float("nan")
    rho = float(np.mean(h1_stat) / max(np.mean(h0_stat), 1e-12))
    return {"far": far, "dr": dr, "t_det": t_det, "rho": rho}


def _eval_linear_glr(
    model,
    threshold: float,
    h0_eps: list,
    h1_eps: list,
    attack_start_step: int,
    dt: float,
    window_size: int,
    warmup: int,
) -> dict[str, float]:
    pre_lo = window_size + warmup
    pre_hi = attack_start_step
    post_lo = attack_start_step
    far_flags = []
    h0_stat = []
    for ep in h0_eps:
        stat, s = score_episode(model, ep, window_size=window_size, use_tilde=False)
        far_flags.append(bool(np.any(s[pre_lo:pre_hi] > threshold)))
        h0_stat.append(float(np.mean(stat[post_lo:])))
    det_flags = []
    delays = []
    h1_stat = []
    for ep in h1_eps:
        stat, s = score_episode(model, ep, window_size=window_size, use_tilde=True)
        h1_stat.append(float(np.mean(stat[post_lo:])))
        hits = np.where(s[post_lo:] > threshold)[0]
        if hits.size > 0:
            det_flags.append(True)
            delays.append(float(hits[0] * dt))
        else:
            det_flags.append(False)
    far = float(np.mean(np.asarray(far_flags, dtype=float)))
    dr = float(np.mean(np.asarray(det_flags, dtype=float)))
    t_det = float(np.mean(delays)) if delays else float("nan")
    rho = float(np.mean(h1_stat) / max(np.mean(h0_stat), 1e-12))
    return {"far": far, "dr": dr, "t_det": t_det, "rho": rho}


def _eval_subspace_svd(
    model,
    threshold: float,
    h0_eps: list,
    h1_eps: list,
    attack_start_step: int,
    dt: float,
    window_size: int,
    warmup: int,
    y_mode: str = "y7",
) -> dict[str, float]:
    pre_lo = model.window_length + window_size + warmup
    pre_hi = attack_start_step
    post_lo = attack_start_step
    far_flags = []
    h0_stat = []
    for ep in h0_eps:
        stat, s = score_subspace_episode(model, ep, window_size=window_size, use_tilde=False, y_mode=y_mode)
        far_flags.append(bool(np.any(s[pre_lo:pre_hi] > threshold)))
        h0_stat.append(float(np.mean(stat[post_lo:])))
    det_flags = []
    delays = []
    h1_stat = []
    for ep in h1_eps:
        stat, s = score_subspace_episode(model, ep, window_size=window_size, use_tilde=True, y_mode=y_mode)
        h1_stat.append(float(np.mean(stat[post_lo:])))
        hits = np.where(s[post_lo:] > threshold)[0]
        if hits.size > 0:
            det_flags.append(True)
            delays.append(float(hits[0] * dt))
        else:
            det_flags.append(False)
    far = float(np.mean(np.asarray(far_flags, dtype=float)))
    dr = float(np.mean(np.asarray(det_flags, dtype=float)))
    t_det = float(np.mean(delays)) if delays else float("nan")
    rho = float(np.mean(h1_stat) / max(np.mean(h0_stat), 1e-12))
    return {"far": far, "dr": dr, "t_det": t_det, "rho": rho}


def _estimate_a8_ratio(kb: KBArtifact, h0_eps: list[Episode]) -> float:
    import torch

    model = kb.model
    l = int(model.h.window_length)
    rows_x = []
    rows_eps = []
    for ep in h0_eps:
        y = normalize_y(ep.y8, kb.normalizer)
        e = normalize_e(ep.e, kb.normalizer)
        y_windows = []
        e_windows = []
        for k in range(l, y.shape[0]):
            y_windows.append(y[k - l : k + 1])
            e_windows.append(e[k - l : k + 1])
        yw = torch.tensor(np.asarray(y_windows, dtype=float), dtype=torch.float32, device=next(model.parameters()).device)
        ew = torch.tensor(np.asarray(e_windows, dtype=float), dtype=torch.float32, device=yw.device)
        with torch.no_grad():
            if getattr(model.h, "y_dim", 8) == 12:
                z = model.encode(torch.cat([yw, ew], dim=-1)).detach().cpu().numpy()
            else:
                z = model.encode(yw).detach().cpu().numpy()
        for j in range(1, z.shape[0]):
            z_prev = z[j - 1]
            z_cur = z[j]
            e_prev = e[l + j - 1]
            eps = z_cur - kb.k @ z_prev - kb.b @ e_prev
            rows_x.append(np.concatenate([z_prev, e_prev], axis=0))
            rows_eps.append(eps)

    x = np.asarray(rows_x, dtype=float)
    y_eps = np.asarray(rows_eps, dtype=float)
    reg = 1e-5 * np.eye(x.shape[1])
    w = np.linalg.solve(x.T @ x + reg, x.T @ y_eps)
    pred = x @ w
    return float(np.sqrt(np.mean(pred**2)) / max(kb.delta_hat, 1e-12))


def run_experiment(exp_id: str, cfg: ExperimentConfig) -> ExperimentResult:
    exp_id = exp_id.lower()
    p_nom = _estimate_nominal_control_power(cfg.sim)
    attack_h1 = AttackConfig(**asdict(cfg.attack))
    attack_step = cfg.attack.attack_start_step(cfg.sim.dt)

    if exp_id in {"e1", "e2"}:
        sim = _clone_sim(cfg.sim)
        if exp_id == "e1":
            sim.enable_db = False
            sim.enable_grc = False
            sim.enable_nonlinear_tie = False
        te_train, te_kb, te_det_cfg, train_eps, val_eps = _train_pipeline(cfg, sim, encoder_type="te_kln")
        te_h0 = build_dataset(sim, _none_attack_cfg(), cfg.n_eval_h0_episodes, "h0", start_seed=30000)
        te_h1 = build_dataset(sim, attack_h1, cfg.n_eval_h1_episodes, "h1", start_seed=40000)
        te_metrics = _eval_kb_detector(te_kb, te_det_cfg, te_h0, te_h1, attack_step, sim.dt, sim.warmup_steps)

        mlp_train, mlp_kb, mlp_det_cfg, _, _ = _train_pipeline(cfg, sim, encoder_type="mlp_koopman")
        mlp_metrics = _eval_kb_detector(mlp_kb, mlp_det_cfg, te_h0, te_h1, attack_step, sim.dt, sim.warmup_steps)

        pre_range = (cfg.model.window_length + cfg.detect.window_size + sim.warmup_steps, attack_step)
        # For E2, support two protocols:
        # - linear_ref: train/calibrate chapter-2 baselines on linear domain and transfer to nonlinear eval.
        # - retrain: train/calibrate chapter-2 baselines on the same nonlinear domain as eval.
        baseline_train_sim = _clone_sim(sim)
        if exp_id == "e2" and str(cfg.e2_baseline_train_domain).lower() == "linear_ref":
            baseline_train_sim.enable_db = False
            baseline_train_sim.enable_grc = False
            baseline_train_sim.enable_nonlinear_tie = False
        baseline_train = build_dataset(
            baseline_train_sim,
            _none_attack_cfg(),
            cfg.n_train_episodes,
            "h0",
            start_seed=0,
        )
        baseline_val = build_dataset(
            baseline_train_sim,
            _none_attack_cfg(),
            cfg.n_val_episodes,
            "h0",
            start_seed=10000,
        )
        baseline_calib = build_dataset(
            baseline_train_sim,
            _none_attack_cfg(),
            cfg.n_calib_episodes,
            "h0",
            start_seed=50000,
        )

        linear_model = fit_linear_glr(baseline_train + baseline_val, reg=1e-5, use_tilde=False)
        linear_th = calibrate_maxpre_threshold(
            linear_model,
            h0_episodes=baseline_calib,
            q=cfg.detect.threshold_quantile,
            pre_range=pre_range,
            window_size=cfg.detect.window_size,
        )
        linear_metrics = _eval_linear_glr(
            linear_model,
            threshold=linear_th,
            h0_eps=te_h0,
            h1_eps=te_h1,
            attack_start_step=attack_step,
            dt=sim.dt,
            window_size=cfg.detect.window_size,
            warmup=sim.warmup_steps,
        )
        subspace_model = fit_subspace_svd(
            baseline_train + baseline_val,
            window_length=cfg.model.window_length,
            rank_mode=cfg.model.subspace_rank_mode,
            energy_keep=cfg.model.subspace_energy_keep,
            r_fixed=cfg.model.subspace_r_fixed,
            use_tilde=False,
            y_mode="y7",
        )
        subspace_th = calibrate_subspace_threshold(
            subspace_model,
            h0_episodes=baseline_calib,
            q=cfg.detect.threshold_quantile,
            pre_range=pre_range,
            window_size=cfg.detect.window_size,
            use_tilde=False,
            y_mode="y7",
        )
        subspace_metrics = _eval_subspace_svd(
            subspace_model,
            threshold=subspace_th,
            h0_eps=te_h0,
            h1_eps=te_h1,
            attack_start_step=attack_step,
            dt=sim.dt,
            window_size=cfg.detect.window_size,
            warmup=sim.warmup_steps,
            y_mode="y7",
        )
        return ExperimentResult(
            exp_id=exp_id,
            rho=te_metrics["rho"],
            t_det=te_metrics["t_det"],
            dr=te_metrics["dr"],
            far=te_metrics["far"],
            delta_hat=te_kb.delta_hat,
            details={
                "te_kln": te_metrics,
                "mlp_koopman": mlp_metrics,
                "linear_glr": linear_metrics,
                "subspace_svd": {**subspace_metrics, "rank": subspace_model.rank},
                "baseline_train_domain": (
                    str(cfg.e2_baseline_train_domain).lower() if exp_id == "e2" else "matched"
                ),
                "te_val": te_train.val_metrics,
                "mlp_val": mlp_train.val_metrics,
            },
        )

    if exp_id == "e3":
        base_wcr = cfg.wcr_scan[min(2, len(cfg.wcr_scan) - 1)]
        sim_train = _set_wcr_sigma(cfg.sim, base_wcr, p_nom)
        _, kb, det_cfg, _, _ = _train_pipeline(cfg, sim_train, encoder_type="te_kln")
        wcrs = []
        deltas = []
        pred_deltas = []
        ss_lo = attack_step + cfg.model.window_length + 1
        b_term = float(np.trace(kb.b.T @ kb.sigma_inv @ kb.b))
        for wcr in cfg.wcr_scan:
            sim_w = _set_wcr_sigma(cfg.sim, wcr, p_nom)
            n_eval = max(60, cfg.n_eval_h0_episodes // 2)
            h0_eps = build_dataset(sim_w, _none_attack_cfg(), n_eval, "h0", start_seed=60000)
            h0_effect = []
            for ep in h0_eps:
                tr_full = run_detector(kb, ep, det_cfg=DetectConfig(window_size=det_cfg.window_size))
                ep_zero = Episode(
                    x=ep.x,
                    y8=ep.y8,
                    y7=ep.y7,
                    u=ep.u,
                    u_nom=ep.u_nom,
                    e=np.zeros_like(ep.e),
                    y_tilde=ep.y_tilde,
                    meta=ep.meta,
                )
                tr_zero = run_detector(kb, ep_zero, det_cfg=DetectConfig(window_size=det_cfg.window_size))
                h0_effect.append(float(np.mean(tr_full.stat_t[ss_lo:]) - np.mean(tr_zero.stat_t[ss_lo:])))

            # Empirical normalized watermark variance under current wcr.
            e_all = np.concatenate([ep.e for ep in h0_eps], axis=0)
            e_norm = normalize_e(e_all, kb.normalizer)
            sigma_e_norm2 = float(np.mean(np.var(e_norm, axis=0)))

            wcrs.append(float(wcr))
            deltas.append(float(np.mean(h0_effect)))
            pred_deltas.append(float(sigma_e_norm2 * b_term))
        slope_fit = float(np.polyfit(np.asarray(wcrs), np.asarray(deltas), 1)[0])
        slope_theory = float(np.polyfit(np.asarray(wcrs), np.asarray(pred_deltas), 1)[0])
        return ExperimentResult(
            exp_id=exp_id,
            slope_fit=slope_fit,
            slope_theory=slope_theory,
            details={"wcr": wcrs, "delta_stat": deltas, "delta_pred": pred_deltas},
        )

    if exp_id == "e4":
        curve = []
        for l in cfg.l_scan:
            local = deepcopy(cfg)
            local.model.window_length = int(l)
            _, kb, det_cfg, _, _ = _train_pipeline(local, local.sim, encoder_type="te_kln")
            h0_eps = build_dataset(local.sim, _none_attack_cfg(), max(40, local.n_eval_h0_episodes // 5), "h0", start_seed=80000 + l)
            h1_eps = build_dataset(local.sim, attack_h1, max(40, local.n_eval_h1_episodes // 5), "h1", start_seed=90000 + l)
            m = _eval_kb_detector(kb, det_cfg, h0_eps, h1_eps, attack_step, local.sim.dt, local.sim.warmup_steps)
            curve.append({"L": int(l), "delta_hat": kb.delta_hat, "dr": m["dr"]})
        best = max(curve, key=lambda x: x["dr"])
        return ExperimentResult(exp_id=exp_id, dr=best["dr"], delta_hat=best["delta_hat"], details={"curve": curve})

    if exp_id == "e5":
        te_train, te_kb, te_det, _, _ = _train_pipeline(cfg, cfg.sim, encoder_type="te_kln")
        mlp_train, mlp_kb, mlp_det, _, _ = _train_pipeline(cfg, cfg.sim, encoder_type="mlp_koopman")
        tee_train, tee_kb, tee_det, _, _ = _train_pipeline(cfg, cfg.sim, encoder_type="te_kln_e")
        h0 = build_dataset(cfg.sim, _none_attack_cfg(), max(60, cfg.n_eval_h0_episodes // 3), "h0", start_seed=110000)
        h1 = build_dataset(cfg.sim, attack_h1, max(60, cfg.n_eval_h1_episodes // 3), "h1", start_seed=120000)
        m_te = _eval_kb_detector(te_kb, te_det, h0, h1, attack_step, cfg.sim.dt, cfg.sim.warmup_steps)
        m_mlp = _eval_kb_detector(mlp_kb, mlp_det, h0, h1, attack_step, cfg.sim.dt, cfg.sim.warmup_steps)
        m_tee = _eval_kb_detector(tee_kb, tee_det, h0, h1, attack_step, cfg.sim.dt, cfg.sim.warmup_steps)
        return ExperimentResult(
            exp_id=exp_id,
            rho=m_te["rho"],
            t_det=m_te["t_det"],
            dr=m_te["dr"],
            delta_hat=te_kb.delta_hat,
            details={
                "te_kln": {**m_te, "delta_hat": te_kb.delta_hat, "val": te_train.val_metrics},
                "mlp_koopman": {**m_mlp, "delta_hat": mlp_kb.delta_hat, "val": mlp_train.val_metrics},
                "te_kln_e": {**m_tee, "delta_hat": tee_kb.delta_hat, "val": tee_train.val_metrics},
            },
        )

    if exp_id == "e6":
        _, kb, det_cfg, _, _ = _train_pipeline(cfg, cfg.sim, encoder_type="te_kln")
        h0 = build_dataset(cfg.sim, _none_attack_cfg(), cfg.n_eval_h0_episodes, "h0", start_seed=130000)
        h1_dummy = build_dataset(cfg.sim, attack_h1, max(1, cfg.n_eval_h1_episodes // 20), "h1", start_seed=140000)
        metrics = _eval_kb_detector(kb, det_cfg, h0, h1_dummy, attack_step, cfg.sim.dt, cfg.sim.warmup_steps)
        return ExperimentResult(exp_id=exp_id, far=metrics["far"], details={"threshold": det_cfg.lambda_threshold})

    if exp_id == "e7":
        _, kb, det_cfg, train_eps, val_eps = _train_pipeline(cfg, cfg.sim, encoder_type="te_kln")
        c = _estimate_a8_ratio(kb, train_eps + val_eps)
        h0 = build_dataset(cfg.sim, _none_attack_cfg(), max(50, cfg.n_eval_h0_episodes // 4), "h0", start_seed=150000)
        h1 = build_dataset(cfg.sim, attack_h1, max(50, cfg.n_eval_h1_episodes // 4), "h1", start_seed=160000)
        m = _eval_kb_detector(kb, det_cfg, h0, h1, attack_step, cfg.sim.dt, cfg.sim.warmup_steps)
        return ExperimentResult(exp_id=exp_id, c_a8=c, dr=m["dr"], far=m["far"], delta_hat=kb.delta_hat)

    raise ValueError(f"Unsupported exp_id={exp_id}")


def save_result(result: ExperimentResult, out_dir: str | Path) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result.exp_id}.npz"
    payload = {
        "exp_id": result.exp_id,
        "rho": result.rho,
        "t_det": result.t_det,
        "dr": result.dr,
        "far": result.far,
        "delta_hat": result.delta_hat,
        "c_a8": result.c_a8,
        "slope_fit": result.slope_fit,
        "slope_theory": result.slope_theory,
        "details": np.array([result.details], dtype=object),
    }
    np.savez(path, **payload)
    return path

