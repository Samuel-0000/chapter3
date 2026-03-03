from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.config import AttackConfig, DetectConfig
from src.detect import calibrate_threshold_maxpre, run_detector
from src.models import (
    calibrate_maxpre_threshold,
    calibrate_subspace_threshold,
    fit_linear_glr,
    fit_subspace_svd,
    score_episode,
    score_subspace_episode,
)
from src.train import postfit_kb, train_te_kln

from v2.ieee39_model import IEEE39Config, build_dataset, make_linear_reference


def _none_attack_cfg(attack: AttackConfig) -> AttackConfig:
    return AttackConfig(
        mode="none",
        attack_start_sec=attack.attack_start_sec,
        record_sec=attack.record_sec,
        attack_sec=attack.attack_sec,
    )


def _jsonable(obj: Any):
    if isinstance(obj, dict):
        return {k: _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(payload), f, ensure_ascii=False, indent=2)


def _eval_kb(kb, det_cfg: DetectConfig, h0_eps, h1_eps, attack_step: int, dt: float, warmup: int, l: int) -> dict[str, float]:
    pre_lo = l + det_cfg.window_size + warmup
    pre_hi = attack_step
    post_lo = attack_step
    far_flags = []
    h0_stat = []
    for ep in h0_eps:
        tr = run_detector(kb, ep, det_cfg)
        far_flags.append(bool(np.any(tr.alarm_t[pre_lo:pre_hi])))
        h0_stat.append(float(np.mean(tr.stat_t[post_lo:])))
    det_flags = []
    delays = []
    h1_stat = []
    h1_pre_flags = []
    for ep in h1_eps:
        tr = run_detector(kb, ep, det_cfg)
        h1_stat.append(float(np.mean(tr.stat_t[post_lo:])))
        h1_pre_flags.append(bool(np.any(tr.alarm_t[pre_lo:pre_hi])))
        hit = np.where(tr.alarm_t[post_lo:])[0]
        if hit.size > 0:
            det_flags.append(True)
            delays.append(float(hit[0] * dt))
        else:
            det_flags.append(False)
    return {
        "far": float(np.mean(np.asarray(far_flags, dtype=float))),
        "h1_pre_alarm_rate": float(np.mean(np.asarray(h1_pre_flags, dtype=float))),
        "dr": float(np.mean(np.asarray(det_flags, dtype=float))),
        "t_det": float(np.mean(delays)) if delays else float("nan"),
        "rho": float(np.mean(h1_stat) / max(np.mean(h0_stat), 1e-12)),
    }


def _eval_linear(model, th: float, h0_eps, h1_eps, attack_step: int, dt: float, warmup: int, w: int) -> dict[str, float]:
    pre_lo = w + warmup
    pre_hi = attack_step
    post_lo = attack_step
    far_flags = []
    h0_stat = []
    for ep in h0_eps:
        stat, s = score_episode(model, ep, window_size=w, use_tilde=False)
        far_flags.append(bool(np.any(s[pre_lo:pre_hi] > th)))
        h0_stat.append(float(np.mean(stat[post_lo:])))
    det_flags = []
    delays = []
    h1_stat = []
    h1_pre_flags = []
    for ep in h1_eps:
        stat, s = score_episode(model, ep, window_size=w, use_tilde=True)
        h1_stat.append(float(np.mean(stat[post_lo:])))
        h1_pre_flags.append(bool(np.any(s[pre_lo:pre_hi] > th)))
        hit = np.where(s[post_lo:] > th)[0]
        if hit.size > 0:
            det_flags.append(True)
            delays.append(float(hit[0] * dt))
        else:
            det_flags.append(False)
    return {
        "far": float(np.mean(np.asarray(far_flags, dtype=float))),
        "h1_pre_alarm_rate": float(np.mean(np.asarray(h1_pre_flags, dtype=float))),
        "dr": float(np.mean(np.asarray(det_flags, dtype=float))),
        "t_det": float(np.mean(delays)) if delays else float("nan"),
        "rho": float(np.mean(h1_stat) / max(np.mean(h0_stat), 1e-12)),
    }


def _eval_subspace(model, th: float, h0_eps, h1_eps, attack_step: int, dt: float, warmup: int, w: int) -> dict[str, float]:
    pre_lo = model.window_length + w + warmup
    pre_hi = attack_step
    post_lo = attack_step
    far_flags = []
    h0_stat = []
    for ep in h0_eps:
        stat, s = score_subspace_episode(model, ep, window_size=w, use_tilde=False, y_mode="y7")
        far_flags.append(bool(np.any(s[pre_lo:pre_hi] > th)))
        h0_stat.append(float(np.mean(stat[post_lo:])))
    det_flags = []
    delays = []
    h1_stat = []
    h1_pre_flags = []
    for ep in h1_eps:
        stat, s = score_subspace_episode(model, ep, window_size=w, use_tilde=True, y_mode="y7")
        h1_stat.append(float(np.mean(stat[post_lo:])))
        h1_pre_flags.append(bool(np.any(s[pre_lo:pre_hi] > th)))
        hit = np.where(s[post_lo:] > th)[0]
        if hit.size > 0:
            det_flags.append(True)
            delays.append(float(hit[0] * dt))
        else:
            det_flags.append(False)
    return {
        "far": float(np.mean(np.asarray(far_flags, dtype=float))),
        "h1_pre_alarm_rate": float(np.mean(np.asarray(h1_pre_flags, dtype=float))),
        "dr": float(np.mean(np.asarray(det_flags, dtype=float))),
        "t_det": float(np.mean(delays)) if delays else float("nan"),
        "rho": float(np.mean(h1_stat) / max(np.mean(h0_stat), 1e-12)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="IEEE39-inspired nonlinear smoke run in v2")
    parser.add_argument("--out-dir", default="v2/results")
    parser.add_argument("--tag", default="smoke")
    parser.add_argument("--attack-mode", choices=["sensor_replay", "full_replay"], default="sensor_replay")
    parser.add_argument("--replay-index-mode", choices=["cyclic", "nearest"], default="cyclic")
    parser.add_argument("--replay-match-space", choices=["y8", "y7"], default="y8")
    parser.add_argument("--replay-ref-policy", choices=["best_match", "latest", "fixed0"], default="best_match")
    parser.add_argument("--replay-align-mode", choices=["none", "offset", "offset_drift"], default="offset_drift")
    parser.add_argument("--replay-blend-sec", type=float, default=0.4)
    parser.add_argument("--replay-drift-clip", type=float, default=0.02)
    parser.add_argument("--replay-smooth-penalty", type=float, default=0.0)
    parser.add_argument("--replay-adapt-eta", type=float, default=0.2)
    parser.add_argument("--watermark-sigma2", type=float, default=1e-3)
    parser.add_argument("--watermark-mode", choices=["gaussian", "switching"], default="gaussian")
    parser.add_argument("--watermark-sigma2-alt", type=float, default=0.0)
    parser.add_argument("--watermark-switch-period-steps", type=int, default=50)
    parser.add_argument("--encoder-type", choices=["te_kln", "te_kln_e"], default="te_kln")
    parser.add_argument("--te-threshold-scale", type=float, default=1.0)
    parser.add_argument("--threshold-q", type=float, default=0.9995)
    parser.add_argument("--load-type", choices=["multi_step", "sine"], default="multi_step")
    parser.add_argument("--load-sine-amp", type=float, default=0.10)
    parser.add_argument("--load-sine-freq-hz", type=float, default=0.04)
    parser.add_argument("--load-sine-h2-ratio", type=float, default=0.35)
    parser.add_argument("--deadband-hz", type=float, default=0.05)
    parser.add_argument("--grc-limit-step", type=float, default=4e-4)
    parser.add_argument("--process-noise-std", type=float, default=2e-4)
    parser.add_argument("--meas-noise-std", type=float, default=2e-4)
    parser.add_argument("--attack-start-sec", type=float, default=90.0)
    parser.add_argument("--record-sec", type=float, default=25.0)
    parser.add_argument("--attack-sec", type=float, default=40.0)
    parser.add_argument("--warmup-steps", type=int, default=40)
    parser.add_argument("--n-train", type=int, default=28)
    parser.add_argument("--n-val", type=int, default=8)
    parser.add_argument("--n-calib", type=int, default=48)
    parser.add_argument("--n-eval", type=int, default=48)
    parser.add_argument("--epochs-stage1", type=int, default=6)
    parser.add_argument("--epochs-stage2", type=int, default=8)
    parser.add_argument("--window-length", type=int, default=16)
    parser.add_argument("--pred-steps", type=int, default=4)
    parser.add_argument("--n-z", type=int, default=48)
    parser.add_argument("--d-model", type=int, default=96)
    parser.add_argument("--n-layers", type=int, default=3)
    parser.add_argument("--lambda-wmk-contrast", type=float, default=0.0)
    parser.add_argument("--wmk-margin", type=float, default=0.0)
    parser.add_argument("--max-h1-prealarm-rate", type=float, default=0.05)
    parser.add_argument("--strict-h1-precheck", action="store_true")
    parser.add_argument("--covert-max-dr-far-gap", type=float, default=0.05)
    parser.add_argument("--strict-covert-check", action="store_true")
    parser.add_argument("--gate-scope", choices=["all", "retrain_only", "ch2_svd"], default="retrain_only")
    parser.add_argument("--seed", type=int, default=3901)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / f"ieee39_{args.tag}_results.json"

    sim = IEEE39Config(
        dt=0.1,
        horizon_sec=160.0,
        warmup_steps=int(args.warmup_steps),
        seed=int(args.seed),
        watermark_sigma2=float(args.watermark_sigma2),
        watermark_mode=str(args.watermark_mode),
        watermark_sigma2_alt=float(args.watermark_sigma2_alt),
        watermark_switch_period_steps=int(args.watermark_switch_period_steps),
        deadband_hz=float(args.deadband_hz),
        grc_limit_step=float(args.grc_limit_step),
        enable_sine_tie=True,
        enable_deadband=True,
        enable_grc=True,
        enable_gov_sat=True,
        load_type=str(args.load_type),
        load_sine_amp=float(args.load_sine_amp),
        load_sine_freq_hz=float(args.load_sine_freq_hz),
        load_sine_h2_ratio=float(args.load_sine_h2_ratio),
        process_noise_std=float(args.process_noise_std),
        meas_noise_std=float(args.meas_noise_std),
    )
    attack = AttackConfig(
        mode=str(args.attack_mode),
        attack_start_sec=float(args.attack_start_sec),
        record_sec=float(args.record_sec),
        attack_sec=float(args.attack_sec),
        replay_ref_policy=str(args.replay_ref_policy),
        replay_match_lookback_sec=6.0,
        replay_match_cycles=8,
        replay_index_mode=str(args.replay_index_mode),
        replay_match_space=str(args.replay_match_space),
        replay_smooth_penalty=float(args.replay_smooth_penalty),
        replay_align_mode=str(args.replay_align_mode),
        replay_blend_sec=float(args.replay_blend_sec),
        replay_drift_clip=float(args.replay_drift_clip),
        replay_adapt_eta=float(args.replay_adapt_eta),
    )
    det = DetectConfig(window_size=8, threshold_quantile=float(args.threshold_q), covariance_reg=1e-6)
    model_cfg = {
        "window_length": int(args.window_length),
        "n_z": int(args.n_z),
        "d_model": int(args.d_model),
        "n_heads": 4,
        "n_layers": int(args.n_layers),
        "ffn_ratio": 3,
        "dropout": 0.1,
        "pred_steps": int(args.pred_steps),
        "subspace_rank_mode": "input_dim",
        "subspace_energy_keep": 0.99,
        "subspace_r_fixed": None,
    }
    train_cfg = {
        "batch_size": 192,
        "learning_rate": 3e-4,
        "epochs_stage1": int(args.epochs_stage1),
        "epochs_stage2": int(args.epochs_stage2),
        "warmup_epochs_stage2": 2,
        "alpha": 1.0,
        "beta": 2.0,
        "eta_stage1": 0.0,
        "eta_stage2": 0.5,
        "gamma_y_next": 0.5,
        "lambda_wmk_contrast": float(args.lambda_wmk_contrast),
        "wmk_margin": float(args.wmk_margin),
        "ridge_rho": 1e-4,
        "grad_clip": 1.0,
        "device": "auto",
        "seed": sim.seed,
        "num_workers": 0,
        "pin_memory": False,
        "amp": False,
        "tf32": True,
        "log_every_epochs": 2,
    }
    n_train = int(args.n_train)
    n_val = int(args.n_val)
    n_calib = int(args.n_calib)
    n_eval = int(args.n_eval)

    print("[1/6] Build nonlinear datasets...", flush=True)
    h0_attack = _none_attack_cfg(attack)
    train_eps = build_dataset(sim, h0_attack, n_train, "h0", start_seed=0)
    val_eps = build_dataset(sim, h0_attack, n_val, "h0", start_seed=10000)
    calib_eps = build_dataset(sim, h0_attack, n_calib, "h0", start_seed=20000)
    h0_eval = build_dataset(sim, h0_attack, n_eval, "h0", start_seed=30000)
    h1_eval = build_dataset(sim, attack, n_eval, "h1", start_seed=40000)

    print("[2/6] Train TE-KLN...", flush=True)
    art = train_te_kln(
        train_eps,
        val_eps,
        {"model": model_cfg, "train": train_cfg, "encoder_type": str(args.encoder_type)},
    )
    kb = postfit_kb(art, train_eps + val_eps, rho=float(train_cfg["ridge_rho"]))

    print("[3/6] Calibrate TE threshold and evaluate...", flush=True)
    attack_step = attack.attack_start_step(sim.dt)
    pre_range_te = (int(model_cfg["window_length"]) + det.window_size + sim.warmup_steps, attack_step)
    pre_range_lin = (det.window_size + sim.warmup_steps, attack_step)
    pre_range_svd = pre_range_te
    det.lambda_threshold = calibrate_threshold_maxpre(kb, calib_eps, det, pre_range=pre_range_te)
    det.lambda_threshold = float(det.lambda_threshold) * float(args.te_threshold_scale)
    te_metrics = _eval_kb(
        kb,
        det,
        h0_eval,
        h1_eval,
        attack_step=attack_step,
        dt=sim.dt,
        warmup=sim.warmup_steps,
        l=int(model_cfg["window_length"]),
    )

    baseline_results: dict[str, Any] = {}
    for mode in ("linear_ref", "retrain"):
        print(f"[4-5/6] Baseline mode={mode}...", flush=True)
        if mode == "linear_ref":
            sim_base = make_linear_reference(sim)
            b_train = build_dataset(sim_base, h0_attack, n_train, "h0", start_seed=50000)
            b_val = build_dataset(sim_base, h0_attack, n_val, "h0", start_seed=60000)
            b_calib = build_dataset(sim_base, h0_attack, n_calib, "h0", start_seed=70000)
        else:
            b_train = train_eps
            b_val = val_eps
            b_calib = calib_eps

        lin = fit_linear_glr(b_train + b_val, reg=1e-5, use_tilde=False)
        lin_th = calibrate_maxpre_threshold(
            lin,
            h0_episodes=b_calib,
            q=det.threshold_quantile,
            pre_range=pre_range_lin,
            window_size=det.window_size,
        )
        lin_m = _eval_linear(lin, lin_th, h0_eval, h1_eval, attack_step, sim.dt, sim.warmup_steps, det.window_size)

        ssvd = fit_subspace_svd(
            b_train + b_val,
            window_length=int(model_cfg["window_length"]),
            rank_mode="input_dim",
            energy_keep=0.99,
            r_fixed=None,
            use_tilde=False,
            y_mode="y7",
        )
        ssvd_th = calibrate_subspace_threshold(
            ssvd,
            h0_episodes=b_calib,
            q=det.threshold_quantile,
            pre_range=pre_range_svd,
            window_size=det.window_size,
            use_tilde=False,
            y_mode="y7",
        )
        ssvd_m = _eval_subspace(ssvd, ssvd_th, h0_eval, h1_eval, attack_step, sim.dt, sim.warmup_steps, det.window_size)
        baseline_results[mode] = {
            "linear_glr": lin_m,
            "subspace_svd": {**ssvd_m, "rank": int(ssvd.rank)},
        }

    print("[6/6] Save results...", flush=True)
    payload = {
        "setup": {
            "sim": asdict(sim),
            "attack": asdict(attack),
            "detect": asdict(det),
            "model": model_cfg,
            "train": train_cfg,
            "encoder_type": str(args.encoder_type),
            "counts": {"n_train": n_train, "n_val": n_val, "n_calib": n_calib, "n_eval": n_eval},
        },
        "te_kln": {**te_metrics, "delta_hat": float(kb.delta_hat), "threshold": float(det.lambda_threshold)},
        "baselines": baseline_results,
        "te_val_metrics": art.val_metrics,
    }
    precheck_rows = {
        "te_kln": float(te_metrics["h1_pre_alarm_rate"]),
        "linear_ref_linear": float(baseline_results["linear_ref"]["linear_glr"]["h1_pre_alarm_rate"]),
        "linear_ref_svd": float(baseline_results["linear_ref"]["subspace_svd"]["h1_pre_alarm_rate"]),
        "retrain_linear": float(baseline_results["retrain"]["linear_glr"]["h1_pre_alarm_rate"]),
        "retrain_svd": float(baseline_results["retrain"]["subspace_svd"]["h1_pre_alarm_rate"]),
    }
    gate_scope = str(args.gate_scope).lower()
    if gate_scope == "retrain_only":
        precheck_used = {
            "te_kln": precheck_rows["te_kln"],
            "retrain_linear": precheck_rows["retrain_linear"],
            "retrain_svd": precheck_rows["retrain_svd"],
        }
    elif gate_scope == "ch2_svd":
        precheck_used = {
            "te_kln": precheck_rows["te_kln"],
            "retrain_svd": precheck_rows["retrain_svd"],
        }
    else:
        precheck_used = precheck_rows
    precheck = {
        "target_max_h1_prealarm_rate": float(args.max_h1_prealarm_rate),
        "rows_all": precheck_rows,
        "rows_used": precheck_used,
        "gate_scope": str(args.gate_scope),
    }
    precheck["max_used"] = float(max(precheck_used.values()))
    precheck["pass_all"] = bool(precheck["max_used"] <= float(args.max_h1_prealarm_rate))
    payload["pre_attack_check"] = precheck

    # Covert baseline check (mainly for WCR=0): DR should be close to FAR.
    covert_rows_all = {
        "te_kln": {"far": float(te_metrics["far"]), "dr": float(te_metrics["dr"])},
        "linear_ref_linear": {
            "far": float(baseline_results["linear_ref"]["linear_glr"]["far"]),
            "dr": float(baseline_results["linear_ref"]["linear_glr"]["dr"]),
        },
        "linear_ref_svd": {
            "far": float(baseline_results["linear_ref"]["subspace_svd"]["far"]),
            "dr": float(baseline_results["linear_ref"]["subspace_svd"]["dr"]),
        },
        "retrain_linear": {
            "far": float(baseline_results["retrain"]["linear_glr"]["far"]),
            "dr": float(baseline_results["retrain"]["linear_glr"]["dr"]),
        },
        "retrain_svd": {
            "far": float(baseline_results["retrain"]["subspace_svd"]["far"]),
            "dr": float(baseline_results["retrain"]["subspace_svd"]["dr"]),
        },
    }
    for v in covert_rows_all.values():
        v["gap"] = float(abs(v["dr"] - v["far"]))
    if gate_scope == "retrain_only":
        covert_rows_used = {
            "te_kln": covert_rows_all["te_kln"],
            "retrain_linear": covert_rows_all["retrain_linear"],
            "retrain_svd": covert_rows_all["retrain_svd"],
        }
    elif gate_scope == "ch2_svd":
        covert_rows_used = {
            "te_kln": covert_rows_all["te_kln"],
            "retrain_svd": covert_rows_all["retrain_svd"],
        }
    else:
        covert_rows_used = covert_rows_all
    covert_max_gap = float(max(v["gap"] for v in covert_rows_used.values()))
    covert_check = {
        "target_max_gap": float(args.covert_max_dr_far_gap),
        "max_gap": covert_max_gap,
        "rows_all": covert_rows_all,
        "rows_used": covert_rows_used,
        "gate_scope": str(args.gate_scope),
        "pass_all": bool(covert_max_gap <= float(args.covert_max_dr_far_gap)),
        "note": "For WCR=0, covert replay should have DR close to FAR.",
    }
    payload["covert_check"] = covert_check
    _save_json(out_json, payload)
    print(f"Done. Results -> {out_json}", flush=True)
    if args.strict_h1_precheck and not precheck["pass_all"]:
        raise SystemExit(
            "Pre-attack check failed: some h1_pre_alarm_rate exceeds max-h1-prealarm-rate. "
            f"See {out_json} -> pre_attack_check"
        )
    if args.strict_covert_check and not covert_check["pass_all"]:
        raise SystemExit(
            "Covert baseline check failed: DR-FAR gap too large for at least one detector. "
            f"See {out_json} -> covert_check"
        )


if __name__ == "__main__":
    main()
