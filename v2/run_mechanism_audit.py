from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

from src.config import AttackConfig
from src.data.episode_generator import Episode
from src.models import (
    calibrate_maxpre_threshold,
    calibrate_subspace_threshold,
    fit_linear_glr,
    fit_subspace_svd,
    score_episode,
    score_subspace_episode,
)
from v2.ieee39_model import IEEE39Config, build_dataset


def _none_attack_cfg(attack: AttackConfig) -> AttackConfig:
    return AttackConfig(
        mode="none",
        attack_start_sec=attack.attack_start_sec,
        record_sec=attack.record_sec,
        attack_sec=attack.attack_sec,
    )


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _to_json(obj: Any):
    if isinstance(obj, dict):
        return {k: _to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _episode_with(ep: Episode, y_mode: str = "tilde", e_mode: str = "orig") -> Episode:
    y_tilde = ep.y_tilde if y_mode == "tilde" else ep.y8
    e = ep.e if e_mode == "orig" else np.zeros_like(ep.e)
    return Episode(
        x=ep.x,
        y8=ep.y8,
        y7=ep.y7,
        u=ep.u,
        u_nom=ep.u_nom,
        e=e,
        y_tilde=y_tilde,
        meta=ep.meta,
    )


def _sliding_sum(stat: np.ndarray, w: int) -> np.ndarray:
    s = np.zeros_like(stat, dtype=float)
    ring = np.zeros(w, dtype=float)
    rs = 0.0
    idx = 0
    for k in range(len(stat)):
        rs -= ring[idx]
        ring[idx] = stat[k]
        rs += ring[idx]
        idx = (idx + 1) % w
        s[k] = rs
    return s


def _mean_post(vals: list[np.ndarray], post_lo: int) -> float:
    return float(np.mean([np.mean(v[post_lo:]) for v in vals]))


def _eval_binary(maxpre: list[float], post_series: list[np.ndarray], th: float, post_lo: int, dt: float) -> dict[str, float]:
    far = float(np.mean([m > th for m in maxpre]))
    det_flags = []
    delays = []
    for s in post_series:
        hit = np.where(s[post_lo:] > th)[0]
        det_flags.append(hit.size > 0)
        if hit.size > 0:
            delays.append(float(hit[0] * dt))
    return {
        "far": far,
        "dr": float(np.mean(det_flags)),
        "t_det": float(np.mean(delays)) if delays else float("nan"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Mechanism audit for v2 IEEE39-inspired experiments.")
    parser.add_argument("--out-dir", default="v2/results")
    parser.add_argument("--tag", default="audit")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_path = out_dir / f"ieee39_{args.tag}_mechanism.json"

    sim = IEEE39Config(
        dt=0.1,
        horizon_sec=160.0,
        warmup_steps=40,
        seed=3901,
        watermark_sigma2=5e-4,
        deadband_hz=0.05,
        grc_limit_step=4e-4,
        enable_sine_tie=True,
        enable_deadband=True,
        enable_grc=True,
        enable_gov_sat=True,
    )
    attack = AttackConfig(
        mode="sensor_replay",
        attack_start_sec=90.0,
        record_sec=25.0,
        attack_sec=40.0,
        replay_ref_policy="best_match",
        replay_match_lookback_sec=6.0,
        replay_match_cycles=8,
        replay_index_mode="nearest",
        replay_smooth_penalty=0.02,
        replay_align_mode="offset_drift",
        replay_blend_sec=0.4,
        replay_drift_clip=0.02,
        replay_adapt_eta=0.25,
    )
    h0_attack = _none_attack_cfg(attack)

    n_train, n_val, n_calib, n_eval = 28, 8, 48, 48
    print("[audit] building datasets...", flush=True)
    train = build_dataset(sim, h0_attack, n_train, "h0", start_seed=0)
    val = build_dataset(sim, h0_attack, n_val, "h0", start_seed=10000)
    calib = build_dataset(sim, h0_attack, n_calib, "h0", start_seed=20000)
    h0 = build_dataset(sim, h0_attack, n_eval, "h0", start_seed=30000)
    h1 = build_dataset(sim, attack, n_eval, "h1", start_seed=40000)

    print("[audit] fitting baselines...", flush=True)
    w = 8
    l = 16
    q = 0.9995
    pre_lo = l + w + sim.warmup_steps
    pre_hi = attack.attack_start_step(sim.dt)
    post_lo = attack.attack_start_step(sim.dt)

    lin = fit_linear_glr(train + val, reg=1e-5, use_tilde=False)
    ssvd = fit_subspace_svd(
        train + val,
        window_length=l,
        rank_mode="input_dim",
        energy_keep=0.99,
        r_fixed=None,
        use_tilde=False,
        y_mode="y7",
    )

    print("[audit] decomposing full/y-only/e-only...", flush=True)
    lin_h0 = []
    lin_h1_full = []
    lin_h1_y = []
    lin_h1_e = []
    svd_h0 = []
    svd_h1_full = []
    svd_h1_y = []
    svd_h1_e = []

    for ep in h0:
        st_lin, _ = score_episode(lin, _episode_with(ep, "true", "orig"), window_size=w, use_tilde=False)
        st_svd, _ = score_subspace_episode(
            ssvd, _episode_with(ep, "true", "orig"), window_size=w, use_tilde=False, y_mode="y7"
        )
        lin_h0.append(st_lin)
        svd_h0.append(st_svd)
    for ep in h1:
        st_lin_full, _ = score_episode(lin, _episode_with(ep, "tilde", "orig"), window_size=w, use_tilde=True)
        st_lin_y, _ = score_episode(lin, _episode_with(ep, "tilde", "zero"), window_size=w, use_tilde=True)
        st_lin_e, _ = score_episode(lin, _episode_with(ep, "true", "orig"), window_size=w, use_tilde=False)
        lin_h1_full.append(st_lin_full)
        lin_h1_y.append(st_lin_y)
        lin_h1_e.append(st_lin_e)

        st_svd_full, _ = score_subspace_episode(
            ssvd, _episode_with(ep, "tilde", "orig"), window_size=w, use_tilde=True, y_mode="y7"
        )
        st_svd_y, _ = score_subspace_episode(
            ssvd, _episode_with(ep, "tilde", "zero"), window_size=w, use_tilde=True, y_mode="y7"
        )
        st_svd_e, _ = score_subspace_episode(
            ssvd, _episode_with(ep, "true", "orig"), window_size=w, use_tilde=False, y_mode="y7"
        )
        svd_h1_full.append(st_svd_full)
        svd_h1_y.append(st_svd_y)
        svd_h1_e.append(st_svd_e)

    def _decomp(h0_list, full_list, y_list, e_list) -> dict[str, float]:
        h0 = _mean_post(h0_list, post_lo)
        full = _mean_post(full_list, post_lo)
        y = _mean_post(y_list, post_lo)
        e = _mean_post(e_list, post_lo)
        df = max(full - h0, 1e-12)
        return {
            "h0_post": h0,
            "h1_full_post": full,
            "h1_yonly_post": y,
            "h1_eonly_post": e,
            "delta_full": full - h0,
            "delta_yonly": y - h0,
            "delta_eonly": e - h0,
            "frac_y": float((y - h0) / df),
            "frac_e": float((e - h0) / df),
        }

    lin_decomp = _decomp(lin_h0, lin_h1_full, lin_h1_y, lin_h1_e)
    svd_decomp = _decomp(svd_h0, svd_h1_full, svd_h1_y, svd_h1_e)

    print("[audit] evaluating y-suppressed stats...", flush=True)
    # Differential statistics: stat(full) - stat(y_only)
    lin_h0_diff = []
    lin_h1_diff = []
    svd_h0_diff = []
    svd_h1_diff = []
    for ep in h0:
        st1, _ = score_episode(lin, _episode_with(ep, "tilde", "orig"), window_size=w, use_tilde=True)
        st0, _ = score_episode(lin, _episode_with(ep, "tilde", "zero"), window_size=w, use_tilde=True)
        lin_h0_diff.append(_sliding_sum(st1 - st0, w))
        st1s, _ = score_subspace_episode(ssvd, _episode_with(ep, "tilde", "orig"), window_size=w, use_tilde=True, y_mode="y7")
        st0s, _ = score_subspace_episode(ssvd, _episode_with(ep, "tilde", "zero"), window_size=w, use_tilde=True, y_mode="y7")
        svd_h0_diff.append(_sliding_sum(st1s - st0s, w))
    for ep in h1:
        st1, _ = score_episode(lin, _episode_with(ep, "tilde", "orig"), window_size=w, use_tilde=True)
        st0, _ = score_episode(lin, _episode_with(ep, "tilde", "zero"), window_size=w, use_tilde=True)
        lin_h1_diff.append(_sliding_sum(st1 - st0, w))
        st1s, _ = score_subspace_episode(ssvd, _episode_with(ep, "tilde", "orig"), window_size=w, use_tilde=True, y_mode="y7")
        st0s, _ = score_subspace_episode(ssvd, _episode_with(ep, "tilde", "zero"), window_size=w, use_tilde=True, y_mode="y7")
        svd_h1_diff.append(_sliding_sum(st1s - st0s, w))

    lin_pre = [float(np.max(s[pre_lo:pre_hi])) for s in lin_h0_diff]
    svd_pre = [float(np.max(s[pre_lo:pre_hi])) for s in svd_h0_diff]
    lin_th = float(np.quantile(np.asarray(lin_pre), q))
    svd_th = float(np.quantile(np.asarray(svd_pre), q))
    lin_diff_eval = _eval_binary(lin_pre, lin_h1_diff, lin_th, post_lo, sim.dt)
    svd_diff_eval = _eval_binary(svd_pre, svd_h1_diff, svd_th, post_lo, sim.dt)

    print("[audit] WCR=0 sanity check...", flush=True)
    sim0 = IEEE39Config(**asdict(sim))
    sim0.watermark_sigma2 = 0.0
    train0 = build_dataset(sim0, h0_attack, n_train, "h0", start_seed=0)
    val0 = build_dataset(sim0, h0_attack, n_val, "h0", start_seed=10000)
    cal0 = build_dataset(sim0, h0_attack, n_calib, "h0", start_seed=20000)
    h00 = build_dataset(sim0, h0_attack, n_eval, "h0", start_seed=30000)
    h10 = build_dataset(sim0, attack, n_eval, "h1", start_seed=40000)

    lin0 = fit_linear_glr(train0 + val0, reg=1e-5, use_tilde=False)
    lin0_th = calibrate_maxpre_threshold(lin0, cal0, q=q, pre_range=(pre_lo, pre_hi), window_size=w)
    lin0_h0 = [score_episode(lin0, ep, window_size=w, use_tilde=False)[1] for ep in h00]
    lin0_h1 = [score_episode(lin0, ep, window_size=w, use_tilde=True)[1] for ep in h10]
    lin0_eval = _eval_binary([float(np.max(s[8 + sim0.warmup_steps : pre_hi])) for s in lin0_h0], lin0_h1, lin0_th, post_lo, sim0.dt)

    ssvd0 = fit_subspace_svd(
        train0 + val0,
        window_length=l,
        rank_mode="input_dim",
        energy_keep=0.99,
        r_fixed=None,
        use_tilde=False,
        y_mode="y7",
    )
    ssvd0_th = calibrate_subspace_threshold(
        ssvd0, cal0, q=q, pre_range=(pre_lo, pre_hi), window_size=w, use_tilde=False, y_mode="y7"
    )
    ssvd0_h0 = [score_subspace_episode(ssvd0, ep, window_size=w, use_tilde=False, y_mode="y7")[1] for ep in h00]
    ssvd0_h1 = [score_subspace_episode(ssvd0, ep, window_size=w, use_tilde=True, y_mode="y7")[1] for ep in h10]
    ssvd0_eval = _eval_binary([float(np.max(s[pre_lo:pre_hi])) for s in ssvd0_h0], ssvd0_h1, ssvd0_th, post_lo, sim0.dt)

    payload = {
        "setup": {
            "sim": asdict(sim),
            "attack": asdict(attack),
            "window_length": l,
            "window_size": w,
            "threshold_q": q,
            "counts": {"n_train": n_train, "n_val": n_val, "n_calib": n_calib, "n_eval": n_eval},
        },
        "decomposition": {"linear_glr": lin_decomp, "subspace_svd": svd_decomp},
        "y_suppressed_eval": {
            "linear_glr_diff": {**lin_diff_eval, "threshold": lin_th},
            "subspace_svd_diff": {**svd_diff_eval, "threshold": svd_th},
        },
        "wcr0_check": {
            "linear_glr": {**lin0_eval, "threshold": lin0_th},
            "subspace_svd": {**ssvd0_eval, "threshold": ssvd0_th, "rank": int(ssvd0.rank)},
        },
    }
    _save_json(out_path, _to_json(payload))
    print(f"[audit] saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()

