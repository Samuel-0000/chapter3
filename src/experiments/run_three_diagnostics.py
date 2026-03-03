from __future__ import annotations

import argparse
import json
from copy import deepcopy
from dataclasses import asdict, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from src.config import AttackConfig, load_experiment_config
from src.data import build_dataset
from src.experiments.common import run_experiment
from src.models import fit_linear_glr


def _to_jsonable(obj: Any):
    if is_dataclass(obj):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return obj.item()
    return obj


def _none_attack_cfg() -> AttackConfig:
    return AttackConfig(mode="none", attack_start_sec=80.0, record_sec=20.0, attack_sec=40.0)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(_to_jsonable(payload), f, ensure_ascii=False, indent=2)
    tmp.replace(path)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _progress(done: int, total: int, label: str) -> None:
    width = 24
    ratio = 0.0 if total <= 0 else done / total
    filled = int(round(width * ratio))
    bar = "#" * filled + "-" * (width - filled)
    print(f"[{bar}] {done}/{total} ({ratio*100:5.1f}%) {label}", flush=True)


def _prepare_cfg(base_cfg, domain: str, q: float, n_calib: int, n_eval: int):
    cfg = deepcopy(base_cfg)
    cfg.e2_baseline_train_domain = domain
    cfg.detect.threshold_quantile = q
    cfg.n_calib_episodes = int(n_calib)
    cfg.n_eval_h0_episodes = int(n_eval)
    cfg.n_eval_h1_episodes = int(n_eval)
    cfg.train.num_workers = 0
    return cfg


def _run_threshold_audit_case(base_cfg, domain: str, q: float, n_calib: int, n_eval: int) -> dict[str, Any]:
    cfg = _prepare_cfg(base_cfg, domain=domain, q=q, n_calib=n_calib, n_eval=n_eval)
    res = run_experiment("e2", cfg)
    d = res.details
    return {
        "domain": domain,
        "q": q,
        "n_calib": n_calib,
        "n_eval": n_eval,
        "te_kln": d["te_kln"],
        "linear_glr": d["linear_glr"],
        "subspace_svd": d["subspace_svd"],
    }


def _linear_residual_decomposition(base_cfg) -> dict[str, Any]:
    cfg = _prepare_cfg(base_cfg, domain="retrain", q=0.9995, n_calib=120, n_eval=60)
    sim = cfg.sim
    attack_h1 = AttackConfig(**asdict(cfg.attack))
    attack_step = cfg.attack.attack_start_step(sim.dt)

    train_eps = build_dataset(sim, _none_attack_cfg(), cfg.n_train_episodes, "h0", start_seed=0)
    val_eps = build_dataset(sim, _none_attack_cfg(), cfg.n_val_episodes, "h0", start_seed=10000)
    model = fit_linear_glr(train_eps + val_eps, reg=1e-5, use_tilde=False)

    h0_eps = build_dataset(sim, _none_attack_cfg(), cfg.n_eval_h0_episodes, "h0", start_seed=30000)
    h1_eps = build_dataset(sim, attack_h1, cfg.n_eval_h1_episodes, "h1", start_seed=40000)

    def decompose_episode(ep, use_tilde: bool) -> dict[str, float]:
        y = ep.y_tilde if use_tilde else ep.y8
        e = ep.e
        s_inv = model.sigma_inv
        stat_u = np.zeros(y.shape[0], dtype=float)
        stat_v = np.zeros(y.shape[0], dtype=float)
        cross = np.zeros(y.shape[0], dtype=float)
        full = np.zeros(y.shape[0], dtype=float)
        for k in range(1, y.shape[0]):
            u = y[k] - model.a @ y[k - 1]
            v = model.b @ e[k - 1]
            stat_u[k] = float(u.T @ s_inv @ u)
            stat_v[k] = float(v.T @ s_inv @ v)
            cross[k] = float(-2.0 * u.T @ s_inv @ v)
            r = u - v
            full[k] = float(r.T @ s_inv @ r)
        lo = attack_step
        return {
            "full": float(np.mean(full[lo:])),
            "u_only": float(np.mean(stat_u[lo:])),
            "wmk_only": float(np.mean(stat_v[lo:])),
            "cross": float(np.mean(cross[lo:])),
        }

    h0_rows = [decompose_episode(ep, use_tilde=False) for ep in h0_eps]
    h1_rows = [decompose_episode(ep, use_tilde=True) for ep in h1_eps]

    def mean_rows(rows: list[dict[str, float]]) -> dict[str, float]:
        return {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}

    h0_mean = mean_rows(h0_rows)
    h1_mean = mean_rows(h1_rows)
    eps = 1e-12
    return {
        "h0_post_mean": h0_mean,
        "h1_post_mean": h1_mean,
        "delta_h1_h0": {k: h1_mean[k] - h0_mean[k] for k in h1_mean},
        "h1_fraction_of_full": {
            "u_only_frac": h1_mean["u_only"] / max(h1_mean["full"], eps),
            "wmk_only_frac": h1_mean["wmk_only"] / max(h1_mean["full"], eps),
            "cross_frac": h1_mean["cross"] / max(h1_mean["full"], eps),
        },
    }


def _run_strong_nonlinear_case(base_cfg, domain: str, mode: str = "smoke") -> dict[str, Any]:
    cfg = _prepare_cfg(base_cfg, domain=domain, q=0.9995, n_calib=120 if mode == "smoke" else 160, n_eval=60 if mode == "smoke" else 80)
    sim = cfg.sim
    sim.db_hz = 0.12
    sim.grc_limit_step = 1.0e-4
    sim.nonlinear_tie_gain = 0.9
    sim.freq_cubic_damping = 20.0
    sim.tie_sine_scale = 0.05
    sim.enable_angle_sine_tie = True
    sim.angle_sine_gain = 0.05
    sim.enable_param_jump = True
    sim.param_jump_sec = 30.0 if mode == "smoke" else 60.0
    sim.param_jump_tp_scale = 0.65
    sim.param_jump_tt_scale = 1.5
    sim.param_jump_tg_scale = 1.8
    sim.param_jump_r_scale = 0.8
    sim.process_noise_std = max(sim.process_noise_std, 5e-4)
    sim.meas_noise_std = max(sim.meas_noise_std, 5e-4)
    res = run_experiment("e2", cfg)
    d = res.details
    return {
        "mode": mode,
        "domain": domain,
        "te_kln": d["te_kln"],
        "linear_glr": d["linear_glr"],
        "subspace_svd": d["subspace_svd"],
    }


def _build_steps() -> list[tuple[str, Callable[[], Any]]]:
    return []


def main() -> None:
    parser = argparse.ArgumentParser(description="Run three diagnostics with checkpoint/resume and progress bar.")
    parser.add_argument("--base", default="src/config/base_smoke.yaml")
    parser.add_argument("--exp", default="src/config/exp_smoke.yaml")
    parser.add_argument("--model", default="src/config/model_smoke.yaml")
    parser.add_argument("--attack", default="src/config/attack_smoke.yaml")
    parser.add_argument("--base_mid", default="src/config/base_mid.yaml")
    parser.add_argument("--exp_mid", default="src/config/exp_mid.yaml")
    parser.add_argument("--model_mid", default="src/config/model_mid.yaml")
    parser.add_argument("--attack_mid", default="src/config/attack_mid.yaml")
    parser.add_argument("--out", default="outputs_diagnostics")
    parser.add_argument("--state", default=None)
    args = parser.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state) if args.state else out_dir / "progress_state.json"
    results_path = out_dir / "results.json"

    smoke_cfg = load_experiment_config(args.base, args.exp, args.model, args.attack)
    mid_cfg = load_experiment_config(args.base_mid, args.exp_mid, args.model_mid, args.attack_mid)

    settings = [(0.999, 60), (0.9995, 120), (0.9999, 200)]
    domains = ["linear_ref", "retrain"]

    steps: list[tuple[str, Callable[[], Any]]] = []
    for domain in domains:
        for q, n_calib in settings:
            sid = f"task1.threshold_audit.{domain}.q{q}.n{n_calib}"
            steps.append((sid, lambda d=domain, qq=q, nc=n_calib: _run_threshold_audit_case(smoke_cfg, d, qq, nc, n_eval=60)))
    steps.append(("task2.residual_decomposition.retrain", lambda: _linear_residual_decomposition(smoke_cfg)))
    steps.append(("task3.strong_nonlinear.smoke.retrain", lambda: _run_strong_nonlinear_case(smoke_cfg, domain="retrain", mode="smoke")))
    steps.append(("task3.strong_nonlinear.smoke.linear_ref", lambda: _run_strong_nonlinear_case(smoke_cfg, domain="linear_ref", mode="smoke")))
    steps.append(("task3.strong_nonlinear.mid.retrain", lambda: _run_strong_nonlinear_case(mid_cfg, domain="retrain", mode="mid")))

    state = _load_json(state_path)
    state.setdefault("started_at", datetime.now().isoformat(timespec="seconds"))
    state.setdefault("completed", [])
    state.setdefault("results", {})
    state["total_steps"] = len(steps)

    completed = set(state["completed"])
    _save_json(state_path, state)
    _progress(len(completed), len(steps), "resume state loaded")

    for sid, fn in steps:
        if sid in completed:
            _progress(len(completed), len(steps), f"skip {sid}")
            continue
        _progress(len(completed), len(steps), f"running {sid}")
        try:
            result = fn()
        except Exception as exc:
            state["last_error"] = {"step": sid, "type": type(exc).__name__, "message": str(exc)}
            _save_json(state_path, state)
            raise
        state["results"][sid] = _to_jsonable(result)
        state["completed"].append(sid)
        completed.add(sid)
        state["last_error"] = None
        _save_json(state_path, state)
        _save_json(results_path, state["results"])
        _progress(len(completed), len(steps), f"done {sid}")

    summary = {
        "finished_at": datetime.now().isoformat(timespec="seconds"),
        "total_steps": len(steps),
        "completed_steps": len(completed),
        "state_file": str(state_path),
        "results_file": str(results_path),
    }
    _save_json(out_dir / "summary.json", summary)
    print("Diagnostics complete.", flush=True)


if __name__ == "__main__":
    main()

