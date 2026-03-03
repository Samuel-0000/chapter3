from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class SimConfig:
    n_area: int = 4
    dt: float = 0.1
    horizon_sec: float = 200.0
    warmup_steps: int = 100
    db_hz: float = 0.05
    grc_limit_step: float = 5e-4
    tie_topology: str = "chain"
    tie_base: tuple[float, float, float] = (0.07, 0.07, 0.07)
    nonlinear_tie_gain: float = 0.10
    controller_mode: str = "pi_ace"
    watermark_sigma2: float = 5e-4
    seed: int = 2028
    tp: float = 20.0
    kp_plant: float = 120.0
    tt: float = 0.3
    tg: float = 0.08
    r_droop: float = 2.4
    beta: float = 21.0
    pi_kp: float = 0.4
    pi_ki: float = 0.08
    anti_windup_limit: float = 0.5
    control_clip: float = 5.0
    process_noise_std: float = 1e-4
    meas_noise_std: float = 1e-4
    enable_db: bool = True
    enable_grc: bool = True
    enable_nonlinear_tie: bool = True
    # Stronger nonlinear stress options (off by default).
    freq_cubic_damping: float = 0.0
    tie_sine_scale: float = 0.0
    enable_angle_sine_tie: bool = False
    angle_sine_gain: float = 0.0
    enable_param_jump: bool = False
    param_jump_sec: float = 0.0
    param_jump_tp_scale: float = 1.0
    param_jump_tt_scale: float = 1.0
    param_jump_tg_scale: float = 1.0
    param_jump_r_scale: float = 1.0
    load_type: str = "mixed_step"
    load_base: float = 0.0
    load_step_levels: tuple[float, float, float] = (0.01, 0.03, 0.05)

    @property
    def n_steps(self) -> int:
        return int(round(self.horizon_sec / self.dt))

    @property
    def state_dim(self) -> int:
        return 15

    @property
    def y8_dim(self) -> int:
        return 8

    @property
    def control_dim(self) -> int:
        return self.n_area

    def param_jump_step(self) -> int:
        if not self.enable_param_jump:
            return 10**9
        return max(0, int(round(self.param_jump_sec / self.dt)))


@dataclass(slots=True)
class AttackConfig:
    mode: str = "sensor_replay"
    attack_start_sec: float = 80.0
    record_sec: float = 20.0
    attack_sec: float = 40.0
    replay_ref_policy: str = "latest"
    replay_index_mode: str = "cyclic"  # "cyclic" | "nearest"
    replay_match_space: str = "y8"  # "y8" | "y7"
    replay_match_lookback_sec: float = 6.0
    replay_match_cycles: int = 6
    replay_smooth_penalty: float = 0.0
    replay_align_mode: str = "offset_drift"  # "none" | "offset" | "offset_drift"
    replay_blend_sec: float = 0.5
    replay_drift_clip: float = 0.02
    replay_adapt_eta: float = 0.0

    def attack_start_step(self, dt: float) -> int:
        return int(round(self.attack_start_sec / dt))

    def record_steps(self, dt: float) -> int:
        return max(1, int(round(self.record_sec / dt)))

    def attack_steps(self, dt: float) -> int:
        return max(1, int(round(self.attack_sec / dt)))

    def replay_match_lookback_steps(self, dt: float) -> int:
        return max(2, int(round(self.replay_match_lookback_sec / dt)))

    def replay_blend_steps(self, dt: float) -> int:
        return max(0, int(round(self.replay_blend_sec / dt)))


@dataclass(slots=True)
class ModelConfig:
    window_length: int = 30
    n_z: int = 64
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    ffn_ratio: int = 4
    dropout: float = 0.1
    pred_steps: int = 5
    subspace_rank_mode: str = "input_dim"
    subspace_energy_keep: float = 0.99
    subspace_r_fixed: int | None = None


@dataclass(slots=True)
class TrainConfig:
    batch_size: int = 128
    learning_rate: float = 1e-3
    epochs_stage1: int = 150
    epochs_stage2: int = 200
    warmup_epochs_stage2: int = 20
    alpha: float = 1.0
    beta: float = 2.0
    eta_stage1: float = 0.0
    eta_stage2: float = 0.5
    gamma_y_next: float = 0.5
    lambda_wmk_contrast: float = 0.0
    wmk_margin: float = 0.0
    ridge_rho: float = 1e-4
    grad_clip: float = 1.0
    device: str = "auto"
    seed: int = 2028
    num_workers: int = 4
    pin_memory: bool = True
    amp: bool = True
    tf32: bool = True
    log_every_epochs: int = 0


@dataclass(slots=True)
class DetectConfig:
    window_size: int = 10
    threshold_quantile: float = 0.9995
    lambda_threshold: float | None = None
    covariance_reg: float = 1e-6


@dataclass(slots=True)
class ExperimentConfig:
    sim: SimConfig = field(default_factory=SimConfig)
    attack: AttackConfig = field(default_factory=AttackConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    detect: DetectConfig = field(default_factory=DetectConfig)
    n_train_episodes: int = 150
    n_val_episodes: int = 30
    n_calib_episodes: int = 200
    n_eval_h0_episodes: int = 200
    n_eval_h1_episodes: int = 200
    wcr_scan: tuple[float, ...] = (0.001, 0.005, 0.01, 0.05, 0.1)
    l_scan: tuple[int, ...] = (5, 10, 20, 30, 50)
    e2_baseline_train_domain: str = "linear_ref"  # "linear_ref" | "retrain"
    results_dir: str = "outputs"


def load_yaml_dict(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    try:
        import yaml  # type: ignore
    except ModuleNotFoundError as exc:
        raise RuntimeError("PyYAML is required to read YAML configs. Install: pip install pyyaml") from exc
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Expected dict-like YAML at {path}, got {type(data).__name__}")
    return data


def _merge_dataclass(dc: Any, values: dict[str, Any]) -> Any:
    for key, value in values.items():
        if hasattr(dc, key):
            setattr(dc, key, value)
    return dc


def load_experiment_config(
    base_path: str | Path,
    experiment_path: str | Path | None = None,
    model_path: str | Path | None = None,
    attack_path: str | Path | None = None,
) -> ExperimentConfig:
    cfg = ExperimentConfig()
    for path in [base_path, experiment_path]:
        if path is None:
            continue
        values = load_yaml_dict(path)
        if "sim" in values:
            _merge_dataclass(cfg.sim, values["sim"])
        if "train" in values:
            _merge_dataclass(cfg.train, values["train"])
        if "detect" in values:
            _merge_dataclass(cfg.detect, values["detect"])
        if "experiment" in values:
            _merge_dataclass(cfg, values["experiment"])

    if model_path is not None:
        model_values = load_yaml_dict(model_path)
        section = model_values.get("model", model_values)
        _merge_dataclass(cfg.model, section)
    if attack_path is not None:
        attack_values = load_yaml_dict(attack_path)
        section = attack_values.get("attack", attack_values)
        _merge_dataclass(cfg.attack, section)
    return cfg

