from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.config import AttackConfig, SimConfig
from src.data.feature_adapter import y8_to_y7_compatible
from src.sim import LFC4LinearPlant, LFC4NonlinearPlant, NoAttack, build_attack, build_controller
from src.sim.controllers import LQRKFController
from src.sim.lfc4_linear import state_to_y7, y7_to_y8


@dataclass(slots=True)
class Episode:
    x: np.ndarray
    y8: np.ndarray
    y7: np.ndarray
    u: np.ndarray
    u_nom: np.ndarray
    e: np.ndarray
    y_tilde: np.ndarray
    meta: dict


def _build_load_sampler(cfg: SimConfig, rng: np.random.Generator) -> Callable[[int], np.ndarray]:
    if cfg.load_type == "sine":
        phase = np.linspace(0.0, np.pi / 2.0, cfg.n_area)
        freq = 0.1

        def sine_load(k: int) -> np.ndarray:
            t = k * cfg.dt
            return cfg.load_base + 0.2 * np.sin(2.0 * np.pi * freq * t + phase)

        return sine_load

    levels = np.array(cfg.load_step_levels, dtype=float)
    amps = rng.choice(levels, size=cfg.n_area)
    signs = rng.choice(np.array([-1.0, 1.0]), size=cfg.n_area)
    amp = amps * signs
    switch1 = cfg.warmup_steps
    switch2 = max(cfg.warmup_steps + 50, int(0.6 * cfg.n_steps))

    def mixed_step_load(k: int) -> np.ndarray:
        if k < switch1:
            return np.full(cfg.n_area, cfg.load_base, dtype=float)
        if k < switch2:
            return np.full(cfg.n_area, cfg.load_base, dtype=float) + amp
        return np.full(cfg.n_area, cfg.load_base, dtype=float) + 0.5 * amp

    return mixed_step_load


def generate_episode(sim_cfg: SimConfig, attack_cfg: AttackConfig, scenario: str = "h0") -> Episode:
    rng = np.random.default_rng(sim_cfg.seed)
    plant = (
        LFC4NonlinearPlant(sim_cfg)
        if (sim_cfg.enable_db or sim_cfg.enable_grc or sim_cfg.enable_nonlinear_tie)
        else LFC4LinearPlant(sim_cfg)
    )
    plant.reset()
    controller = build_controller(sim_cfg)
    if hasattr(controller, "reset"):
        controller.reset()
    attack = build_attack(attack_cfg, sim_cfg.dt) if scenario.lower() == "h1" else NoAttack()
    attack.reset()

    load = _build_load_sampler(sim_cfg, rng)
    t = sim_cfg.n_steps
    x = np.zeros((t, sim_cfg.state_dim), dtype=float)
    y8 = np.zeros((t, 8), dtype=float)
    y7 = np.zeros((t, 7), dtype=float)
    y_tilde = np.zeros((t, 8), dtype=float)
    u = np.zeros((t, sim_cfg.control_dim), dtype=float)
    u_nom_store = np.zeros((t, sim_cfg.control_dim), dtype=float)
    e = np.zeros((t, sim_cfg.control_dim), dtype=float)

    for k in range(t):
        y7_true = state_to_y7(plant.x)
        y7_true = y7_true + rng.normal(0.0, sim_cfg.meas_noise_std, size=7)
        y8_true = y7_to_y8(y7_true)
        y8_meas = attack.apply(k, y8_true)

        if isinstance(controller, LQRKFController):
            u_nom = controller.step(y8_to_y7_compatible(y8_meas, check_consistency=False))
        else:
            u_nom = controller.step(y8_meas)
        wmk = rng.normal(0.0, np.sqrt(sim_cfg.watermark_sigma2), size=sim_cfg.control_dim)
        u_applied = np.clip(u_nom + wmk, -sim_cfg.control_clip, sim_cfg.control_clip)
        e_eff = u_applied - u_nom
        step_result = plant.step(u_applied, load(k))
        plant.x = plant.x + rng.normal(0.0, sim_cfg.process_noise_std, size=sim_cfg.state_dim)

        x[k] = step_result.x
        y8[k] = y8_true
        y7[k] = y7_true
        y_tilde[k] = y8_meas
        u[k] = u_applied
        u_nom_store[k] = u_nom
        e[k] = e_eff

    return Episode(
        x=x,
        y8=y8,
        y7=y7,
        u=u,
        u_nom=u_nom_store,
        e=e,
        y_tilde=y_tilde,
        meta={
            "scenario": scenario.lower(),
            "seed": sim_cfg.seed,
            "dt": sim_cfg.dt,
            "attack_mode": attack_cfg.mode if scenario.lower() == "h1" else "none",
            "sat_ratio": float(np.mean(np.any(np.isclose(np.abs(u), sim_cfg.control_clip, atol=1e-8), axis=1))),
        },
    )

