from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from src.config import AttackConfig
from src.data.feature_adapter import y8_to_y7_compatible
from src.data.episode_generator import Episode
from src.sim.attack import NoAttack, build_attack


def _deadband(v: float, width_hz: float) -> float:
    h = 0.5 * float(width_hz)
    if abs(v) <= h:
        return 0.0
    return float(np.sign(v) * (abs(v) - h))


def _ieee39_gen_coupling() -> np.ndarray:
    # 10-machine reduced susceptance graph (IEEE39-inspired topology).
    n = 10
    b = np.zeros((n, n), dtype=float)
    edges = [
        (0, 1, 8.0),
        (0, 2, 6.0),
        (1, 2, 7.0),
        (1, 3, 4.0),
        (2, 4, 4.0),
        (3, 4, 7.0),
        (3, 5, 6.0),
        (4, 6, 5.0),
        (5, 6, 7.0),
        (5, 7, 4.0),
        (6, 8, 6.0),
        (7, 8, 5.0),
        (7, 9, 4.0),
        (8, 9, 8.0),
        (2, 7, 3.0),
        (4, 9, 3.0),
    ]
    for i, j, w in edges:
        b[i, j] = float(w)
        b[j, i] = float(w)
    return b


@dataclass(slots=True)
class IEEE39Config:
    n_gen: int = 10
    n_area: int = 4
    dt: float = 0.1
    horizon_sec: float = 160.0
    warmup_steps: int = 40
    seed: int = 3901
    m: tuple[float, ...] = (8.0, 7.5, 8.5, 9.0, 8.2, 8.8, 7.9, 8.6, 8.1, 8.4)
    d: tuple[float, ...] = (1.2, 1.1, 1.2, 1.3, 1.2, 1.25, 1.1, 1.2, 1.15, 1.2)
    tt: tuple[float, ...] = (0.50, 0.45, 0.52, 0.56, 0.50, 0.54, 0.48, 0.53, 0.49, 0.51)
    tg: tuple[float, ...] = (0.18, 0.16, 0.20, 0.22, 0.18, 0.21, 0.17, 0.20, 0.17, 0.19)
    r: tuple[float, ...] = (2.4, 2.5, 2.4, 2.3, 2.4, 2.3, 2.5, 2.4, 2.4, 2.4)
    beta: float = 20.0
    pi_kp: float = 0.8
    pi_ki: float = 0.12
    anti_windup_limit: float = 1.4
    control_clip: float = 3.5
    valve_clip: float = 3.0
    watermark_sigma2: float = 1e-3
    watermark_mode: str = "gaussian"  # "gaussian" | "switching"
    watermark_sigma2_alt: float = 0.0
    watermark_switch_period_steps: int = 50
    process_noise_std: float = 2e-4
    meas_noise_std: float = 2e-4
    deadband_hz: float = 0.05
    grc_limit_step: float = 4e-4
    enable_sine_tie: bool = True
    enable_deadband: bool = True
    enable_grc: bool = True
    enable_gov_sat: bool = True
    load_type: str = "multi_step"  # "multi_step" | "sine"
    load_base: float = 0.0
    load_step_levels: tuple[float, ...] = (0.08, 0.12, 0.16)
    load_sine_amp: float = 0.10
    load_sine_freq_hz: float = 0.04
    load_sine_h2_ratio: float = 0.35

    @property
    def n_steps(self) -> int:
        return int(round(self.horizon_sec / self.dt))


AREAS: tuple[tuple[int, ...], ...] = ((0, 1, 2), (3, 4, 5), (6, 7), (8, 9))
GEN_TO_AREA = np.asarray([0, 0, 0, 1, 1, 1, 2, 2, 3, 3], dtype=int)


def _area_participation() -> np.ndarray:
    w = np.zeros(10, dtype=float)
    for a, gset in enumerate(AREAS):
        k = float(len(gset))
        for g in gset:
            w[g] = 1.0 / k
    return w


def _build_load_sampler(cfg: IEEE39Config, rng: np.random.Generator):
    if str(cfg.load_type).lower() == "sine":
        phase = np.asarray([0.0, 0.7, 1.6, 2.3], dtype=float)
        amp = float(max(0.0, cfg.load_sine_amp))
        freq = float(max(1e-6, cfg.load_sine_freq_hz))
        h2 = float(max(0.0, cfg.load_sine_h2_ratio))

        def sample(k: int) -> np.ndarray:
            if k < cfg.warmup_steps:
                d_area = np.full(cfg.n_area, cfg.load_base, dtype=float)
            else:
                t = (k - cfg.warmup_steps) * cfg.dt
                s1 = np.sin(2.0 * np.pi * freq * t + phase)
                s2 = np.sin(4.0 * np.pi * freq * t + 0.5 * phase)
                d_area = np.full(cfg.n_area, cfg.load_base, dtype=float) + amp * (s1 + h2 * s2)
            d_gen = np.zeros(cfg.n_gen, dtype=float)
            for a, gset in enumerate(AREAS):
                share = d_area[a] / max(1.0, float(len(gset)))
                for g in gset:
                    d_gen[g] = share
            return d_gen

        return sample

    levels = np.asarray(cfg.load_step_levels, dtype=float)
    amps = rng.choice(levels, size=cfg.n_area)
    signs = rng.choice(np.asarray([-1.0, 1.0], dtype=float), size=cfg.n_area)
    area_amp = amps * signs
    s0 = cfg.warmup_steps
    s1 = max(s0 + 100, int(0.5 * cfg.n_steps))
    s2 = max(s1 + 80, int(0.8 * cfg.n_steps))
    area_amp2 = 0.5 * area_amp

    def sample(k: int) -> np.ndarray:
        if k < s0:
            d_area = np.full(cfg.n_area, cfg.load_base, dtype=float)
        elif k < s1:
            d_area = np.full(cfg.n_area, cfg.load_base, dtype=float) + area_amp
        elif k < s2:
            d_area = np.full(cfg.n_area, cfg.load_base, dtype=float) + area_amp2
        else:
            d_area = np.full(cfg.n_area, cfg.load_base, dtype=float)
        d_gen = np.zeros(cfg.n_gen, dtype=float)
        for a, gset in enumerate(AREAS):
            share = d_area[a] / max(1.0, float(len(gset)))
            for g in gset:
                d_gen[g] = share
        return d_gen

    return sample


def _power_terms(delta: np.ndarray, bmat: np.ndarray, use_sine: bool) -> tuple[np.ndarray, np.ndarray]:
    diff = delta[:, None] - delta[None, :]
    if use_sine:
        pij = bmat * np.sin(diff)
    else:
        pij = bmat * diff
    pe = np.sum(pij, axis=1)
    return pe, pij


def _area_obs(omega: np.ndarray, pij: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    freq = np.zeros(4, dtype=float)
    pnet = np.zeros(4, dtype=float)
    xfer = np.zeros((4, 4), dtype=float)
    for a, ga in enumerate(AREAS):
        idx_a = np.asarray(ga, dtype=int)
        freq[a] = float(np.mean(omega[idx_a]))
        for b in range(4):
            if a == b:
                continue
            idx_b = np.asarray(AREAS[b], dtype=int)
            xfer[a, b] = float(np.sum(pij[np.ix_(idx_a, idx_b)]))
        pnet[a] = float(np.sum(xfer[a]))
    return freq, pnet


def _y7_links_from_xfer(xfer: np.ndarray) -> np.ndarray:
    tie12 = float(xfer[0, 1])
    tie23 = float(xfer[1, 2])
    tie34 = float(xfer[2, 3])
    return np.asarray([tie12, tie23, tie34], dtype=float)


class PIACE:
    def __init__(self, cfg: IEEE39Config):
        self.cfg = cfg
        self.integral = np.zeros(cfg.n_area, dtype=float)

    def reset(self) -> None:
        self.integral[:] = 0.0

    def step(self, y8: np.ndarray) -> np.ndarray:
        freq = np.asarray([y8[0], y8[2], y8[4], y8[6]], dtype=float)
        tie = np.asarray([y8[1], y8[3], y8[5], y8[7]], dtype=float)
        ace = self.cfg.beta * freq + tie
        self.integral = np.clip(
            self.integral + ace * self.cfg.dt,
            -self.cfg.anti_windup_limit,
            self.cfg.anti_windup_limit,
        )
        return -(self.cfg.pi_kp * ace + self.cfg.pi_ki * self.integral)


class FullReplayAttack:
    def __init__(self, cfg: AttackConfig, dt: float):
        self.cfg = cfg
        self.dt = float(dt)
        self.attack_start = cfg.attack_start_step(self.dt)
        self.record_steps = cfg.record_steps(self.dt)
        self.attack_steps = cfg.attack_steps(self.dt)
        self.attack_end = self.attack_start + self.attack_steps
        self.history_y: list[np.ndarray] = []
        self.history_u: list[np.ndarray] = []
        self.ref_start: int | None = None
        self.ref_prev_idx: int | None = None
        self.align_offset: np.ndarray | None = None
        self.align_drift: np.ndarray | None = None

    def reset(self) -> None:
        self.history_y.clear()
        self.history_u.clear()
        self.ref_start = None
        self.ref_prev_idx = None
        self.align_offset = None
        self.align_drift = None

    def _pick_best_ref_start(self) -> int:
        lookback = min(self.cfg.replay_match_lookback_steps(self.dt), self.attack_start)
        if lookback < 2:
            return max(0, self.attack_start - self.record_steps)
        cur_lo = self.attack_start - lookback
        cur_hi = self.attack_start
        if cur_lo < 0 or cur_hi > len(self.history_y):
            return max(0, self.attack_start - self.record_steps)
        cur = np.stack(self.history_y[cur_lo:cur_hi], axis=0)
        max_cycles = max(1, int(self.cfg.replay_match_cycles))
        best_cost = float("inf")
        best_start = max(0, self.attack_start - self.record_steps)
        for cyc in range(1, max_cycles + 1):
            rs = self.attack_start - cyc * self.record_steps
            if rs < lookback:
                continue
            past = np.stack(self.history_y[rs - lookback : rs], axis=0)
            d = cur - past
            cost = float(np.mean(d * d))
            if cost < best_cost:
                best_cost = cost
                best_start = int(rs)
        return best_start

    def _resolve_ref_start(self) -> int:
        if self.ref_start is not None:
            return self.ref_start
        if str(self.cfg.replay_ref_policy).lower() == "best_match":
            self.ref_start = self._pick_best_ref_start()
        elif str(self.cfg.replay_ref_policy).lower() == "latest":
            self.ref_start = max(0, self.attack_start - self.record_steps)
        else:
            self.ref_start = 0
        return self.ref_start

    def _pick_nearest_idx(self, y_true: np.ndarray) -> int | None:
        max_cycles = max(1, int(self.cfg.replay_match_cycles))
        lo = max(0, self.attack_start - max_cycles * self.record_steps)
        hi = min(self.attack_start, len(self.history_y))
        if hi - lo <= 0:
            return None

        smooth = float(max(0.0, self.cfg.replay_smooth_penalty))
        target = None
        if self.ref_prev_idx is not None:
            target = self.ref_prev_idx + 1

        best_idx = lo
        best_cost = float("inf")
        match_space = str(getattr(self.cfg, "replay_match_space", "y8")).lower()
        y_ref = y_true
        if match_space == "y7":
            y_ref = y8_to_y7_compatible(y_true, check_consistency=False)
        for idx in range(lo, hi):
            h = self.history_y[idx]
            if match_space == "y7":
                h = y8_to_y7_compatible(h, check_consistency=False)
            d = y_ref - h
            cost = float(d @ d)
            if target is not None and smooth > 0.0:
                dd = float(idx - target)
                cost += smooth * dd * dd
            if cost < best_cost:
                best_cost = cost
                best_idx = idx
        return int(best_idx)

    def _estimate_alignment(self, y_true: np.ndarray, ref_idx: int) -> tuple[np.ndarray, np.ndarray]:
        align_mode = str(self.cfg.replay_align_mode).lower()
        if align_mode == "none":
            z = np.zeros_like(y_true)
            return z, z

        replay0 = self.history_y[ref_idx]
        offset = y_true - replay0
        if align_mode == "offset":
            return offset, np.zeros_like(offset)

        # offset_drift: match first sample and first-order trend at attack entrance.
        drift = np.zeros_like(offset)
        if len(self.history_y) >= 2 and ref_idx >= 1:
            true_slope = self.history_y[-1] - self.history_y[-2]
            replay_slope = self.history_y[ref_idx] - self.history_y[ref_idx - 1]
            drift = true_slope - replay_slope
        clip = float(max(0.0, self.cfg.replay_drift_clip))
        if clip > 0.0:
            drift = np.clip(drift, -clip, clip)
        return offset, drift

    def _aligned_replay(self, replay_raw: np.ndarray, y_true: np.ndarray, k: int) -> np.ndarray:
        if self.align_offset is None:
            return replay_raw
        eta = float(np.clip(self.cfg.replay_adapt_eta, 0.0, 1.0))
        if eta > 0.0:
            target = y_true - replay_raw
            self.align_offset = (1.0 - eta) * self.align_offset + eta * target
        age = float(max(0, k - self.attack_start)) * self.dt
        replay_adj = replay_raw + self.align_offset
        if self.align_drift is not None:
            replay_adj = replay_adj + age * self.align_drift

        blend_steps = self.cfg.replay_blend_steps(self.dt)
        if blend_steps > 0:
            life = k - self.attack_start
            if life < blend_steps:
                alpha = float((life + 1) / blend_steps)
                replay_adj = alpha * replay_adj + (1.0 - alpha) * y_true
        return replay_adj

    def _blend_replay_u(self, replay_u: np.ndarray, u_cmd: np.ndarray, k: int) -> np.ndarray:
        blend_steps = self.cfg.replay_blend_steps(self.dt)
        if blend_steps <= 0:
            return replay_u
        life = k - self.attack_start
        if life >= blend_steps:
            return replay_u
        alpha = float((life + 1) / blend_steps)
        return alpha * replay_u + (1.0 - alpha) * u_cmd

    def replay_index(self, k: int, y_true: np.ndarray) -> int | None:
        if not (self.attack_start <= k < self.attack_end):
            return None
        if str(self.cfg.replay_index_mode).lower() == "nearest":
            idx = self._pick_nearest_idx(np.asarray(y_true, dtype=float))
        else:
            rs = self._resolve_ref_start()
            idx = rs + ((k - self.attack_start) % self.record_steps)
        if idx < 0 or idx >= len(self.history_y):
            return None
        self.ref_prev_idx = int(idx)
        return int(idx)

    def append(self, y_true: np.ndarray, u_applied: np.ndarray) -> None:
        self.history_y.append(np.asarray(y_true, dtype=float).copy())
        self.history_u.append(np.asarray(u_applied, dtype=float).copy())


def _dynamics(state: np.ndarray, u_area: np.ndarray, d_gen: np.ndarray, cfg: IEEE39Config, bmat: np.ndarray, part: np.ndarray) -> np.ndarray:
    n = cfg.n_gen
    delta = state[0:n]
    omega = state[n : 2 * n]
    pm = state[2 * n : 3 * n]
    pv = state[3 * n : 4 * n]
    u_gen = np.zeros(n, dtype=float)
    for g in range(n):
        a = int(GEN_TO_AREA[g])
        u_gen[g] = float(u_area[a] * part[g])

    pe, _ = _power_terms(delta, bmat, cfg.enable_sine_tie)
    d_delta = 2.0 * np.pi * omega
    d_omega = np.zeros(n, dtype=float)
    d_pm = np.zeros(n, dtype=float)
    d_pv = np.zeros(n, dtype=float)
    for i in range(n):
        w_eff = _deadband(omega[i], cfg.deadband_hz) if cfg.enable_deadband else omega[i]
        raw_dpm = (pv[i] - pm[i]) / cfg.tt[i]
        if cfg.enable_grc:
            dpm_step = np.clip(raw_dpm * cfg.dt, -cfg.grc_limit_step, cfg.grc_limit_step)
            d_pm[i] = dpm_step / cfg.dt
        else:
            d_pm[i] = raw_dpm
        d_pv[i] = (-pv[i] - (1.0 / cfg.r[i]) * w_eff + u_gen[i]) / cfg.tg[i]
        d_omega[i] = (pm[i] - pe[i] - cfg.d[i] * omega[i] - d_gen[i]) / cfg.m[i]

    return np.concatenate([d_delta, d_omega, d_pm, d_pv], axis=0)


def generate_episode(cfg: IEEE39Config, attack_cfg: AttackConfig, scenario: str = "h0") -> Episode:
    rng = np.random.default_rng(cfg.seed)
    n = cfg.n_gen
    t = cfg.n_steps
    bmat = _ieee39_gen_coupling()
    part = _area_participation()
    load_sampler = _build_load_sampler(cfg, rng)
    controller = PIACE(cfg)
    controller.reset()
    use_full = scenario.lower() == "h1" and str(attack_cfg.mode).lower() == "full_replay"
    full_attack = FullReplayAttack(attack_cfg, cfg.dt) if use_full else None
    if full_attack is not None:
        full_attack.reset()
        attack = None
    else:
        attack = build_attack(attack_cfg, cfg.dt) if scenario.lower() == "h1" else NoAttack()
        attack.reset()

    state = np.zeros(4 * n, dtype=float)
    x = np.zeros((t, 4 * n), dtype=float)
    y8 = np.zeros((t, 8), dtype=float)
    y7 = np.zeros((t, 7), dtype=float)
    y_tilde = np.zeros((t, 8), dtype=float)
    u = np.zeros((t, cfg.n_area), dtype=float)
    u_nom = np.zeros((t, cfg.n_area), dtype=float)
    e = np.zeros((t, cfg.n_area), dtype=float)

    for k in range(t):
        delta = state[0:n]
        omega = state[n : 2 * n]
        _, pij = _power_terms(delta, bmat, cfg.enable_sine_tie)
        freq, pnet = _area_obs(omega, pij)
        xfer = np.zeros((4, 4), dtype=float)
        for a, ga in enumerate(AREAS):
            ia = np.asarray(ga, dtype=int)
            for b, gb in enumerate(AREAS):
                if a == b:
                    continue
                ib = np.asarray(gb, dtype=int)
                xfer[a, b] = float(np.sum(pij[np.ix_(ia, ib)]))
        freq_m = freq + rng.normal(0.0, cfg.meas_noise_std, size=4)
        pnet_m = pnet + rng.normal(0.0, cfg.meas_noise_std, size=4)
        y8_true = np.asarray(
            [freq_m[0], pnet_m[0], freq_m[1], pnet_m[1], freq_m[2], pnet_m[2], freq_m[3], pnet_m[3]],
            dtype=float,
        )
        # Force y7 to be derived from y8 for strict feature consistency.
        y7_true = y8_to_y7_compatible(y8_true, check_consistency=False)
        replay_idx = full_attack.replay_index(k, y8_true) if full_attack is not None else None
        if replay_idx is not None:
            replay_raw = full_attack.history_y[replay_idx].copy()
            if k == full_attack.attack_start:
                full_attack.align_offset, full_attack.align_drift = full_attack._estimate_alignment(y_true=y8_true, ref_idx=replay_idx)
            y_meas = full_attack._aligned_replay(replay_raw, y8_true, k)
        else:
            y_meas = attack.apply(k, y8_true) if attack is not None else y8_true

        u_nom_k = controller.step(y_meas)
        # Watermark signal is generated by controller side regardless of actuator spoofing.
        sigma2 = float(cfg.watermark_sigma2)
        if str(cfg.watermark_mode).lower() == "switching":
            per = max(1, int(cfg.watermark_switch_period_steps))
            phase = (k // per) % 2
            sigma2 = float(cfg.watermark_sigma2 if phase == 0 else cfg.watermark_sigma2_alt)
        wmk = rng.normal(0.0, np.sqrt(max(0.0, sigma2)), size=cfg.n_area)
        u_cmd = np.clip(u_nom_k + wmk, -cfg.control_clip, cfg.control_clip)
        e_k = u_cmd - u_nom_k
        if replay_idx is not None and full_attack is not None and replay_idx < len(full_attack.history_u):
            # Strong covert replay: attacker overrides plant-side actuator with replayed old command.
            u_replay = full_attack.history_u[replay_idx].copy()
            u_replay = np.clip(u_replay, -cfg.control_clip, cfg.control_clip)
            u_k = full_attack._blend_replay_u(u_replay, u_cmd, k)
            u_k = np.clip(u_k, -cfg.control_clip, cfg.control_clip)
        else:
            u_k = u_cmd

        d = load_sampler(k)
        dt = cfg.dt
        k1 = _dynamics(state, u_k, d, cfg, bmat, part)
        k2 = _dynamics(state + 0.5 * dt * k1, u_k, d, cfg, bmat, part)
        k3 = _dynamics(state + 0.5 * dt * k2, u_k, d, cfg, bmat, part)
        k4 = _dynamics(state + dt * k3, u_k, d, cfg, bmat, part)
        state = state + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        state = np.nan_to_num(state, nan=0.0, posinf=200.0, neginf=-200.0)
        if cfg.enable_gov_sat:
            state[3 * n : 4 * n] = np.clip(state[3 * n : 4 * n], -cfg.valve_clip, cfg.valve_clip)
        state[n : 2 * n] = np.clip(state[n : 2 * n], -2.0, 2.0)
        state[0:n] = np.clip(state[0:n], -np.pi, np.pi)
        state = state + rng.normal(0.0, cfg.process_noise_std, size=4 * n)

        x[k] = state
        y8[k] = y8_true
        y7[k] = y7_true
        y_tilde[k] = y_meas
        u_nom[k] = u_nom_k
        u[k] = u_k
        e[k] = e_k
        if full_attack is not None:
            full_attack.append(y8_true, u_k)

    return Episode(
        x=x,
        y8=y8,
        y7=y7,
        u=u,
        u_nom=u_nom,
        e=e,
        y_tilde=y_tilde,
        meta={
            "scenario": scenario.lower(),
            "seed": cfg.seed,
            "dt": cfg.dt,
            "model": "ieee39_reduced_swing10",
            "attack_mode": attack_cfg.mode if scenario.lower() == "h1" else "none",
            "sat_ratio": float(np.mean(np.any(np.isclose(np.abs(u), cfg.control_clip, atol=1e-8), axis=1))),
        },
    )


def build_dataset(
    sim_cfg: IEEE39Config,
    attack_cfg: AttackConfig,
    n_episodes: int,
    scenario: str,
    start_seed: int = 0,
) -> list[Episode]:
    out: list[Episode] = []
    for i in range(int(n_episodes)):
        cfg_i = IEEE39Config(**asdict(sim_cfg))
        cfg_i.seed = int(sim_cfg.seed + start_seed + i)
        out.append(generate_episode(cfg_i, attack_cfg, scenario=scenario))
    return out


def make_linear_reference(cfg: IEEE39Config) -> IEEE39Config:
    c = IEEE39Config(**asdict(cfg))
    c.enable_sine_tie = False
    c.enable_deadband = False
    c.enable_grc = False
    c.enable_gov_sat = False
    c.meas_noise_std = min(c.meas_noise_std, 1e-4)
    c.process_noise_std = min(c.process_noise_std, 1e-4)
    return c
