from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from src.config import AttackConfig


class BaseAttack:
    def apply(self, k: int, y_true: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def reset(self) -> None:
        raise NotImplementedError


class NoAttack(BaseAttack):
    def __init__(self) -> None:
        self.history: list[np.ndarray] = []

    def reset(self) -> None:
        self.history.clear()

    def apply(self, k: int, y_true: np.ndarray) -> np.ndarray:
        self.history.append(np.asarray(y_true, dtype=float).copy())
        return np.asarray(y_true, dtype=float).copy()


@dataclass(slots=True)
class SensorReplayAttack(BaseAttack):
    cfg: AttackConfig
    dt: float
    history: list[np.ndarray] = field(init=False, repr=False)
    attack_start: int = field(init=False, repr=False)
    record_steps: int = field(init=False, repr=False)
    attack_steps: int = field(init=False, repr=False)
    attack_end: int = field(init=False, repr=False)
    ref_start: int | None = field(init=False, repr=False, default=None)
    ref_prev_idx: int | None = field(init=False, repr=False, default=None)
    align_offset: np.ndarray | None = field(init=False, repr=False, default=None)
    align_drift: np.ndarray | None = field(init=False, repr=False, default=None)

    def __post_init__(self) -> None:
        self.history: list[np.ndarray] = []
        self.attack_start = self.cfg.attack_start_step(self.dt)
        self.record_steps = self.cfg.record_steps(self.dt)
        self.attack_steps = self.cfg.attack_steps(self.dt)
        self.attack_end = self.attack_start + self.attack_steps
        self.ref_start: int | None = None
        self.ref_prev_idx: int | None = None
        self.align_offset = None
        self.align_drift = None

    def reset(self) -> None:
        self.history.clear()
        self.ref_start = None
        self.ref_prev_idx = None
        self.align_offset = None
        self.align_drift = None

    def _resolve_ref_start(self) -> int:
        if self.ref_start is not None:
            return self.ref_start
        if self.cfg.replay_ref_policy == "latest":
            self.ref_start = max(0, self.attack_start - self.record_steps)
        elif self.cfg.replay_ref_policy == "best_match":
            self.ref_start = self._pick_best_ref_start()
        else:
            self.ref_start = 0
        return self.ref_start

    def _pick_best_ref_start(self) -> int:
        # Match attack-start context to historical contexts from earlier replay cycles.
        lookback = min(self.cfg.replay_match_lookback_steps(self.dt), self.attack_start)
        if lookback < 2:
            return max(0, self.attack_start - self.record_steps)

        cur_lo = self.attack_start - lookback
        cur_hi = self.attack_start
        if cur_lo < 0 or cur_hi > len(self.history):
            return max(0, self.attack_start - self.record_steps)
        cur = np.stack(self.history[cur_lo:cur_hi], axis=0)

        max_cycles = max(1, int(self.cfg.replay_match_cycles))
        best_cost = float("inf")
        best_start = max(0, self.attack_start - self.record_steps)
        for cyc in range(1, max_cycles + 1):
            rs = self.attack_start - cyc * self.record_steps
            if rs < lookback:
                continue
            past = np.stack(self.history[rs - lookback : rs], axis=0)
            d = cur - past
            cost = float(np.mean(d * d))
            if cost < best_cost:
                best_cost = cost
                best_start = int(rs)
        return best_start

    def _estimate_alignment(self, y_true: np.ndarray, ref_idx: int) -> tuple[np.ndarray, np.ndarray]:
        align_mode = str(self.cfg.replay_align_mode).lower()
        if align_mode == "none":
            z = np.zeros_like(y_true)
            return z, z

        replay0 = self.history[ref_idx]
        offset = y_true - replay0
        if align_mode == "offset":
            return offset, np.zeros_like(offset)

        # offset_drift: match first sample and first-order trend at attack entrance.
        drift = np.zeros_like(offset)
        if len(self.history) >= 2 and ref_idx >= 1:
            true_slope = self.history[-1] - self.history[-2]
            replay_slope = self.history[ref_idx] - self.history[ref_idx - 1]
            drift = true_slope - replay_slope
        clip = float(max(0.0, self.cfg.replay_drift_clip))
        if clip > 0.0:
            drift = np.clip(drift, -clip, clip)
        return offset, drift

    def _pick_replay_idx(self, y_true: np.ndarray, k: int) -> int | None:
        mode = str(self.cfg.replay_index_mode).lower()
        if mode != "nearest":
            start = self._resolve_ref_start()
            return start + ((k - self.attack_start) % self.record_steps)

        max_cycles = max(1, int(self.cfg.replay_match_cycles))
        lo = max(0, self.attack_start - max_cycles * self.record_steps)
        hi = min(self.attack_start, len(self.history))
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
            from src.data.feature_adapter import y8_to_y7_compatible

            y_ref = y8_to_y7_compatible(y_true, check_consistency=False)
        for idx in range(lo, hi):
            h = self.history[idx]
            if match_space == "y7":
                from src.data.feature_adapter import y8_to_y7_compatible

                h = y8_to_y7_compatible(h, check_consistency=False)
            d = y_ref - h
            cost = float(d @ d)
            if target is not None and smooth > 0.0:
                diff = float(idx - target)
                cost += smooth * diff * diff
            if cost < best_cost:
                best_cost = cost
                best_idx = idx
        return int(best_idx)

    def _aligned_replay(self, replay_raw: np.ndarray, y_true: np.ndarray, k: int) -> np.ndarray:
        if self.align_offset is None:
            return replay_raw
        eta = float(np.clip(self.cfg.replay_adapt_eta, 0.0, 1.0))
        if eta > 0.0:
            target = y_true - replay_raw
            self.align_offset = (1.0 - eta) * self.align_offset + eta * target
        dt_k = float(max(0, k - self.attack_start)) * self.dt
        replay_adj = replay_raw + self.align_offset
        if self.align_drift is not None:
            replay_adj = replay_adj + dt_k * self.align_drift

        blend_steps = self.cfg.replay_blend_steps(self.dt)
        if blend_steps > 0:
            age = k - self.attack_start
            if age < blend_steps:
                # alpha: 0 -> true-like (already matched by offset), 1 -> full replay adjustment.
                alpha = float((age + 1) / blend_steps)
                replay_adj = alpha * replay_adj + (1.0 - alpha) * (replay_raw + self.align_offset)
        return replay_adj

    def apply(self, k: int, y_true: np.ndarray) -> np.ndarray:
        y_true = np.asarray(y_true, dtype=float).copy()
        y_meas = y_true
        if self.cfg.mode == "sensor_replay" and self.attack_start <= k < self.attack_end:
            idx = self._pick_replay_idx(y_true=y_true, k=k)
            if idx is not None and 0 <= idx < len(self.history):
                replay_raw = self.history[idx].copy()
                if k == self.attack_start:
                    self.align_offset, self.align_drift = self._estimate_alignment(y_true=y_true, ref_idx=idx)
                y_meas = self._aligned_replay(replay_raw, y_true=y_true, k=k)
                self.ref_prev_idx = int(idx)
        self.history.append(y_true)
        return y_meas


def build_attack(cfg: AttackConfig, dt: float) -> BaseAttack:
    mode = cfg.mode.lower()
    if mode == "sensor_replay":
        return SensorReplayAttack(cfg=cfg, dt=dt)
    if mode in {"none", "no_attack"}:
        return NoAttack()
    if mode == "full_replay":
        raise NotImplementedError("full_replay interface reserved but not included in this phase")
    raise ValueError(f"Unsupported attack mode={cfg.mode}")

