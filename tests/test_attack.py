import unittest

import numpy as np

from src.config import AttackConfig
from src.sim.attack import SensorReplayAttack


class TestAttack(unittest.TestCase):
    def test_sensor_replay_uses_history(self):
        cfg = AttackConfig(
            mode="sensor_replay",
            attack_start_sec=1.0,
            record_sec=1.0,
            attack_sec=2.0,
            replay_align_mode="none",
        )
        atk = SensorReplayAttack(cfg=cfg, dt=1.0)
        seq = []
        for k in range(6):
            y = np.array([k] * 8, dtype=float)
            seq.append(atk.apply(k, y))
        self.assertTrue(np.allclose(seq[0], np.zeros(8)))
        self.assertTrue(np.allclose(seq[1], np.zeros(8)))
        self.assertTrue(np.allclose(seq[2], np.zeros(8)))

    def test_best_match_reference_selection(self):
        cfg = AttackConfig(
            mode="sensor_replay",
            attack_start_sec=8.0,
            record_sec=2.0,
            attack_sec=2.0,
            replay_ref_policy="best_match",
            replay_match_lookback_sec=2.0,
            replay_match_cycles=4,
            replay_align_mode="none",
        )
        atk = SensorReplayAttack(cfg=cfg, dt=1.0)
        seq_vals = [0.0, 0.0, 5.0, 5.0, 1.0, 1.0, 10.0, 10.0, 20.0, 20.0]
        out = []
        for k, v in enumerate(seq_vals):
            y = np.array([v] * 8, dtype=float)
            out.append(atk.apply(k, y))

        # best_match should prefer ref_start=4 (window [5,5] closer to [10,10] than latest [1,1])
        self.assertTrue(np.allclose(out[8], np.array([1.0] * 8)))
        self.assertTrue(np.allclose(out[9], np.array([1.0] * 8)))

    def test_offset_drift_alignment_continuity(self):
        cfg = AttackConfig(
            mode="sensor_replay",
            attack_start_sec=4.0,
            record_sec=2.0,
            attack_sec=2.0,
            replay_ref_policy="latest",
            replay_align_mode="offset_drift",
            replay_blend_sec=0.0,
            replay_drift_clip=1.0,
        )
        atk = SensorReplayAttack(cfg=cfg, dt=1.0)
        vals = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
        out = []
        for k, v in enumerate(vals):
            y = np.array([v] * 8, dtype=float)
            out.append(atk.apply(k, y))
        # First attacked sample should be continuous (equal to current true sample).
        self.assertTrue(np.allclose(out[4], np.array([0.8] * 8), atol=1e-9))

    def test_nearest_index_mode_prefers_closest_history_sample(self):
        cfg = AttackConfig(
            mode="sensor_replay",
            attack_start_sec=5.0,
            record_sec=2.0,
            attack_sec=1.0,
            replay_index_mode="nearest",
            replay_match_cycles=4,
            replay_align_mode="none",
        )
        atk = SensorReplayAttack(cfg=cfg, dt=1.0)
        vals = [0.0, 1.0, 0.0, 1.0, 0.0, 0.2]
        out = []
        for k, v in enumerate(vals):
            out.append(atk.apply(k, np.array([v] * 8, dtype=float)))
        # At attack step k=5, history has [0,1,0,1,0]; nearest to 0.2 is 0.0.
        self.assertTrue(np.allclose(out[5], np.array([0.0] * 8)))


if __name__ == "__main__":
    unittest.main()

