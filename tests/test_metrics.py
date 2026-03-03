import unittest

import numpy as np

from src.config import AttackConfig, SimConfig
from src.data import build_dataset
from src.models import fit_linear_glr, fit_subspace_svd, score_episode, score_subspace_episode


class TestMetrics(unittest.TestCase):
    def test_linear_glr_scores(self):
        sim = SimConfig(horizon_sec=20.0)
        h0 = build_dataset(sim, AttackConfig(mode="none"), n_episodes=5, scenario="h0")
        model = fit_linear_glr(h0, reg=1e-6, use_tilde=False)
        stat, s = score_episode(model, h0[0], window_size=5, use_tilde=False)
        self.assertEqual(stat.shape, s.shape)
        self.assertEqual(stat.ndim, 1)
        self.assertTrue(np.all(np.isfinite(stat)))

    def test_subspace_svd_scores(self):
        sim = SimConfig(horizon_sec=20.0)
        h0 = build_dataset(sim, AttackConfig(mode="none"), n_episodes=5, scenario="h0")
        model = fit_subspace_svd(h0, window_length=6, rank_mode="input_dim", use_tilde=False)
        stat, s = score_subspace_episode(model, h0[0], window_size=5, use_tilde=False)
        self.assertEqual(stat.shape, s.shape)
        self.assertEqual(stat.ndim, 1)
        self.assertTrue(np.all(np.isfinite(stat)))


if __name__ == "__main__":
    unittest.main()

