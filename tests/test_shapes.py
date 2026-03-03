import unittest

from src.config import AttackConfig, SimConfig
from src.data import build_window_dataset, generate_episode


class TestShapes(unittest.TestCase):
    def test_episode_shapes(self):
        sim = SimConfig(horizon_sec=10.0)
        atk = AttackConfig(mode="none")
        ep = generate_episode(sim, atk, scenario="h0")
        self.assertEqual(ep.x.shape[1], 15)
        self.assertEqual(ep.y8.shape[1], 8)
        self.assertEqual(ep.y7.shape[1], 7)
        self.assertEqual(ep.u.shape[1], 4)
        self.assertEqual(ep.u_nom.shape[1], 4)
        self.assertEqual(ep.e.shape[1], 4)
        self.assertEqual(ep.y_tilde.shape[1], 8)

    def test_window_dataset_shapes(self):
        sim = SimConfig(horizon_sec=20.0)
        atk = AttackConfig(mode="none")
        ep = generate_episode(sim, atk, scenario="h0")
        ds = build_window_dataset([ep], l=5, pred_steps=3)
        self.assertEqual(ds.y_window.shape[-2:], (6, 8))
        self.assertEqual(ds.e_window.shape[-2:], (6, 4))
        self.assertEqual(ds.e_future.shape[-2:], (3, 4))


if __name__ == "__main__":
    unittest.main()

