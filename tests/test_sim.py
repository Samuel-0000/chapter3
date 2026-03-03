import unittest

import numpy as np

from src.config import SimConfig
from src.sim import LFC4LinearPlant, LFC4NonlinearPlant


class TestSim(unittest.TestCase):
    def test_linear_step_shape(self):
        cfg = SimConfig()
        plant = LFC4LinearPlant(cfg)
        out = plant.step(np.zeros(4), np.zeros(4))
        self.assertEqual(out.x.shape, (15,))
        self.assertEqual(out.y7.shape, (7,))
        self.assertEqual(out.y8.shape, (8,))

    def test_nonlinear_can_disable_to_linear_like(self):
        cfg = SimConfig(enable_db=False, enable_grc=False, enable_nonlinear_tie=False)
        p_lin = LFC4LinearPlant(cfg)
        p_non = LFC4NonlinearPlant(cfg)
        u = np.array([0.1, -0.2, 0.05, 0.0])
        d = np.array([0.01, 0.02, -0.01, 0.03])
        o1 = p_lin.step(u, d)
        o2 = p_non.step(u, d)
        self.assertTrue(np.allclose(o1.x, o2.x, atol=1e-9))


if __name__ == "__main__":
    unittest.main()

