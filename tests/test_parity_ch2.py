import unittest

import numpy as np

from src.config import SimConfig
from src.data.feature_adapter import y8_to_y7_compatible
from src.sim.lfc4_linear import tie_net_from_links


class TestParityChapter2(unittest.TestCase):
    def test_default_param_parity(self):
        cfg = SimConfig()
        self.assertAlmostEqual(cfg.dt, 0.1)
        self.assertEqual(tuple(cfg.tie_base), (0.07, 0.07, 0.07))
        self.assertEqual(cfg.n_area, 4)

    def test_tie_mapping_rule(self):
        p12, p23, p34 = 0.1, -0.2, 0.05
        pnet = tie_net_from_links(p12, p23, p34)
        y8 = np.array([0.0, pnet[0], 0.0, pnet[1], 0.0, pnet[2], 0.0, pnet[3]])
        y7 = y8_to_y7_compatible(y8)
        self.assertAlmostEqual(y7[4], p12)
        self.assertAlmostEqual(y7[5], p23)
        self.assertAlmostEqual(y7[6], p34)


if __name__ == "__main__":
    unittest.main()

