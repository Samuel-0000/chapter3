from __future__ import annotations

import numpy as np

from src.sim.lfc4_linear import tie_net_from_links


def y7_to_y8(y7: np.ndarray) -> np.ndarray:
    y7 = np.asarray(y7, dtype=float).reshape(7)
    p12, p23, p34 = float(y7[4]), float(y7[5]), float(y7[6])
    pnet = tie_net_from_links(p12, p23, p34)
    return np.array([y7[0], pnet[0], y7[1], pnet[1], y7[2], pnet[2], y7[3], pnet[3]], dtype=float)


def y8_to_freq_tienet(y8: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y8 = np.asarray(y8, dtype=float).reshape(8)
    freq = np.array([y8[0], y8[2], y8[4], y8[6]], dtype=float)
    tie_net = np.array([y8[1], y8[3], y8[5], y8[7]], dtype=float)
    return freq, tie_net


def y8_to_y7_compatible(y8: np.ndarray, check_consistency: bool = True, atol: float = 1e-6) -> np.ndarray:
    y8 = np.asarray(y8, dtype=float).reshape(8)
    f = np.array([y8[0], y8[2], y8[4], y8[6]], dtype=float)
    p1, p2, p3, p4 = float(y8[1]), float(y8[3]), float(y8[5]), float(y8[7])
    if check_consistency and not np.isclose(p1 + p2 + p3 + p4, 0.0, atol=atol):
        raise ValueError("y8 tie-net values are inconsistent: expected sum(p_net)=0")
    p12 = p1
    p23 = p1 + p2
    p34 = p1 + p2 + p3
    return np.array([f[0], f[1], f[2], f[3], p12, p23, p34], dtype=float)

