from __future__ import annotations

from pathlib import Path

import numpy as np

from src.experiments.common import ExperimentResult


def plot_e3_slope(result: ExperimentResult, out_dir: str | Path) -> Path:
    if "wcr" not in result.details or "delta_stat" not in result.details:
        raise ValueError("E3 result missing wcr/delta_stat details")
    try:
        import matplotlib.pyplot as plt
    except ModuleNotFoundError as exc:  # pragma: no cover
        raise RuntimeError("matplotlib is required for plotting") from exc
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    w = np.asarray(result.details["wcr"], dtype=float)
    d = np.asarray(result.details["delta_stat"], dtype=float)
    fit = result.slope_fit * w
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(w, d, label="Measured", s=36)
    ax.plot(w, fit, label=f"Fit slope={result.slope_fit:.3g}")
    ax.set_xlabel("WCR")
    ax.set_ylabel("Delta E[stat]")
    ax.grid(True, alpha=0.3)
    ax.legend()
    path = out_dir / "e3_slope.png"
    fig.tight_layout()
    fig.savefig(path, dpi=180)
    plt.close(fig)
    return path

