from __future__ import annotations

from pathlib import Path

from src.experiments.common import ExperimentResult


def export_markdown(results: list[ExperimentResult], out_path: str | Path) -> Path:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Experiment Summary",
        "",
        "| Exp | rho | T_det | DR | FAR | delta_hat | c_a8 | slope_fit | slope_theory |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in results:
        lines.append(
            f"| {r.exp_id} | {r.rho:.6g} | {r.t_det:.6g} | {r.dr:.6g} | {r.far:.6g} | "
            f"{r.delta_hat:.6g} | {r.c_a8:.6g} | {r.slope_fit:.6g} | {r.slope_theory:.6g} |"
        )
    out_path.write_text("\n".join(lines), encoding="utf-8")
    return out_path

