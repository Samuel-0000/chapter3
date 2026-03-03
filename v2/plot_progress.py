from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def _load(path: Path):
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def plot_wmk_raise(base: Path, fig_dir: Path) -> Path | None:
    p = base / "wmk_raise_scan_e44.json"
    if not p.exists():
        return None
    d = _load(p)
    rows = d.get("summary", [])
    if not rows:
        return None
    rows = sorted(rows, key=lambda x: float(x["sigma2"]))
    x = np.asarray([float(r["sigma2"]) for r in rows], dtype=float)
    y_te = np.asarray([float(r["mean_te_dr"]) for r in rows], dtype=float)
    y_lin = np.asarray([float(r["mean_lin_dr"]) for r in rows], dtype=float)
    y_svd = np.asarray([float(r["mean_svd_dr"]) for r in rows], dtype=float)

    plt.figure(figsize=(7.2, 4.2))
    plt.plot(x, y_te, "o-", label="TE-KLN DR", linewidth=2)
    plt.plot(x, y_lin, "s--", label="Retrain Linear DR", linewidth=1.8)
    plt.plot(x, y_svd, "d--", label="Retrain SVD DR", linewidth=1.8)
    plt.xlabel("Watermark Variance (sigma^2)")
    plt.ylabel("Mean Detection Rate")
    plt.title("Watermark Strength Scan (e44)")
    plt.grid(alpha=0.3)
    plt.legend()
    out = fig_dir / "fig_wmk_raise_scan_e44.png"
    plt.tight_layout()
    plt.savefig(out, dpi=170)
    plt.close()
    return out


def plot_gate_seed_lifts(base: Path, fig_dir: Path) -> list[Path]:
    outs: list[Path] = []
    files = [
        base / "gate_seed_stability_v2_e44_summary.json",
        base / "gate_seed_stability_v2_e44_wmk0010_summary.json",
    ]
    for fp in files:
        if not fp.exists():
            continue
        d = _load(fp)
        rows = d.get("summary", {}).get("pairs", d.get("rows", []))
        if not rows:
            continue
        seeds = []
        te = []
        lin = []
        svd = []
        for r in rows:
            if "seed" not in r:
                continue
            seeds.append(str(r["seed"]))
            te.append(float(r.get("te_lift", 0.0)))
            lin.append(float(r.get("retrain_linear_lift", 0.0)))
            svd.append(float(r.get("retrain_svd_lift", 0.0)))
        if not seeds:
            continue
        x = np.arange(len(seeds))
        w = 0.25
        plt.figure(figsize=(7.4, 4.2))
        plt.bar(x - w, te, width=w, label="TE lift")
        plt.bar(x, lin, width=w, label="Linear lift")
        plt.bar(x + w, svd, width=w, label="SVD lift")
        plt.xticks(x, seeds)
        plt.xlabel("Seed")
        plt.ylabel("Lift (DR_wmk - DR_wcr0)")
        plt.title(fp.stem.replace("_", " "))
        plt.grid(axis="y", alpha=0.3)
        plt.legend()
        out = fig_dir / f"{fp.stem}.png"
        plt.tight_layout()
        plt.savefig(out, dpi=170)
        plt.close()
        outs.append(out)
    return outs


def plot_search_advantage(base: Path, fig_dir: Path) -> Path | None:
    p = base / "ch2svd_search_state.json"
    if not p.exists():
        return None
    d = _load(p)
    rows = d.get("rows", [])
    if not rows:
        return None
    adv = np.asarray([float(r.get("advantage", 0.0)) for r in rows], dtype=float)
    te = np.asarray([float(r.get("wmk", {}).get("te_dr", 0.0)) for r in rows], dtype=float)
    svd = np.asarray([float(r.get("wmk", {}).get("svd_dr", 0.0)) for r in rows], dtype=float)
    ok = np.asarray([bool(r.get("wcr0_gate_ok", False) and r.get("wmk_pre_ok", False)) for r in rows])

    plt.figure(figsize=(7.2, 4.2))
    plt.scatter(te[~ok], adv[~ok], c="#b34d4d", s=36, label="Gate fail")
    plt.scatter(te[ok], adv[ok], c="#2a7f62", s=44, label="Gate pass")
    for i, r in enumerate(rows):
        if ok[i] and adv[i] >= 0:
            plt.annotate(
                f"{r.get('encoder')},eta={r.get('eta')},sc={r.get('scale')}",
                (te[i], adv[i]),
                fontsize=7,
                alpha=0.8,
            )
    plt.axhline(0.0, color="gray", linewidth=1, alpha=0.7)
    plt.xlabel("WMK TE Detection Rate")
    plt.ylabel("Advantage = TE_lift - SVD_lift")
    plt.title("Search Space: TE Advantage over Chapter2 SVD")
    plt.grid(alpha=0.3)
    plt.legend()
    out = fig_dir / "fig_ch2svd_search_advantage.png"
    plt.tight_layout()
    plt.savefig(out, dpi=170)
    plt.close()
    return out


def main() -> None:
    base = Path("v2/results")
    fig_dir = base / "figures"
    _ensure_dir(fig_dir)

    generated: list[Path] = []
    p = plot_wmk_raise(base, fig_dir)
    if p is not None:
        generated.append(p)
    generated.extend(plot_gate_seed_lifts(base, fig_dir))
    p = plot_search_advantage(base, fig_dir)
    if p is not None:
        generated.append(p)

    index = {"generated": [str(p) for p in generated]}
    out = fig_dir / "index.json"
    out.write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"generated {len(generated)} figures -> {fig_dir}")


if __name__ == "__main__":
    main()

