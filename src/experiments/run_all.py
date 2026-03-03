from __future__ import annotations

import argparse
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

from src.config import load_experiment_config
from src.experiments.common import run_experiment, save_result


def _to_jsonable(obj: Any):
    if is_dataclass(obj):
        return _to_jsonable(asdict(obj))
    if isinstance(obj, dict):
        return {k: _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    try:
        import numpy as np

        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, np.generic):
            return obj.item()
    except Exception:
        pass
    return obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Run all E1-E7 experiments.")
    parser.add_argument("--base", default=None)
    parser.add_argument("--exp", default=None)
    parser.add_argument("--model", default=None)
    parser.add_argument("--attack", default=None)
    parser.add_argument("--out", default="outputs")
    parser.add_argument("--profile", choices=["full", "smoke"], default="full")
    args = parser.parse_args()

    base_path = args.base or ("src/config/base_smoke.yaml" if args.profile == "smoke" else "src/config/base.yaml")
    exp_path = args.exp or ("src/config/exp_smoke.yaml" if args.profile == "smoke" else "src/config/exp_e1_e7.yaml")
    model_path = args.model or ("src/config/model_smoke.yaml" if args.profile == "smoke" else "src/config/model_te_kln.yaml")
    attack_path = args.attack or ("src/config/attack_smoke.yaml" if args.profile == "smoke" else "src/config/attack.yaml")
    out_path = args.out
    if out_path == "outputs" and args.profile == "smoke":
        out_path = "outputs_smoke"

    cfg = load_experiment_config(base_path, exp_path, model_path, attack_path)
    out_dir = Path(out_path)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {}
    for exp_id in ["e1", "e2", "e3", "e4", "e5", "e6", "e7"]:
        result = run_experiment(exp_id, cfg)
        save_result(result, out_dir)
        summary[exp_id] = _to_jsonable(result)
        print(f"[{exp_id}] done")
    with (out_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved summary to {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()

