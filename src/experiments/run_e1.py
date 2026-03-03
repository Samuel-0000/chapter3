from __future__ import annotations

import argparse
import json
from dataclasses import asdict

from src.config import load_experiment_config
from src.experiments.common import run_experiment, save_result


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="src/config/base.yaml")
    p.add_argument("--exp", default="src/config/exp_e1_e7.yaml")
    p.add_argument("--model", default="src/config/model_te_kln.yaml")
    p.add_argument("--attack", default="src/config/attack.yaml")
    p.add_argument("--out", default="outputs")
    args = p.parse_args()
    cfg = load_experiment_config(args.base, args.exp, args.model, args.attack)
    res = run_experiment("e1", cfg)
    save_result(res, args.out)
    print(json.dumps(asdict(res), ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()

