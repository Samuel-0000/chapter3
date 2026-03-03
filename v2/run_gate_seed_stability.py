from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def _parse_seeds(text: str) -> list[int]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if not parts:
        raise ValueError("seeds cannot be empty")
    return [int(p) for p in parts]


def _metrics_from_result(result: dict[str, Any]) -> dict[str, Any]:
    te = result["te_kln"]
    retrain = result["baselines"]["retrain"]
    return {
        "pre_pass": bool(result["pre_attack_check"]["pass_all"]),
        "covert_pass": bool(result["covert_check"]["pass_all"]),
        "covert_gap": float(result["covert_check"]["max_gap"]),
        "te_far": float(te["far"]),
        "te_dr": float(te["dr"]),
        "te_pre_alarm": float(te["h1_pre_alarm_rate"]),
        "retrain_linear_far": float(retrain["linear_glr"]["far"]),
        "retrain_linear_dr": float(retrain["linear_glr"]["dr"]),
        "retrain_svd_far": float(retrain["subspace_svd"]["far"]),
        "retrain_svd_dr": float(retrain["subspace_svd"]["dr"]),
    }


def _build_cmd(args: argparse.Namespace, *, seed: int, sigma2: float, tag: str, strict_covert: bool) -> list[str]:
    cmd = [
        sys.executable,
        "-m",
        "v2.run_ieee39_smoke",
        "--out-dir",
        str(args.out_dir),
        "--tag",
        tag,
        "--seed",
        str(seed),
        "--watermark-sigma2",
        str(sigma2),
        "--threshold-q",
        str(args.threshold_q),
        "--attack-start-sec",
        str(args.attack_start_sec),
        "--attack-sec",
        str(args.attack_sec),
        "--record-sec",
        str(args.record_sec),
        "--attack-mode",
        "sensor_replay",
        "--replay-index-mode",
        "nearest",
        "--replay-ref-policy",
        "best_match",
        "--replay-align-mode",
        "offset",
        "--replay-blend-sec",
        str(args.replay_blend_sec),
        "--replay-drift-clip",
        str(args.replay_drift_clip),
        "--replay-smooth-penalty",
        str(args.replay_smooth_penalty),
        "--replay-adapt-eta",
        str(args.replay_adapt_eta),
        "--load-type",
        "sine",
        "--load-sine-amp",
        str(args.load_sine_amp),
        "--load-sine-freq-hz",
        str(args.load_sine_freq_hz),
        "--process-noise-std",
        str(args.process_noise_std),
        "--meas-noise-std",
        str(args.meas_noise_std),
        "--n-train",
        str(args.n_train),
        "--n-val",
        str(args.n_val),
        "--n-calib",
        str(args.n_calib),
        "--n-eval",
        str(args.n_eval),
        "--epochs-stage1",
        str(args.epochs_stage1),
        "--epochs-stage2",
        str(args.epochs_stage2),
        "--max-h1-prealarm-rate",
        str(args.max_h1_prealarm_rate),
        "--covert-max-dr-far-gap",
        str(args.covert_max_dr_far_gap),
        "--gate-scope",
        "retrain_only",
        "--strict-h1-precheck",
    ]
    if strict_covert:
        cmd.append("--strict-covert-check")
    return cmd


def _compute_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_seed: dict[int, dict[str, dict[str, Any]]] = {}
    for r in rows:
        by_seed.setdefault(int(r["seed"]), {})[str(r["scenario"])] = r

    pair_rows: list[dict[str, Any]] = []
    for seed, d in sorted(by_seed.items()):
        if "wcr0" not in d or "wmk" not in d:
            continue
        a = d["wcr0"]["metrics"]
        b = d["wmk"]["metrics"]
        pair_rows.append(
            {
                "seed": int(seed),
                "wcr0_gate_ok": bool(a["pre_pass"] and a["covert_pass"]),
                "wmk_pre_ok": bool(b["pre_pass"]),
                "te_lift": float(b["te_dr"] - a["te_dr"]),
                "retrain_linear_lift": float(b["retrain_linear_dr"] - a["retrain_linear_dr"]),
                "retrain_svd_lift": float(b["retrain_svd_dr"] - a["retrain_svd_dr"]),
                "wcr0": a,
                "wmk": b,
            }
        )

    def _avg(key: str) -> float:
        if not pair_rows:
            return float("nan")
        return float(sum(float(r[key]) for r in pair_rows) / len(pair_rows))

    return {
        "n_pairs": len(pair_rows),
        "wcr0_gate_pass_all_seeds": bool(pair_rows and all(bool(r["wcr0_gate_ok"]) for r in pair_rows)),
        "wmk_pre_pass_all_seeds": bool(pair_rows and all(bool(r["wmk_pre_ok"]) for r in pair_rows)),
        "mean_te_lift": _avg("te_lift"),
        "mean_retrain_linear_lift": _avg("retrain_linear_lift"),
        "mean_retrain_svd_lift": _avg("retrain_svd_lift"),
        "pairs": pair_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate + seed stability check for chapter3 v2 IEEE39.")
    parser.add_argument("--out-dir", default="v2/results")
    parser.add_argument("--tag-prefix", default="gate_seed_stability")
    parser.add_argument("--state-file", default="")
    parser.add_argument("--seeds", default="3901,3902,3903")
    parser.add_argument("--wmk-sigma2", type=float, default=0.001)
    parser.add_argument("--threshold-q", type=float, default=0.9995)
    parser.add_argument("--attack-start-sec", type=float, default=90.0)
    parser.add_argument("--attack-sec", type=float, default=40.0)
    parser.add_argument("--record-sec", type=float, default=25.0)
    parser.add_argument("--replay-blend-sec", type=float, default=0.6)
    parser.add_argument("--replay-drift-clip", type=float, default=0.002)
    parser.add_argument("--replay-smooth-penalty", type=float, default=5.0)
    parser.add_argument("--replay-adapt-eta", type=float, default=0.7)
    parser.add_argument("--load-sine-amp", type=float, default=0.10)
    parser.add_argument("--load-sine-freq-hz", type=float, default=0.04)
    parser.add_argument("--process-noise-std", type=float, default=2e-4)
    parser.add_argument("--meas-noise-std", type=float, default=2e-4)
    parser.add_argument("--n-train", type=int, default=12)
    parser.add_argument("--n-val", type=int, default=4)
    parser.add_argument("--n-calib", type=int, default=24)
    parser.add_argument("--n-eval", type=int, default=24)
    parser.add_argument("--epochs-stage1", type=int, default=2)
    parser.add_argument("--epochs-stage2", type=int, default=2)
    parser.add_argument("--max-h1-prealarm-rate", type=float, default=0.05)
    parser.add_argument("--covert-max-dr-far-gap", type=float, default=0.05)
    parser.add_argument("--force-rerun", action="store_true")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_path = Path(args.state_file) if args.state_file else out_dir / f"{args.tag_prefix}_state.json"
    summary_path = out_dir / f"{args.tag_prefix}_summary.json"

    seeds = _parse_seeds(args.seeds)
    tasks: list[dict[str, Any]] = []
    for seed in seeds:
        tasks.append({"seed": int(seed), "scenario": "wcr0", "sigma2": 0.0, "strict_covert": True})
        tasks.append({"seed": int(seed), "scenario": "wmk", "sigma2": float(args.wmk_sigma2), "strict_covert": False})

    state: dict[str, Any] = {"rows": []}
    if state_path.exists():
        state = _load_json(state_path)
        if "rows" not in state or not isinstance(state["rows"], list):
            state = {"rows": []}
    done = {(int(r["seed"]), str(r["scenario"])) for r in state["rows"] if r.get("status") == "ok"}

    durations = [float(r.get("duration_sec", 0.0)) for r in state["rows"] if r.get("status") == "ok"]
    started = time.time()
    total = len(tasks)
    done_count = len(done)

    for idx, t in enumerate(tasks, start=1):
        key = (int(t["seed"]), str(t["scenario"]))
        if key in done and not args.force_rerun:
            continue
        elapsed = time.time() - started
        avg = (sum(durations) / len(durations)) if durations else 0.0
        remain = max(0, total - done_count)
        eta = avg * remain
        print(
            f"[{idx}/{total}] seed={t['seed']} scenario={t['scenario']} "
            f"(elapsed={elapsed/60:.1f}m eta={eta/60:.1f}m)",
            flush=True,
        )
        tag = f"{args.tag_prefix}_seed{t['seed']}_{t['scenario']}"
        out_json = out_dir / f"ieee39_{tag}_results.json"
        cmd = _build_cmd(
            args,
            seed=int(t["seed"]),
            sigma2=float(t["sigma2"]),
            tag=tag,
            strict_covert=bool(t["strict_covert"]),
        )
        tic = time.time()
        proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        duration = float(time.time() - tic)
        row: dict[str, Any] = {
            "seed": int(t["seed"]),
            "scenario": str(t["scenario"]),
            "sigma2": float(t["sigma2"]),
            "strict_covert": bool(t["strict_covert"]),
            "tag": tag,
            "file": str(out_json),
            "duration_sec": duration,
            "returncode": int(proc.returncode),
            "status": "failed",
        }
        if out_json.exists():
            result = _load_json(out_json)
            row["metrics"] = _metrics_from_result(result)
        if proc.returncode == 0 and "metrics" in row:
            row["status"] = "ok"
            durations.append(duration)
            done_count += 1
        else:
            row["stderr_tail"] = "\n".join(proc.stderr.strip().splitlines()[-8:])

        state["rows"] = [r for r in state["rows"] if not (int(r["seed"]) == int(t["seed"]) and str(r["scenario"]) == str(t["scenario"]))]
        state["rows"].append(row)
        _save_json(state_path, state)

    rows_ok = [r for r in state["rows"] if r.get("status") == "ok"]
    summary = {
        "config": {
            "seeds": seeds,
            "wmk_sigma2": float(args.wmk_sigma2),
            "replay_adapt_eta": float(args.replay_adapt_eta),
            "replay_smooth_penalty": float(args.replay_smooth_penalty),
            "n_train": int(args.n_train),
            "n_val": int(args.n_val),
            "n_calib": int(args.n_calib),
            "n_eval": int(args.n_eval),
            "epochs_stage1": int(args.epochs_stage1),
            "epochs_stage2": int(args.epochs_stage2),
        },
        "rows_ok": rows_ok,
        "summary": _compute_summary(rows_ok),
        "state_file": str(state_path),
    }
    _save_json(summary_path, summary)
    s = summary["summary"]
    print(f"[done] summary -> {summary_path}", flush=True)
    print(
        "[done] wcr0_gate_pass_all_seeds="
        f"{s['wcr0_gate_pass_all_seeds']} "
        f"mean_te_lift={s['mean_te_lift']:.4f} "
        f"mean_retrain_linear_lift={s['mean_retrain_linear_lift']:.4f} "
        f"mean_retrain_svd_lift={s['mean_retrain_svd_lift']:.4f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

