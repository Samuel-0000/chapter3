from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main() -> None:
    parser = argparse.ArgumentParser(description="Search covert WCR=0 settings for v2 IEEE39.")
    parser.add_argument("--out-dir", default="v2/results")
    parser.add_argument("--stop-on-pass", action="store_true")
    parser.add_argument("--max-h1-prealarm-rate", type=float, default=0.05)
    parser.add_argument("--covert-max-dr-far-gap", type=float, default=0.05)
    parser.add_argument("--n-train", type=int, default=12)
    parser.add_argument("--n-val", type=int, default=4)
    parser.add_argument("--n-calib", type=int, default=24)
    parser.add_argument("--n-eval", type=int, default=24)
    parser.add_argument("--epochs-stage1", type=int, default=2)
    parser.add_argument("--epochs-stage2", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    candidates: list[dict[str, Any]] = [
        {
            "name": "full_cyclic_lock40_offset_noise2e4",
            "attack_mode": "full_replay",
            "replay_index_mode": "cyclic",
            "replay_ref_policy": "latest",
            "replay_align_mode": "offset",
            "replay_blend_sec": 1.0,
            "replay_drift_clip": 0.002,
            "replay_smooth_penalty": 0.0,
            "replay_adapt_eta": 0.0,
            "load_type": "sine",
            "load_sine_amp": 0.08,
            "load_sine_freq_hz": 1.0 / 40.0,
            "record_sec": 40.0,
            "process_noise_std": 2e-4,
            "meas_noise_std": 2e-4,
        },
        {
            "name": "full_nearest_offset_eta1_rec40_noise2e4",
            "attack_mode": "full_replay",
            "replay_index_mode": "nearest",
            "replay_ref_policy": "best_match",
            "replay_align_mode": "offset",
            "replay_blend_sec": 1.0,
            "replay_drift_clip": 0.002,
            "replay_smooth_penalty": 0.1,
            "replay_adapt_eta": 1.0,
            "load_type": "sine",
            "load_sine_amp": 0.10,
            "load_sine_freq_hz": 0.04,
            "record_sec": 40.0,
            "process_noise_std": 2e-4,
            "meas_noise_std": 2e-4,
        },
        {
            "name": "full_nearest_offset_eta1_rec60_noise2e4",
            "attack_mode": "full_replay",
            "replay_index_mode": "nearest",
            "replay_ref_policy": "best_match",
            "replay_align_mode": "offset",
            "replay_blend_sec": 1.2,
            "replay_drift_clip": 0.002,
            "replay_smooth_penalty": 0.1,
            "replay_adapt_eta": 1.0,
            "load_type": "sine",
            "load_sine_amp": 0.10,
            "load_sine_freq_hz": 0.04,
            "record_sec": 60.0,
            "process_noise_std": 2e-4,
            "meas_noise_std": 2e-4,
        },
        {
            "name": "full_nearest_offset_eta05_rec40_noise1e5",
            "attack_mode": "full_replay",
            "replay_index_mode": "nearest",
            "replay_ref_policy": "best_match",
            "replay_align_mode": "offset",
            "replay_blend_sec": 1.0,
            "replay_drift_clip": 0.002,
            "replay_smooth_penalty": 0.08,
            "replay_adapt_eta": 0.5,
            "load_type": "sine",
            "load_sine_amp": 0.08,
            "load_sine_freq_hz": 0.04,
            "record_sec": 40.0,
            "process_noise_std": 1e-5,
            "meas_noise_std": 1e-5,
        },
        {
            "name": "full_nearest_offsetdrift_eta05_rec25_noise2e4",
            "attack_mode": "full_replay",
            "replay_index_mode": "nearest",
            "replay_ref_policy": "best_match",
            "replay_align_mode": "offset_drift",
            "replay_blend_sec": 0.8,
            "replay_drift_clip": 0.002,
            "replay_smooth_penalty": 0.05,
            "replay_adapt_eta": 0.5,
            "load_type": "sine",
            "load_sine_amp": 0.10,
            "load_sine_freq_hz": 0.04,
            "record_sec": 25.0,
            "process_noise_std": 2e-4,
            "meas_noise_std": 2e-4,
        },
        {
            "name": "full_nearest_offset_eta1_rec40_noise5e5",
            "attack_mode": "full_replay",
            "replay_index_mode": "nearest",
            "replay_ref_policy": "best_match",
            "replay_align_mode": "offset",
            "replay_blend_sec": 1.0,
            "replay_drift_clip": 0.002,
            "replay_smooth_penalty": 0.1,
            "replay_adapt_eta": 1.0,
            "load_type": "sine",
            "load_sine_amp": 0.08,
            "load_sine_freq_hz": 0.04,
            "record_sec": 40.0,
            "process_noise_std": 5e-5,
            "meas_noise_std": 5e-5,
        },
    ]

    rows: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    for i, cand in enumerate(candidates, start=1):
        tag = f"covert_search_{i}_{cand['name']}"
        out_json = out_dir / f"ieee39_{tag}_results.json"
        cmd = [
            sys.executable,
            "-m",
            "v2.run_ieee39_smoke",
            "--out-dir",
            str(out_dir),
            "--tag",
            tag,
            "--watermark-sigma2",
            "0.0",
            "--threshold-q",
            "0.9995",
            "--attack-start-sec",
            "90.0",
            "--attack-sec",
            "40.0",
            "--record-sec",
            str(cand["record_sec"]),
            "--attack-mode",
            str(cand["attack_mode"]),
            "--replay-index-mode",
            str(cand["replay_index_mode"]),
            "--replay-ref-policy",
            str(cand["replay_ref_policy"]),
            "--replay-align-mode",
            str(cand["replay_align_mode"]),
            "--replay-blend-sec",
            str(cand["replay_blend_sec"]),
            "--replay-drift-clip",
            str(cand["replay_drift_clip"]),
            "--replay-smooth-penalty",
            str(cand["replay_smooth_penalty"]),
            "--replay-adapt-eta",
            str(cand["replay_adapt_eta"]),
            "--load-type",
            str(cand["load_type"]),
            "--load-sine-amp",
            str(cand["load_sine_amp"]),
            "--load-sine-freq-hz",
            str(cand["load_sine_freq_hz"]),
            "--process-noise-std",
            str(cand["process_noise_std"]),
            "--meas-noise-std",
            str(cand["meas_noise_std"]),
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
        ]
        print(f"[search] ({i}/{len(candidates)}) {cand['name']}", flush=True)
        proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
        if proc.returncode != 0:
            print(f"[search] run exit={proc.returncode}, stderr tail:", flush=True)
            print("\n".join(proc.stderr.strip().splitlines()[-4:]), flush=True)
        if not out_json.exists():
            rows.append(
                {
                    "name": cand["name"],
                    "tag": tag,
                    "ok": False,
                    "error": "missing output json",
                    "returncode": proc.returncode,
                }
            )
            continue
        res = _load_json(out_json)
        pre = res.get("pre_attack_check", {})
        cov = res.get("covert_check", {})
        ok = bool(pre.get("pass_all", False) and cov.get("pass_all", False))
        row = {
            "name": cand["name"],
            "tag": tag,
            "ok": ok,
            "pre_pass": bool(pre.get("pass_all", False)),
            "covert_pass": bool(cov.get("pass_all", False)),
            "max_prealarm": float(pre.get("max_used", 1.0)),
            "max_gap": float(cov.get("max_gap", 1e9)),
            "file": str(out_json),
        }
        rows.append(row)
        print(f"[search] pre_pass={row['pre_pass']} covert_pass={row['covert_pass']} max_prealarm={row['max_prealarm']:.4f} max_gap={row['max_gap']:.4f}", flush=True)
        if best is None or row["max_gap"] < best["max_gap"]:
            best = row
        if ok and args.stop_on_pass:
            break

    summary = {
        "target": {"max_h1_prealarm_rate": args.max_h1_prealarm_rate, "covert_max_dr_far_gap": args.covert_max_dr_far_gap},
        "rows": rows,
        "best_by_gap": best,
        "any_pass": any(r.get("ok", False) for r in rows),
    }
    sum_path = out_dir / "covert_wcr0_search_summary.json"
    with sum_path.open("w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"[search] summary -> {sum_path}", flush=True)


if __name__ == "__main__":
    main()

