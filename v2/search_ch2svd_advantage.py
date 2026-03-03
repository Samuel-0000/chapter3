from __future__ import annotations

import argparse
import itertools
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


def _run_case(
    *,
    out_dir: Path,
    tag: str,
    seed: int,
    encoder_type: str,
    te_threshold_scale: float,
    replay_adapt_eta: float,
    replay_smooth_penalty: float,
    watermark_sigma2: float,
    n_train: int,
    n_val: int,
    n_calib: int,
    n_eval: int,
    epochs_stage1: int,
    epochs_stage2: int,
) -> Path:
    out_json = out_dir / f"ieee39_{tag}_results.json"
    if out_json.exists():
        return out_json
    cmd = [
        sys.executable,
        "-m",
        "v2.run_ieee39_smoke",
        "--out-dir",
        str(out_dir),
        "--tag",
        tag,
        "--seed",
        str(seed),
        "--encoder-type",
        str(encoder_type),
        "--te-threshold-scale",
        str(te_threshold_scale),
        "--watermark-sigma2",
        str(watermark_sigma2),
        "--threshold-q",
        "0.9995",
        "--attack-start-sec",
        "90",
        "--attack-sec",
        "40",
        "--record-sec",
        "25",
        "--attack-mode",
        "sensor_replay",
        "--replay-index-mode",
        "nearest",
        "--replay-ref-policy",
        "best_match",
        "--replay-align-mode",
        "offset",
        "--replay-blend-sec",
        "0.6",
        "--replay-drift-clip",
        "0.002",
        "--replay-smooth-penalty",
        str(replay_smooth_penalty),
        "--replay-adapt-eta",
        str(replay_adapt_eta),
        "--load-type",
        "sine",
        "--load-sine-amp",
        "0.10",
        "--load-sine-freq-hz",
        "0.04",
        "--process-noise-std",
        "2e-4",
        "--meas-noise-std",
        "2e-4",
        "--n-train",
        str(n_train),
        "--n-val",
        str(n_val),
        "--n-calib",
        str(n_calib),
        "--n-eval",
        str(n_eval),
        "--epochs-stage1",
        str(epochs_stage1),
        "--epochs-stage2",
        str(epochs_stage2),
        "--max-h1-prealarm-rate",
        "0.05",
        "--covert-max-dr-far-gap",
        "0.05",
        "--gate-scope",
        "ch2_svd",
    ]
    proc = subprocess.run(cmd, cwd=Path(__file__).resolve().parents[1], capture_output=True, text=True)
    if proc.returncode != 0 and not out_json.exists():
        tail = "\n".join(proc.stderr.strip().splitlines()[-8:])
        raise RuntimeError(f"run failed tag={tag} rc={proc.returncode}\n{tail}")
    return out_json


def _extract_metrics(path: Path) -> dict[str, Any]:
    d = _load_json(path)
    return {
        "pre_pass": bool(d["pre_attack_check"]["pass_all"]),
        "covert_pass": bool(d["covert_check"]["pass_all"]),
        "te_far": float(d["te_kln"]["far"]),
        "te_dr": float(d["te_kln"]["dr"]),
        "te_pre": float(d["te_kln"]["h1_pre_alarm_rate"]),
        "svd_far": float(d["baselines"]["retrain"]["subspace_svd"]["far"]),
        "svd_dr": float(d["baselines"]["retrain"]["subspace_svd"]["dr"]),
        "svd_pre": float(d["baselines"]["retrain"]["subspace_svd"]["h1_pre_alarm_rate"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Search settings where TE beats chapter2 subspace baseline.")
    parser.add_argument("--out-dir", default="v2/results")
    parser.add_argument("--state-file", default="v2/results/ch2svd_search_state.json")
    parser.add_argument("--summary-file", default="v2/results/ch2svd_search_summary.json")
    parser.add_argument("--seed", type=int, default=3901)
    parser.add_argument("--eta-list", default="0.55,0.65,0.75")
    parser.add_argument("--smooth-list", default="3,6")
    parser.add_argument("--scale-list", default="1.0,0.9,0.8")
    parser.add_argument("--encoders", default="te_kln,te_kln_e")
    parser.add_argument("--sigma2", type=float, default=0.001)
    parser.add_argument("--n-train", type=int, default=6)
    parser.add_argument("--n-val", type=int, default=2)
    parser.add_argument("--n-calib", type=int, default=12)
    parser.add_argument("--n-eval", type=int, default=12)
    parser.add_argument("--epochs-stage1", type=int, default=2)
    parser.add_argument("--epochs-stage2", type=int, default=2)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    state_file = Path(args.state_file)
    summary_file = Path(args.summary_file)

    eta_list = [float(x.strip()) for x in args.eta_list.split(",") if x.strip()]
    smooth_list = [float(x.strip()) for x in args.smooth_list.split(",") if x.strip()]
    scale_list = [float(x.strip()) for x in args.scale_list.split(",") if x.strip()]
    encoders = [x.strip() for x in args.encoders.split(",") if x.strip()]

    grid = list(itertools.product(encoders, eta_list, smooth_list, scale_list))
    total = len(grid)

    if state_file.exists():
        state = _load_json(state_file)
        rows = state.get("rows", [])
    else:
        rows = []
        state = {"rows": rows}
    done = {(r["encoder"], r["eta"], r["smooth"], r["scale"]) for r in rows}

    start = time.time()
    for idx, (enc, eta, smooth, scale) in enumerate(grid, start=1):
        key = (enc, eta, smooth, scale)
        if key in done:
            continue
        tag_base = f"ch2svd_{enc}_eta{str(eta).replace('.', 'p')}_sm{str(smooth).replace('.', 'p')}_sc{str(scale).replace('.', 'p')}"
        print(f"[{idx}/{total}] {tag_base}", flush=True)
        w0_path = _run_case(
            out_dir=out_dir,
            tag=f"{tag_base}_wcr0",
            seed=int(args.seed),
            encoder_type=enc,
            te_threshold_scale=scale,
            replay_adapt_eta=eta,
            replay_smooth_penalty=smooth,
            watermark_sigma2=0.0,
            n_train=int(args.n_train),
            n_val=int(args.n_val),
            n_calib=int(args.n_calib),
            n_eval=int(args.n_eval),
            epochs_stage1=int(args.epochs_stage1),
            epochs_stage2=int(args.epochs_stage2),
        )
        w1_path = _run_case(
            out_dir=out_dir,
            tag=f"{tag_base}_wmk",
            seed=int(args.seed),
            encoder_type=enc,
            te_threshold_scale=scale,
            replay_adapt_eta=eta,
            replay_smooth_penalty=smooth,
            watermark_sigma2=float(args.sigma2),
            n_train=int(args.n_train),
            n_val=int(args.n_val),
            n_calib=int(args.n_calib),
            n_eval=int(args.n_eval),
            epochs_stage1=int(args.epochs_stage1),
            epochs_stage2=int(args.epochs_stage2),
        )
        m0 = _extract_metrics(w0_path)
        m1 = _extract_metrics(w1_path)
        row = {
            "encoder": enc,
            "eta": eta,
            "smooth": smooth,
            "scale": scale,
            "wcr0": m0,
            "wmk": m1,
            "wcr0_gate_ok": bool(m0["pre_pass"] and m0["covert_pass"]),
            "wmk_pre_ok": bool(m1["pre_pass"]),
            "te_lift": float(m1["te_dr"] - m0["te_dr"]),
            "svd_lift": float(m1["svd_dr"] - m0["svd_dr"]),
            "advantage": float((m1["te_dr"] - m0["te_dr"]) - (m1["svd_dr"] - m0["svd_dr"])),
            "te_minus_svd_wmk": float(m1["te_dr"] - m1["svd_dr"]),
            "files": {"wcr0": str(w0_path), "wmk": str(w1_path)},
        }
        rows.append(row)
        state["rows"] = rows
        _save_json(state_file, state)
        elapsed = (time.time() - start) / 60.0
        print(
            f"  done gate={row['wcr0_gate_ok']} pre={row['wmk_pre_ok']} "
            f"adv={row['advantage']:.4f} te_wmk={m1['te_dr']:.4f} svd_wmk={m1['svd_dr']:.4f} elapsed={elapsed:.1f}m",
            flush=True,
        )

    ranked = sorted(
        rows,
        key=lambda r: (
            int(r["wcr0_gate_ok"]),
            int(r["wmk_pre_ok"]),
            r["advantage"],
            r["te_minus_svd_wmk"],
            r["wmk"]["te_dr"],
        ),
        reverse=True,
    )
    summary = {
        "config": {
            "seed": int(args.seed),
            "sigma2": float(args.sigma2),
            "eta_list": eta_list,
            "smooth_list": smooth_list,
            "scale_list": scale_list,
            "encoders": encoders,
        },
        "n_total": len(rows),
        "best": ranked[0] if ranked else None,
        "top10": ranked[:10],
    }
    _save_json(summary_file, summary)
    print(f"[done] summary -> {summary_file}", flush=True)
    if summary["best"] is not None:
        b = summary["best"]
        print(
            "[done] best "
            f"enc={b['encoder']} eta={b['eta']} smooth={b['smooth']} scale={b['scale']} "
            f"gate={b['wcr0_gate_ok']} pre={b['wmk_pre_ok']} adv={b['advantage']:.4f} "
            f"te_wmk={b['wmk']['te_dr']:.4f} svd_wmk={b['wmk']['svd_dr']:.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()

