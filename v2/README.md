# v2: IEEE39-Inspired Nonlinear Prototype

This folder contains a **new chapter-3 prototype** based on a 10-machine reduced dynamic model inspired by IEEE 39-bus.

Important scope note:
- This is **not** a full bus-level DAE simulation (no full network algebraic solve / detailed AVR-PSS stack).
- It is a nonlinear multi-machine swing + governor/turbine model designed to test chapter-3 detector behavior under stronger nonlinear coupling.

## Files
- `ieee39_model.py`: nonlinear simulator, attack integration, dataset builder.
- `run_ieee39_smoke.py`: one-click smoke benchmark (TE-KLN + linear GLR + subspace SVD).
- `results/`: generated JSON outputs.

## Run
From repo root:

```bash
python -m v2.run_ieee39_smoke --out-dir v2/results --tag smoke
python -m v2.run_ieee39_smoke --out-dir v2/results --tag nearest --replay-index-mode nearest --replay-smooth-penalty 0.02 --replay-adapt-eta 0.25 --watermark-sigma2 0.0005
# stronger covert setting: replay sensors + actuators (full replay)
python -m v2.run_ieee39_smoke --out-dir v2/results --tag fullreplay --attack-mode full_replay --watermark-sigma2 0.0005
# quick debug run
python -m v2.run_ieee39_smoke --out-dir v2/results --tag quick --n-train 12 --n-val 4 --n-calib 16 --n-eval 16 --epochs-stage1 2 --epochs-stage2 2
# fail fast if any detector has high pre-attack alarm in H1 trajectories
python -m v2.run_ieee39_smoke --out-dir v2/results --tag nearest_strict --replay-index-mode nearest --strict-h1-precheck --max-h1-prealarm-rate 0.05

# mechanism audit (y-mismatch vs watermark contribution)
python -m v2.run_mechanism_audit --out-dir v2/results --tag audit
```

