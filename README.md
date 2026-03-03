# Chapter 3 TE-KLN (Python)

This repository contains a full-Python implementation path for:

- 4-area LFC simulation (linear skeleton + nonlinear enhancements)
- sensor replay attack generation
- TE-KLN training and post-fit Koopman regression
- GLR-based online detection
- E1-E7 experiment runners and report exports

## Quick Start

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -e .
python -m src.experiments.run_all
```

## Main Entry Points

- `src/data/episode_generator.py` -> `generate_episode`
- `src/train/train_te_kln.py` -> `train_te_kln`
- `src/train/postfit_kb.py` -> `postfit_kb`
- `src/detect/glr_detector.py` -> `run_detector`
- `src/experiments/common.py` -> `run_experiment`

