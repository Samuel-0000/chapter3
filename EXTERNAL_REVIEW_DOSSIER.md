# Chapter3 External Review Dossier

Last updated: 2026-03-03
Workspace: `E:\JUN\chapter3`

## 1. Scope and current status

This dossier describes the current chapter3 codebase for external review:

- code architecture (module boundaries, public interfaces, data flow);
- experiment design (E1-E7 and v2 diagnostics);
- mathematical principles implemented in code;
- current artifact status (what results are and are not present in workspace).

Current state snapshot:

- source code is present under `src/`, `tests/`, and `v2/`;
- no result artifacts are present in current workspace (`*.json`, `*.npz`, `*.csv`, `*.png` absent);
- therefore, this dossier can report implemented experiment logic and expected outputs, but cannot report current numeric outcomes from this cleaned workspace.

## 2. Folder architecture

### 2.1 Top-level structure

- `src/`: main chapter3 implementation (sim, data, model, train, detect, experiments, report).
- `tests/`: unit/integration style checks for dynamics, attack behavior, tensor shapes, metric numerics, chapter2 parity mapping.
- `v2/`: IEEE39-inspired nonlinear prototype branch (stronger nonlinear stress environment and dedicated benchmark tools).
- `README.md`: quick project entry.
- `pyproject.toml`: package and dependency definition.

### 2.2 `src/` package map

#### `src/config/`

Purpose: typed configuration schema + YAML merge loader.

- `schema.py`:
  - `SimConfig`
  - `AttackConfig`
  - `ModelConfig`
  - `TrainConfig`
  - `DetectConfig`
  - `ExperimentConfig`
  - `load_experiment_config(...)`
- YAML profiles:
  - base simulation/training profiles: `base.yaml`, `base_mid.yaml`, `base_smoke.yaml`
  - attack profiles: `attack.yaml`, `attack_mid.yaml`, `attack_smoke.yaml`
  - model profiles: `model_te_kln.yaml`, `model_mid.yaml`, `model_smoke.yaml`
  - experiment sets: `exp_e1_e7.yaml`, `exp_mid.yaml`, `exp_smoke.yaml`

#### `src/sim/`

Purpose: plant dynamics, control laws, and replay attack implementation.

- `lfc4_linear.py`: 4-area linear skeleton (`15` states, `7` and `8` observation mappings).
- `lfc4_nonlinear.py`: nonlinear extensions (deadband, GRC, nonlinear tie, optional stress knobs).
- `controllers.py`: `PIACEController` and optional `LQRKFController`.
- `attack.py`: replay attack engine (`sensor_replay`) with matching/alignment options.

#### `src/data/`

Purpose: episode generation and model-ready window datasets.

- `episode_generator.py`: `generate_episode(...)` returns `Episode`.
- `dataset_builder.py`:
  - `build_dataset(...)` (episode list with seed offsets),
  - `build_window_dataset(...)` (sliding windows for training).
- `feature_adapter.py`: `y7 <-> y8` conversion helpers and compatibility mapping.
- `normalization.py`: fit/apply normalization stats for `y` and `e`.

#### `src/models/`

Purpose: detector model families and baseline scorers.

- `te_kln.py`: Transformer Encoder + Koopman linear step + decoder.
- `mlp_koopman.py`: MLP encoder + Koopman linear step baseline.
- `linear_glr.py`: chapter2-style linear residual model and GLR score.
- `subspace_svd.py`: chapter2 SVD-subspace residual baseline (windowed).

#### `src/train/`

Purpose: TE-KLN/MLP-Koopman optimization and closed-form postfit.

- `train_te_kln.py`: two-stage training pipeline and validation metrics.
- `postfit_kb.py`: H0 ridge postfit for `K,B`, covariance estimate, `delta_hat`.

#### `src/detect/`

Purpose: online residual statistic and GLR window detector.

- `glr_detector.py`: detector trace, threshold calibration via max-pre quantile.

#### `src/experiments/`

Purpose: E1-E7 experiment orchestration and diagnostic pipelines.

- `common.py`: `run_experiment(exp_id, cfg)` + metric aggregation.
- `run_all.py`: run E1-E7 in batch and save summary.
- `run_e1.py`: single experiment entry.
- `run_three_diagnostics.py`: resume-capable 3-task diagnostic sweep with progress state.

#### `src/report/`

Purpose: lightweight report export.

- `plots.py`: E3 slope plot helper.
- `tables.py`: summary dataframe builder.
- `export_markdown.py`: markdown table exporter.

### 2.3 `v2/` branch map

Purpose: chapter3-v2 prototype in IEEE39-inspired nonlinear environment.

- `ieee39_model.py`: 10-machine reduced nonlinear simulator + observation + replay coupling.
- `run_ieee39_smoke.py`: one-shot benchmark (TE-KLN + linear GLR + subspace SVD) with many CLI knobs.
- `run_mechanism_audit.py`: decomposition audit (`y` mismatch vs watermark component) and WCR=0 check.
- `run_gate_seed_stability.py`: seed-wise gate stability runner (with resume state).
- `search_ch2svd_advantage.py`: parameter grid to maximize TE advantage over chapter2 SVD.
- `search_covert_wcr0.py`: search covert WCR=0 settings.
- `plot_progress.py`: figure generation from result summaries.

## 3. Public interfaces and data contracts

## 3.1 Core config contracts

Defined in `src/config/schema.py`:

- `SimConfig`:
  - timing: `dt`, `horizon_sec`, `warmup_steps`;
  - 4-area physics: `tp`, `tt`, `tg`, `r_droop`, `beta`, `tie_base`, etc.;
  - nonlinear toggles: `enable_db`, `enable_grc`, `enable_nonlinear_tie`, stress knobs;
  - noise and loads: `process_noise_std`, `meas_noise_std`, `load_type`, `load_step_levels`.
- `AttackConfig`:
  - attack window: `attack_start_sec`, `record_sec`, `attack_sec`;
  - replay policy: `replay_ref_policy`, `replay_index_mode`, `replay_match_space`;
  - alignment: `replay_align_mode`, `replay_blend_sec`, `replay_drift_clip`, `replay_adapt_eta`.
- `ModelConfig`:
  - window and latent dims: `window_length`, `n_z`, transformer width/depth, `pred_steps`;
  - subspace baseline options.
- `TrainConfig`:
  - two-stage epochs and losses (`alpha`, `beta`, `eta_stage1/2`, `gamma_y_next`);
  - watermark-contrast extras (`lambda_wmk_contrast`, `wmk_margin`);
  - optimizer/runtime controls.
- `DetectConfig`:
  - GLR window `window_size`;
  - threshold quantile `threshold_quantile`;
  - covariance regularization `covariance_reg`.
- `ExperimentConfig`:
  - dataset counts (`n_train_episodes`, `n_val_episodes`, etc.);
  - scans (`wcr_scan`, `l_scan`);
  - E2 baseline policy switch: `e2_baseline_train_domain`.

## 3.2 Episode contract

`src/data/episode_generator.py` defines:

- `Episode.x`: `[T, 15]` plant state trajectory.
- `Episode.y8`: `[T, 8]` true sensor vector (`freq + tie_net` per area).
- `Episode.y7`: `[T, 7]` chapter2-compatible vector (`4 freq + 3 tie lines`).
- `Episode.u`: `[T, 4]` applied control.
- `Episode.u_nom`: `[T, 4]` nominal control before watermark.
- `Episode.e`: `[T, 4]` effective watermark/control perturbation (`u - u_nom`).
- `Episode.y_tilde`: `[T, 8]` attacked measurement stream.
- `Episode.meta`: scenario/seed/runtime metadata.

## 3.3 Window dataset contract

`WindowDataset` (training inputs) contains:

- current and next windows: `y_window`, `y_window_next`, `e_window`, `e_window_next`;
- future windows for multi-step objective: `y_window_future`, `e_window_future`;
- current samples: `y_curr`, `e_curr`;
- future control sequence for linear rollout: `e_future`.

## 4. End-to-end pipeline

Main online pipeline (`src/experiments/common.py`):

1. Build H0 train/val episodes.
2. Train encoder model (`te_kln`, `mlp_koopman`, or `te_kln_e`).
3. Postfit `K,B` using ridge on H0 latent transitions.
4. Build H0 calibration episodes.
5. Calibrate GLR threshold by max-pre quantile.
6. Evaluate on H0/H1 episodes and aggregate:
   - `FAR`, `DR`, `T_det`, `rho`, `delta_hat`, optional `c_a8`, slopes.

## 5. Mathematical principles implemented

## 5.1 Four-area linear LFC skeleton

State per area `i`: `x_i = [f_i, P_ti, P_gi]`, plus tie states `[P12, P23, P34]`.

Total state:

`x = [f1,Pt1,Pg1, f2,Pt2,Pg2, f3,Pt3,Pg3, f4,Pt4,Pg4, P12,P23,P34]`.

Dynamics core (continuous form):

- `df_i/dt = -(1/Tp) f_i + (Kp/Tp) P_ti - (Kp/Tp) (d_i + P_tie,net_i)`
- `dP_ti/dt = (P_gi - P_ti)/Tt`
- `dP_gi/dt = -(1/Tg) P_gi - f_i/(R*Tg) + u_i/Tg`

Tie lines:

- `dP12/dt = 2*pi*T12*(f1 - f2)`
- `dP23/dt = 2*pi*T23*(f2 - f3)`
- `dP34/dt = 2*pi*T34*(f3 - f4)`

Observation mapping:

- `y7 = [f1,f2,f3,f4,P12,P23,P34]`
- `y8 = [f1,Pnet1,f2,Pnet2,f3,Pnet3,f4,Pnet4]`

with

- `Pnet1 = +P12`
- `Pnet2 = -P12 + P23`
- `Pnet3 = -P23 + P34`
- `Pnet4 = -P34`

## 5.2 Nonlinear extensions (chapter3 core)

Implemented in `src/sim/lfc4_nonlinear.py`:

- governor deadband:
  - if `|f_i| <= db/2`, effective frequency input is zero;
  - else subtract threshold offset.
- generation rate constraint (GRC):
  - constrain `delta(P_ti)` per step to `[-grc_limit_step, +grc_limit_step]`.
- nonlinear tie gain:
  - `T_ij,eff = T_ij * (1 + g_nl * tanh(|delta_f|))`.
- optional stronger nonlinear stress:
  - cubic damping term in frequency equation,
  - sine-smoothed tie flow,
  - angle-coupled sine tie term,
  - time-triggered parameter jumps.
- numerical stabilization clips are applied to keep trajectories finite in stress tests.

Integration method: RK4 in both linear and nonlinear plant step functions.

## 5.3 Control and watermark

Default controller: PI-ACE (`src/sim/controllers.py`):

- `ACE_i = beta * f_i + P_tie,net_i`
- `I_i(k+1) = clip(I_i(k) + ACE_i*dt, [-Imax, +Imax])`
- `u_nom_i = -(Kp*ACE_i + Ki*I_i)`

Dynamic watermark injection:

- `u_i = clip(u_nom_i + w_i, [-u_max, +u_max])`
- `w_i ~ N(0, sigma_w^2)`
- effective watermark seen by detector uses `e_i = u_i - u_nom_i`.

## 5.4 Replay attack model (sensor replay)

Implemented in `src/sim/attack.py`:

- attack active on `[attack_start, attack_end)`;
- replay source selection:
  - `latest`: take latest pre-attack record window,
  - `best_match`: choose historical window minimizing lookback mismatch,
  - `nearest` index mode: point-wise nearest match with optional smoothness penalty;
- optional matching space:
  - `y8` or chapter2-compatible `y7` space;
- alignment options:
  - `none`,
  - `offset` (first-sample alignment),
  - `offset_drift` (first-sample + slope compensation),
  - optional adaptive offset update (`replay_adapt_eta`);
- blending ramp at attack onset for continuity (`replay_blend_sec`).

## 5.5 TE-KLN model

Implemented in `src/models/te_kln.py`.

Architecture:

- encoder: Transformer encoder over window `[k-L, ..., k]`;
- latent state: `z_k in R^{n_z}`;
- linear latent propagation:
  - `z_{k+1|k} = K z_k + B e_k`;
- decoder: MLP mapping latent to reconstructed measurement.

`te_kln_e` variant concatenates `y` and `e` into encoder input.

## 5.6 Training objective and schedule

Implemented in `src/train/train_te_kln.py`.

Loss terms:

- reconstruction loss:
  - `L_rec = || y_k - y_hat_k ||^2`
- latent linear-consistency loss:
  - `L_lin = || z_{k+1} - (K z_k + B e_k) ||^2`
- one-step decoded prediction loss:
  - `L_y_next = || y_{k+1} - Dec(K z_k + B e_k) ||^2`
- multi-step latent rollout loss:
  - `L_pred` over future horizon `S`;
- optional watermark contrast term:
  - compare true `e_k` vs shuffled `e_k` effect on one-step prediction.

Total objective:

`L = alpha*L_rec + beta*L_lin + gamma*L_y_next + eta*L_pred + lambda_wmk*L_wmk`.

Two-stage schedule:

- stage1: `eta = eta_stage1` (usually `0`);
- stage2: `eta = eta_stage2` with optional learning-rate warmup.

Training stabilization:

- gradient clipping,
- optional AMP/TF32,
- projection of `K` spectral norm (`<= 0.99`) and clipping of `B`.

## 5.7 Closed-form postfit (`K,B,Sigma`)

Implemented in `src/train/postfit_kb.py`.

Procedure on H0 data:

1. normalize `y` and `e`;
2. encode windows to latent sequence `z_k`;
3. build regression:
   - input `X_k = [z_{k-1}; e_{k-1}]`
   - target `Y_k = z_k`
4. ridge solve:
   - `Theta = (X^T X + rho I)^(-1) X^T Y`
5. split:
   - `K` from top block, `B` from bottom block;
6. residual:
   - `eps_k = z_k - K z_{k-1} - B e_{k-1}`
7. covariance:
   - `Sigma_hat = cov(eps)` with SPD regularization.

`delta_hat` is RMS residual magnitude after postfit.

## 5.8 Online GLR detector

Implemented in `src/detect/glr_detector.py`.

For each time step:

- residual:
  - `r_k = z_k - K z_{k-1} - B e_{k-1}`
- quadratic statistic:
  - `stat_k = r_k^T Sigma_hat^{-1} r_k`
- sliding accumulation:
  - `S_k = sum_{j=k-W+1}^{k} stat_j`
- alarm rule:
  - trigger if `S_k > lambda`.

Threshold calibration:

- on H0 calibration set, compute `max_pre = max(S_k)` over pre-attack interval;
- set `lambda = quantile(max_pre, q)` (default `q = 0.9995`).

## 5.9 Baselines

### Linear GLR baseline

`src/models/linear_glr.py` fits:

- `y_k = A y_{k-1} + B e_{k-1} + noise`

with ridge least squares, then uses the same quadratic residual + sliding window scoring.

### Chapter2 subspace SVD baseline

`src/models/subspace_svd.py`:

1. stack window vectors `[e-window; y-window]`;
2. center and do SVD;
3. pick subspace rank (`input_dim` or energy threshold);
4. residual in orthogonal complement:
   - `r = U_perp^T (z - mean)`
5. score with `r^T Sigma^{-1} r`, then sliding sum.

Supports `y_mode = y7` or `y8` (chapter2 default uses `y7`).

## 6. Experiment design and acceptance logic

## 6.1 E1-E7 in `src/experiments/common.py`

- `E1`:
  - turn off nonlinear terms and compare TE-KLN / MLP-Koopman / linear GLR / subspace SVD.
- `E2`:
  - nonlinear active, compare same detector family;
  - key switch `e2_baseline_train_domain`:
    - `linear_ref`: chapter2-style transfer mismatch test,
    - `retrain`: chapter2 methods retrained in nonlinear domain.
- `E3`:
  - scan watermark ratios (`wcr_scan`) and fit measured slope vs theoretical slope proxy.
- `E4`:
  - scan window length (`l_scan`) and examine `delta_hat`, `DR` trend.
- `E5`:
  - encoder ablation among `te_kln`, `mlp_koopman`, `te_kln_e`.
- `E6`:
  - FAR-focused check on H0 events with calibrated threshold.
- `E7`:
  - A8-style conditional mean ratio estimate (`c_a8`) using linear regression in latent/error features.

## 6.2 Output metrics

Primary metrics carried in `ExperimentResult`:

- `rho`: post-attack statistic ratio (`H1/H0`);
- `t_det`: detection delay;
- `dr`: detection rate;
- `far`: false alarm rate;
- `delta_hat`: postfit latent prediction error scale;
- `c_a8`: A8 empirical ratio;
- `slope_fit`, `slope_theory`: E3 slope pair.

## 6.3 Diagnostics runner (`run_three_diagnostics.py`)

Three implemented diagnostic groups:

- threshold audit over multiple quantiles and domains;
- residual decomposition audit (full vs y-only vs watermark-only);
- strong nonlinear stress cases in smoke/mid profiles.

Features:

- progress bar,
- checkpoint/resume state file,
- partial-result persistence.

## 7. v2 IEEE39-inspired branch details

## 7.1 Model intent

`v2/ieee39_model.py` is a reduced nonlinear multi-machine swing/governor model:

- 10 generators, grouped into 4 control areas;
- IEEE39-inspired coupling graph (not full bus-level DAE solve);
- nonlinear electrical coupling (`sin(delta_i-delta_j)`),
- area-level observation extracted as 8D (`freq + tie_net`),
- chapter2-compatible `y7` generated from `y8` for fair subspace comparison.

State dimension in v2 episode:

- `x: [T, 40]` (`delta`, `omega`, `Pm`, `Pv` for 10 machines).

## 7.2 v2 attack modes

- `sensor_replay`: uses core attack stack;
- `full_replay`: custom class in v2 that can replay both sensor and actuator channels with alignment and blending.

## 7.3 v2 benchmark and checks (`run_ieee39_smoke.py`)

Main outputs:

- TE-KLN metrics;
- linear GLR + subspace SVD metrics under:
  - `linear_ref`,
  - `retrain`.

Built-in gate checks:

- pre-attack alarm gate (`pre_attack_check`);
- covert behavior gate in WCR=0 style (`covert_check`, based on `|DR-FAR|`).

Strict mode flags can abort run if gates fail.

## 7.4 v2 analysis scripts

- `run_mechanism_audit.py`:
  - decomposes detector statistic contributions;
  - includes WCR=0 sanity checks.
- `run_gate_seed_stability.py`:
  - multi-seed stability for WCR=0 vs watermark cases;
  - resumable state and summary.
- `search_ch2svd_advantage.py`:
  - grid search over replay/threshold/encoder options for TE-vs-SVD advantage.
- `search_covert_wcr0.py`:
  - search candidate covert settings at WCR=0.
- `plot_progress.py`:
  - aggregate plots from result summaries.

## 8. Experiments and result status in current workspace

## 8.1 Implemented experiment set

Implemented (code present):

- E1-E7 main suite (`src/experiments/common.py`, `run_all.py`);
- 3-task diagnostics (`run_three_diagnostics.py`);
- v2 smoke benchmark and dedicated diagnostics/search scripts.

## 8.2 Current result artifact inventory

Checked in current cleaned workspace:

- no `outputs*/` folders;
- no `v2/results/` JSON summaries;
- no plots/images.

So, current "result" conclusion is:

- experiment logic is implemented and runnable,
- but there are no persisted numerical outcomes to audit at this moment.

## 9. Reproduction commands (for reviewer)

## 9.1 Environment

```powershell
python -m venv .venv
. .venv/Scripts/Activate.ps1
pip install -e .
python -m compileall src tests v2
```

## 9.2 Main E1-E7

Smoke profile:

```powershell
python -m src.experiments.run_all --profile smoke --out outputs_smoke
```

Full profile:

```powershell
python -m src.experiments.run_all --profile full --out outputs
```

## 9.3 Diagnostics

```powershell
python -m src.experiments.run_three_diagnostics --out outputs_diagnostics
```

## 9.4 v2 benchmark

```powershell
python -m v2.run_ieee39_smoke --out-dir v2/results --tag smoke
python -m v2.run_mechanism_audit --out-dir v2/results --tag audit
python -m v2.run_gate_seed_stability --out-dir v2/results
python -m v2.search_ch2svd_advantage --out-dir v2/results
python -m v2.search_covert_wcr0 --out-dir v2/results
python -m v2.plot_progress
```

## 10. Review checklist and known risks

## 10.1 Recommended reviewer checklist

- Verify config-to-code consistency (`schema.py` defaults vs YAML overrides).
- Reproduce threshold calibration protocol (max-pre quantile on H0 only).
- Compare E2 under both baseline training domains (`linear_ref` vs `retrain`).
- Check whether pre-attack alarms are controlled before interpreting post-attack DR.
- Inspect WCR=0 covert behavior (`DR` close to `FAR`) before claiming watermark-driven detection.
- Verify numerical stability in strong nonlinear settings (clipping and covariance SPD handling).

## 10.2 Known limitations

- Current workspace has no persisted experiment outputs after cleanup.
- v2 is reduced-order IEEE39-inspired dynamics, not full DAE-level power-flow simulation.
- `full_replay` is reserved in `src/sim/attack.py`; implemented explicitly only in v2 branch.

---

If numeric result artifacts are regenerated, append a companion document:

- `EXTERNAL_REVIEW_RESULTS.md` with:
  - exact command lines,
  - seeds,
  - config hashes,
  - metric tables and figure links.
