# Full video render + metric report

## Run setup
- mode: `e2e_optuna`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `/content/ISP/artifacts/checkpoints/optuna_isp_knobs/optuna_best_params_guarded.json`
- device: `cuda`
- scenes: `night`
- metric_stride: `4`
- compute_iqa: `True`

## Overall
- frames: `316`
- L1_Y: `0.129879`
- L1_UV: `0.025209`
- VIF: `0.843775`
- NRQM: `7.862457`
- UNIQUE: `0.151646`
- Composite: `1.680570`

## Per Scene
### night
- output: `/content/full_video_eval_outputs/e2e_optuna_guarded/night/videos/night_e2e_optuna.yuv`
- rendered frames: `1261`
- render FPS: `2.330`
- eval frames: `316`
- L1_Y: `0.129879`
- L1_UV: `0.025209`
- VIF: `0.843775`
- NRQM: `7.862457`
- UNIQUE: `0.151646`
- Composite: `1.680570`
