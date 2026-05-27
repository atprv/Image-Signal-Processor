# Full video render + metric report

## Run setup
- mode: `e2e_optuna`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `/content/ISP/artifacts/checkpoints/optuna_isp_knobs/optuna_best_params_guarded.json`
- device: `cuda`
- scenes: `tunnel`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `413`
- L1_Y: `0.078917`
- L1_UV: `0.020683`
- VIF: `0.657709`
- NRQM: `6.458517`
- UNIQUE: `0.472566`
- Composite: `1.461083`

## Per Scene
### tunnel
- output: `/content/full_video_eval_outputs/e2e_optuna_guarded/tunnel/videos/tunnel_e2e_optuna.yuv`
- rendered frames: `413`
- render FPS: `2.292`
- eval frames: `413`
- L1_Y: `0.078917`
- L1_UV: `0.020683`
- VIF: `0.657709`
- NRQM: `6.458517`
- UNIQUE: `0.472566`
- Composite: `1.461083`
