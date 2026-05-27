# Full video render + metric report

## Run setup
- mode: `e2e_optuna`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `/content/ISP/artifacts/checkpoints/optuna_isp_knobs/optuna_best_params_guarded.json`
- device: `cuda`
- scenes: `day`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `331`
- L1_Y: `0.064163`
- L1_UV: `0.017094`
- VIF: `0.700352`
- NRQM: `5.867804`
- UNIQUE: `0.358348`
- Composite: `1.406582`

## Per Scene
### day
- output: `/content/full_video_eval_outputs/e2e_optuna_guarded/day/videos/day_e2e_optuna.yuv`
- rendered frames: `331`
- render FPS: `2.389`
- eval frames: `331`
- L1_Y: `0.064163`
- L1_UV: `0.017094`
- VIF: `0.700352`
- NRQM: `5.867804`
- UNIQUE: `0.358348`
- Composite: `1.406582`
