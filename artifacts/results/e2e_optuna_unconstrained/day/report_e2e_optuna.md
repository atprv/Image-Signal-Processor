# Full video render + metric report

## Run setup
- mode: `e2e_optuna`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `/content/ISP/artifacts/checkpoints/optuna_isp_knobs/optuna_best_params_unconstrained.json`
- device: `cuda`
- scenes: `day`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `331`
- L1_Y: `0.068509`
- L1_UV: `0.021020`
- VIF: `0.558436`
- NRQM: `6.900118`
- UNIQUE: `0.655025`
- Composite: `1.466790`

## Per Scene
### day
- output: `/content/full_video_eval_outputs/e2e_optuna_unconstrained/day/videos/day_e2e_optuna.yuv`
- rendered frames: `331`
- render FPS: `2.326`
- eval frames: `331`
- L1_Y: `0.068509`
- L1_UV: `0.021020`
- VIF: `0.558436`
- NRQM: `6.900118`
- UNIQUE: `0.655025`
- Composite: `1.466790`
