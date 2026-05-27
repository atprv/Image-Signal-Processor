# Full video render + metric report

## Run setup
- mode: `e2e_optuna`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `/content/ISP/artifacts/checkpoints/optuna_isp_knobs/optuna_best_params_unconstrained.json`
- device: `cuda`
- scenes: `tunnel`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `413`
- L1_Y: `0.085879`
- L1_UV: `0.027444`
- VIF: `0.517983`
- NRQM: `6.983170`
- UNIQUE: `0.701835`
- Composite: `1.450245`

## Per Scene
### tunnel
- output: `/content/full_video_eval_outputs/e2e_optuna_unconstrained/tunnel/videos/tunnel_e2e_optuna.yuv`
- rendered frames: `413`
- render FPS: `2.337`
- eval frames: `413`
- L1_Y: `0.085879`
- L1_UV: `0.027444`
- VIF: `0.517983`
- NRQM: `6.983170`
- UNIQUE: `0.701835`
- Composite: `1.450245`
