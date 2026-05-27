# Full video render + metric report

## Run setup
- mode: `e2e_optuna`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `/content/ISP/artifacts/checkpoints/optuna_isp_knobs/optuna_best_params_unconstrained.json`
- device: `cuda`
- scenes: `night`
- metric_stride: `4`
- compute_iqa: `True`

## Overall
- frames: `316`
- L1_Y: `0.095559`
- L1_UV: `0.016542`
- VIF: `0.808309`
- NRQM: `8.337133`
- UNIQUE: `0.165580`
- Composite: `1.697215`

## Per Scene
### night
- output: `/content/full_video_eval_outputs/e2e_optuna_unconstrained/night/videos/night_e2e_optuna.yuv`
- rendered frames: `1261`
- render FPS: `2.353`
- eval frames: `316`
- L1_Y: `0.095559`
- L1_UV: `0.016542`
- VIF: `0.808309`
- NRQM: `8.337133`
- UNIQUE: `0.165580`
- Composite: `1.697215`
