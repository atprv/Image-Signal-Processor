# Full video render + metric report

## Run setup
- mode: `baseline_isp`
- checkpoint: `baseline_isp`
- optuna overrides: `None`
- device: `cuda`
- scenes: `day`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `331`
- L1_Y: `0.053209`
- L1_UV: `0.011700`
- VIF: `0.688125`
- NRQM: `6.327432`
- UNIQUE: `0.027164`
- Composite: `1.329923`

## Per Scene
### day
- output: `/content/full_video_eval_outputs/baseline_isp/day/videos/day_baseline_isp.yuv`
- rendered frames: `331`
- render FPS: `12.856`
- eval frames: `331`
- L1_Y: `0.053209`
- L1_UV: `0.011700`
- VIF: `0.688125`
- NRQM: `6.327432`
- UNIQUE: `0.027164`
- Composite: `1.329923`
