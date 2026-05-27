# Full video render + metric report

## Run setup
- mode: `baseline_isp`
- checkpoint: `baseline_isp`
- optuna overrides: `None`
- device: `cuda`
- scenes: `tunnel`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `413`
- L1_Y: `0.061606`
- L1_UV: `0.011752`
- VIF: `0.602285`
- NRQM: `6.957343`
- UNIQUE: `-0.047723`
- Composite: `1.282112`

## Per Scene
### tunnel
- output: `/content/full_video_eval_outputs/baseline_isp/tunnel/videos/tunnel_baseline_isp.yuv`
- rendered frames: `413`
- render FPS: `13.502`
- eval frames: `413`
- L1_Y: `0.061606`
- L1_UV: `0.011752`
- VIF: `0.602285`
- NRQM: `6.957343`
- UNIQUE: `-0.047723`
- Composite: `1.282112`
