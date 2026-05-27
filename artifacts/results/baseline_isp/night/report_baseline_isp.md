# Full video render + metric report

## Run setup
- mode: `baseline_isp`
- checkpoint: `baseline_isp`
- optuna overrides: `None`
- device: `cuda`
- scenes: `night`
- metric_stride: `4`
- compute_iqa: `True`

## Overall
- frames: `316`
- L1_Y: `0.064426`
- L1_UV: `0.010896`
- VIF: `0.626698`
- NRQM: `8.589594`
- UNIQUE: `-0.039252`
- Composite: `1.472573`

## Per Scene
### night
- output: `/content/full_video_eval_outputs/baseline_isp/night/videos/night_baseline_isp.yuv`
- rendered frames: `1261`
- render FPS: `13.724`
- eval frames: `316`
- L1_Y: `0.064426`
- L1_UV: `0.010896`
- VIF: `0.626698`
- NRQM: `8.589594`
- UNIQUE: `-0.039252`
- Composite: `1.472573`
