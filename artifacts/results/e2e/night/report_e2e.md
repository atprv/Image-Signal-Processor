# Full video render + metric report

## Run setup
- mode: `e2e`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `None`
- device: `cuda`
- scenes: `night`
- metric_stride: `4`
- compute_iqa: `True`

## Overall
- frames: `316`
- L1_Y: `0.093841`
- L1_UV: `0.019834`
- VIF: `0.883073`
- NRQM: `7.878294`
- UNIQUE: `-0.162641`
- Composite: `1.616689`

## Per Scene
### night
- output: `/content/full_video_eval_outputs/e2e/night/videos/night_e2e.yuv`
- rendered frames: `1261`
- render FPS: `2.272`
- eval frames: `316`
- L1_Y: `0.093841`
- L1_UV: `0.019834`
- VIF: `0.883073`
- NRQM: `7.878294`
- UNIQUE: `-0.162641`
- Composite: `1.616689`
