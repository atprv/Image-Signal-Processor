# Full video render + metric report

## Run setup
- mode: `e2e`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `None`
- device: `cuda`
- scenes: `night`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `1261`
- L1_Y: `0.219712`
- L1_UV: `0.033011`
- VIF: `0.941209`
- NRQM: `7.868327`
- UNIQUE: `1.249829`
- Composite: `2.144651`

## Per Scene
### night
- output: `/content/full_video_eval_outputs/e2e/videos/night_e2e.yuv`
- rendered frames: `1261`
- render FPS: `2.260`
- eval frames: `1261`
- L1_Y: `0.219712`
- L1_UV: `0.033011`
- VIF: `0.941209`
- NRQM: `7.868327`
- UNIQUE: `1.249829`
- Composite: `2.144651`
