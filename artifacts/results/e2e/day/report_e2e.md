# Full video render + metric report

## Run setup
- mode: `e2e`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `None`
- device: `cuda`
- scenes: `day`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `331`
- L1_Y: `0.065212`
- L1_UV: `0.017569`
- VIF: `0.631176`
- NRQM: `6.221251`
- UNIQUE: `0.335272`
- Composite: `1.365058`

## Per Scene
### day
- output: `/content/full_video_eval_outputs/e2e/day/videos/day_e2e.yuv`
- rendered frames: `331`
- render FPS: `2.286`
- eval frames: `331`
- L1_Y: `0.065212`
- L1_UV: `0.017569`
- VIF: `0.631176`
- NRQM: `6.221251`
- UNIQUE: `0.335272`
- Composite: `1.365058`
