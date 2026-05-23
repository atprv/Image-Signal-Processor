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
- L1_Y: `0.061259`
- L1_UV: `0.039027`
- VIF: `0.648075`
- NRQM: `6.154997`
- UNIQUE: `0.812579`
- Composite: `1.534434`

## Per Scene
### day
- output: `/content/full_video_eval_outputs/e2e/videos/day_e2e.yuv`
- rendered frames: `331`
- render FPS: `2.387`
- eval frames: `331`
- L1_Y: `0.061259`
- L1_UV: `0.039027`
- VIF: `0.648075`
- NRQM: `6.154997`
- UNIQUE: `0.812579`
- Composite: `1.534434`
