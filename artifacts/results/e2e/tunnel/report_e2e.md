# Full video render + metric report

## Run setup
- mode: `e2e`
- checkpoint: `/content/ISP/artifacts/checkpoints/e2e_quality/e2e_best.pth`
- optuna overrides: `None`
- device: `cuda`
- scenes: `tunnel`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `413`
- L1_Y: `0.067420`
- L1_UV: `0.036725`
- VIF: `0.604187`
- NRQM: `6.616443`
- UNIQUE: `0.596186`
- Composite: `1.464560`

## Per Scene
### tunnel
- output: `/content/full_video_eval_outputs/e2e/videos/tunnel_e2e.yuv`
- rendered frames: `413`
- render FPS: `2.347`
- eval frames: `413`
- L1_Y: `0.067420`
- L1_UV: `0.036725`
- VIF: `0.604187`
- NRQM: `6.616443`
- UNIQUE: `0.596186`
- Composite: `1.464560`
