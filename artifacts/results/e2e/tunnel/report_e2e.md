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
- L1_Y: `0.080736`
- L1_UV: `0.022324`
- VIF: `0.551152`
- NRQM: `6.728610`
- UNIQUE: `0.343307`
- Composite: `1.338449`

## Per Scene
### tunnel
- output: `/content/full_video_eval_outputs/e2e/tunnel/videos/tunnel_e2e.yuv`
- rendered frames: `413`
- render FPS: `2.375`
- eval frames: `413`
- L1_Y: `0.080736`
- L1_UV: `0.022324`
- VIF: `0.551152`
- NRQM: `6.728610`
- UNIQUE: `0.343307`
- Composite: `1.338449`
