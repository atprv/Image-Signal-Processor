# Full video render + metric report

## Run setup
- mode: `warm_start_cnn`
- checkpoint: `/content/ISP/artifacts/checkpoints/cnn_pretrain/cnn_pretrained.pth`
- optuna overrides: `None`
- device: `cuda`
- scenes: `tunnel`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `413`
- L1_Y: `0.068175`
- L1_UV: `0.014775`
- VIF: `0.577666`
- NRQM: `6.530135`
- UNIQUE: `-0.216604`
- Composite: `1.158478`

## Per Scene
### tunnel
- output: `/content/full_video_eval_outputs/warm_start_cnn/videos/tunnel_warm_start_cnn.yuv`
- rendered frames: `413`
- render FPS: `2.380`
- eval frames: `413`
- L1_Y: `0.068175`
- L1_UV: `0.014775`
- VIF: `0.577666`
- NRQM: `6.530135`
- UNIQUE: `-0.216604`
- Composite: `1.158478`
