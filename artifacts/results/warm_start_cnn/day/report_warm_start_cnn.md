# Full video render + metric report

## Run setup
- mode: `warm_start_cnn`
- checkpoint: `/content/ISP/artifacts/checkpoints/cnn_pretrain/cnn_pretrained.pth`
- optuna overrides: `None`
- device: `cuda`
- scenes: `day`
- metric_stride: `1`
- compute_iqa: `True`

## Overall
- frames: `331`
- L1_Y: `0.071979`
- L1_UV: `0.011208`
- VIF: `0.672485`
- NRQM: `6.065296`
- UNIQUE: `-0.194350`
- Composite: `1.214231`

## Per Scene
### day
- output: `/content/full_video_eval_outputs/warm_start_cnn/videos/day_warm_start_cnn.yuv`
- rendered frames: `331`
- render FPS: `2.331`
- eval frames: `331`
- L1_Y: `0.071979`
- L1_UV: `0.011208`
- VIF: `0.672485`
- NRQM: `6.065296`
- UNIQUE: `-0.194350`
- Composite: `1.214231`
