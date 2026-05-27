# Image Signal Processor

[![License: MIT](https://img.shields.io/github/license/atprv/Image-Signal-Processor)](LICENSE)
[![CI](https://github.com/atprv/Image-Signal-Processor/actions/workflows/ci.yml/badge.svg)](https://github.com/atprv/Image-Signal-Processor/actions/workflows/ci.yml)
[![CodeQL](https://github.com/atprv/Image-Signal-Processor/actions/workflows/codeql.yml/badge.svg)](https://github.com/atprv/Image-Signal-Processor/actions/workflows/codeql.yml)
[![Gitleaks](https://github.com/atprv/Image-Signal-Processor/actions/workflows/gitleaks.yml/badge.svg)](https://github.com/atprv/Image-Signal-Processor/actions/workflows/gitleaks.yml)
![Lint: Ruff](https://img.shields.io/badge/lint-Ruff-46A758)
![Tests: pytest](https://img.shields.io/badge/tests-pytest-0A9EDC)

PyTorch-based research repository for automatic end-to-end optimization of a
hybrid image processing pipeline that combines a classical differentiable ISP
with a compact residual CNN.

This project is the implementation part of the bachelor's thesis
*"Automatic optimization (e2e) of neural network image processing algorithm
parameters"*.

## What The Project Does

- Loads camera-specific ISP parameters from a TOML configuration
- Reads RAW Bayer video streams stored as 16-bit `.bin` files
- Runs a 12-stage modular ISP pipeline implemented with `torch.nn.Module`
- Produces NV12 YUV420 output suitable for downstream video processing
- Trains a residual CNN on top of differentiable ISP outputs
- Evaluates quality with VIF, NRQM, UNIQUE, L1_Y, and L1_UV metrics
- Runs sanity checks, warm-start pretraining, end-to-end training, Optuna
  structural tuning, and full-video variant evaluation
- Publishes checkpoints, compact reports, and selected research artifacts
  alongside the code
- Supports both CPU execution and CUDA acceleration

## Published Workflow

The repository reflects the final project structure:

1. Baseline ISP evaluation and metric normalization
2. Quality-loss sanity checks and smoke tests
3. Warm-start CNN pretraining
4. End-to-end ISP + CNN training with per-scene guards (two seeds: 42 and 7)
5. Optuna TPE search over structural ISP knobs with guarded selection
6. Full-video comparison of baseline, warm-start, E2E, and Optuna-tuned variants

## Repository Layout

```text
isp/
  color/                # YUV/RGB conversion helpers
  config/               # TOML loading, tensor preparation, scene presets,
                        #   baseline overrides
  data/                 # HDF5 patch dataset utilities
  evaluation/           # quality metric aggregation, composite scoring,
                        #   baseline I/O
  io/                   # RAW/NV12 readers and YUV writers
  models/               # residual CNN model
  pipeline/             # ISP pipeline and individual stages (12 stages)
  training/             # differentiable training losses and training steps
metrics/
  vif.py                # standalone differentiable VIF implementation
  calculate_metrics.py  # metric calculation helpers
scripts/
  run_traditional_isp.py
  run_baseline.py
  run_quality_overfit_test.py
  run_pretrain_cnn.py
  run_e2e_setup.py
  run_e2e_train.py
  run_checkpoint_full_render_eval.py
  run_full_video_variant_eval.py
  run_optuna_isp_knobs.py
  select_optuna_guarded.py
  checkpoint_render_utils.py
  generate_synthetic_raw.py
  ...                   # utility scripts for data prep, plots, diagnostics
notebooks/
  pretrain_cnn_colab.ipynb
  e2e_train_colab.ipynb
  optuna_isp_knobs_colab.ipynb
  full_video_eval_variants_colab.ipynb
  sanity/
artifacts/
  baselines/            # baseline metrics and normalization weights
  checkpoints/
    cnn_pretrain/       # warm-start CNN checkpoint and eval summaries
    e2e_quality/        # E2E checkpoints, training curves, and preview
                        #   renders (seed42/ and seed7/ subdirectories)
    optuna_tuning/      # Optuna search DB, trial CSV, best params
                        #   (unconstrained and guarded)
  results/              # per-scene evaluation reports for all five variants
  sanity/               # quality-overfit and E2E smoke-test artifacts
dataset/
  splits.json           # train/val split descriptors
  test_manifest.csv     # test-set manifest
data/
  imx623.toml           # Sony IMX623 sensor configuration
examples/
  minimal_camera.toml   # neutral demo camera profile
tests/
  test_config.py
  test_io.py
  test_pipeline.py
docs/
  ARCHITECTURE.md
```

## Requirements

- Python 3.10+
- PyTorch 2.5+
- NumPy, Pillow, toml, h5py, tqdm
- matplotlib, pandas, pyiqa for research metrics and evaluation
- Optuna for structural parameter tuning

PyTorch is **not** included in `requirements.txt` because the correct build
depends on your OS and CUDA version. Install it first by following the
[official instructions](https://pytorch.org/get-started/locally/), then install
the remaining dependencies:

```powershell
# 1. Install PyTorch (example for CUDA 12.1; see pytorch.org for other options)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# 2. Install project dependencies
pip install -r requirements.txt
```

Or with optional groups via `pyproject.toml`:

```powershell
pip install -e ".[research]"
```

## Quick Smoke Test

Generate a small synthetic RAW clip:

```powershell
python -m scripts.generate_synthetic_raw `
  --output .\demo\synthetic.bin `
  --width 64 `
  --height 64 `
  --frames 4
```

Run the ISP pipeline on CPU using the included example camera profile:

```powershell
python -m scripts.run_traditional_isp `
  --video .\demo\synthetic.bin `
  --config .\examples\minimal_camera.toml `
  --output .\demo\synthetic_nv12.yuv `
  --device cpu `
  --max-frames 4 `
  --ltm-radius 2 `
  --raw-y-blur-radius 2
```

## Real Input Data

To process a real clip you need:

1. A Bayer RAW video stream saved as a contiguous 16-bit `.bin` file.
2. A camera TOML configuration with at least `[img]`, `[decompanding]`, and `[ccm]` sections.
3. An output path for the generated NV12 `.yuv` file.

The repository ships a minimal example config at [examples/minimal_camera.toml](examples/minimal_camera.toml), but it is only a neutral demo profile. For production or research use, replace it with camera-specific calibration data.

## Typical Usage

```powershell
python -m scripts.run_traditional_isp `
  --video .\input\capture.bin `
  --config .\config\camera.toml `
  --output .\output\capture_nv12.yuv `
  --device cuda
```

## Development Workflow

Run the same checks locally that CI runs:

```powershell
python -m ruff check .
python -m ruff format --check .
python -m pytest
```

To auto-format the repository:

```powershell
python -m ruff format .
```

Optional pre-commit hooks are configured in [.pre-commit-config.yaml](.pre-commit-config.yaml).

## Experiments

The notebooks in [notebooks](notebooks) are cleaned for publication: outputs are stripped, execution counts are reset, and each notebook starts with a formal experiment description. They are intended to be run in Colab or on a local environment with the required datasets and checkpoints available.

This repository commits selected experiment artifacts that are useful for reading the diploma workflow end-to-end:

- baseline metrics and normalization weights in [artifacts/baselines](artifacts/baselines)
- quality-overfit sanity history and figures in [artifacts/sanity/quality_overfit](artifacts/sanity/quality_overfit)
- warm-start CNN checkpoint and evaluation summaries in [artifacts/checkpoints/cnn_pretrain](artifacts/checkpoints/cnn_pretrain)
- E2E smoke artifacts in [artifacts/sanity/e2e_smoke](artifacts/sanity/e2e_smoke)
- E2E checkpoints with training curves and preview renders for two independent
  seeds in [artifacts/checkpoints/e2e_quality](artifacts/checkpoints/e2e_quality)
  (`seed42/` and `seed7/` subdirectories)
- Optuna search outputs (DB, trials CSV, best params for unconstrained and
  guarded variants) in
  [artifacts/checkpoints/optuna_tuning](artifacts/checkpoints/optuna_tuning)
- per-scene reports for `baseline_isp`, `warm_start_cnn`, `e2e`,
  `e2e_optuna_guarded`, and `e2e_optuna_unconstrained` in
  [artifacts/results](artifacts/results)

Large source data such as RAW/YUV clips, HDF5 training datasets, and private environment files are excluded from git.

## Main Notebooks

| Notebook | Purpose |
|---|---|
| [pretrain_cnn_colab.ipynb](notebooks/pretrain_cnn_colab.ipynb) | Warm-start CNN pretraining |
| [e2e_train_colab.ipynb](notebooks/e2e_train_colab.ipynb) | End-to-end ISP + CNN training |
| [optuna_isp_knobs_colab.ipynb](notebooks/optuna_isp_knobs_colab.ipynb) | Optuna search over structural ISP knobs |
| [full_video_eval_variants_colab.ipynb](notebooks/full_video_eval_variants_colab.ipynb) | Final full-video comparison of published variants |
| [e2e_smoke_sanity.ipynb](notebooks/sanity/e2e_smoke_sanity.ipynb) | E2E smoke sanity check |
| [quality_overfit_sanity.ipynb](notebooks/sanity/quality_overfit_sanity.ipynb) | Quality-overfit sanity check |

## Documentation

- Project architecture: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Third-party notices: [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

## How To Help

- Open a bug report with a failing command, expected behavior, and minimal reproducible input.
- Open a feature request describing the user scenario and expected output.
- Before creating a pull request, run `ruff`, formatting checks, and `pytest`.
- Use clear commit messages that describe one logical block of work.

## License

This project is distributed under the MIT License. See [LICENSE](LICENSE).
