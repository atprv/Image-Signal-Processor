"""
Render full-scene YUV videos and evaluate one named pipeline variant.

Supported variants:

* baseline_isp   - classical ISP only with scene-specific structural presets
* warm_start_cnn - frozen classical ISP + pretrained residual CNN
* e2e            - jointly trained ISP + CNN checkpoint, no Optuna overrides
* e2e_optuna     - jointly trained ISP + CNN checkpoint + Optuna overrides
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from isp.config.config_reader import read_config
from isp.config.scene_presets import get_scene_isp_params
from isp.evaluation.evaluation_utils import run_isp_frame, run_model_frame
from isp.io.video_reader import RAWVideoReader
from isp.io.video_writer import AsyncYUVWriter
from isp.pipeline.pipeline import ISPPipeline
from scripts.checkpoint_render_utils import (
    build_checkpoint_isp_for_scene,
    infer_structural_kwargs_from_ckpt,
)
from scripts.run_checkpoint_full_render_eval import (
    SCENE_FILES,
    aggregate_scene_reports,
    evaluate_rendered_scene,
    load_optuna_overrides,
    pack_yuv420_to_nv12,
    parse_scene_list,
    resolve,
    write_markdown_report,
)
from scripts.run_optuna_isp_knobs import load_cnn as load_generic_cnn

VARIANT_CHOICES = (
    "baseline_isp",
    "warm_start_cnn",
    "e2e",
    "e2e_optuna",
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Render and evaluate one full-video pipeline variant.")
    p.add_argument(
        "--variant",
        choices=VARIANT_CHOICES,
        required=True,
        help="Which pipeline variant to render and evaluate.",
    )
    p.add_argument(
        "--e2e-ckpt",
        default="artifacts/checkpoints/e2e_quality/e2e_best.pth",
        help="Checkpoint with isp_state_dict and cnn_state_dict for e2e variants.",
    )
    p.add_argument(
        "--warm-ckpt",
        default="artifacts/checkpoints/cnn_pretrain/cnn_pretrained.pth",
        help="Checkpoint with model_state_dict for the warm-start CNN variant.",
    )
    p.add_argument(
        "--optuna-best-json",
        default="artifacts/checkpoints/optuna_tuning/optuna_best_params.json",
        help="Optuna JSON with structural ISP overrides for the e2e_optuna variant.",
    )
    p.add_argument("--config", default="data/imx623.toml")
    p.add_argument(
        "--norm-weights",
        default="artifacts/baselines/norm_weights.json",
        help="Frozen composite-score weights used in reports when IQA is enabled.",
    )
    p.add_argument(
        "--scenes",
        default="day,night,tunnel",
        help="Comma-separated scene list. Supported: day, night, tunnel.",
    )
    p.add_argument(
        "--device",
        default="cuda",
        choices=["cuda", "cpu"],
        help="Execution device for rendering and metrics.",
    )
    p.add_argument(
        "--metric-stride",
        type=int,
        default=1,
        help="Evaluate every N-th frame from the rendered YUV. 1 = all frames.",
    )
    p.add_argument(
        "--no-iqa",
        action="store_true",
        help="Skip NRQM/UNIQUE to speed up evaluation.",
    )
    p.add_argument(
        "--skip-render",
        action="store_true",
        help="Do not render videos; only evaluate existing outputs.",
    )
    p.add_argument(
        "--force-render",
        action="store_true",
        help="Re-render outputs even if the target YUV file already exists.",
    )
    p.add_argument(
        "--output-dir",
        default="artifacts/results/full_video_eval",
        help="Output directory for YUVs and reports.",
    )
    p.add_argument(
        "--baseline-overrides",
        type=str,
        default=None,
        help="Optional JSON with kwargs overriding ISPPipeline construction "
        "(tuned baseline stage). Applied on top of scene presets.",
    )
    return p.parse_args()


def load_warm_start_cnn(ckpt_path: Path, device: str):
    payload = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    return load_generic_cnn(payload, device), payload


def render_scene_video(
    *,
    scene_name: str,
    scene_cfg: dict[str, str],
    config: dict[str, Any],
    device: str,
    isp: ISPPipeline,
    model,
    output_path: Path,
    mode_label: str,
) -> dict[str, Any]:
    """Render one full-scene YUV file from ISP or ISP+CNN components."""
    output_path.parent.mkdir(parents=True, exist_ok=True)

    width = int(config["img"]["width"])
    height = int(config["img"]["height"])
    top_lines, bottom_lines = config["img"]["emb_lines"]
    out_height = int(height - top_lines - bottom_lines)

    raw_path = resolve(scene_cfg["raw_path"])
    frame_count = 0
    start_time = time.perf_counter()

    with (
        RAWVideoReader(str(raw_path), config, device=device) as raw_reader,
        AsyncYUVWriter(str(output_path)) as writer,
    ):
        with torch.no_grad():
            pbar = tqdm(desc=f"Render {scene_name} [{mode_label}]", unit="frame")
            try:
                for raw_frame, frame_number in raw_reader:
                    if model is None:
                        nv12 = isp(raw_frame)
                    else:
                        y_isp, uv_isp = run_isp_frame(isp, raw_frame, width, out_height)
                        y_pred, uv_pred = run_model_frame(model, y_isp, uv_isp)
                        nv12 = pack_yuv420_to_nv12(y_pred, uv_pred)

                    writer.write(nv12.cpu())
                    frame_count += 1
                    pbar.update(1)
                    if frame_count % 50 == 0:
                        elapsed = time.perf_counter() - start_time
                        fps = frame_count / elapsed if elapsed > 0 else 0.0
                        pbar.set_postfix({"frame": frame_number - 1, "fps": f"{fps:.2f}"})
            finally:
                pbar.close()

    elapsed = time.perf_counter() - start_time
    return {
        "scene": scene_name,
        "output_yuv": str(output_path),
        "render_num_frames": frame_count,
        "render_seconds": elapsed,
        "render_fps": frame_count / elapsed if elapsed > 0 else 0.0,
        "mode": mode_label,
    }


def build_variant_components(
    *,
    variant: str,
    scene_name: str,
    config: dict[str, Any],
    device: str,
    e2e_payload: dict[str, Any] | None,
    warm_model,
    structural_overrides: dict[str, Any],
    baseline_overrides: dict[str, Any] | None = None,
) -> tuple[ISPPipeline, torch.nn.Module | None, dict[str, Any]]:
    """Build (isp, optional cnn, scene_params dict) for one variant."""
    bo = dict(baseline_overrides or {})

    if variant == "baseline_isp":
        scene_params = {**get_scene_isp_params(scene_name), **bo}
        isp = ISPPipeline(config, device=device, **scene_params)
        isp.eval()
        for param in isp.parameters():
            param.requires_grad_(False)
        return isp, None, scene_params

    if variant == "warm_start_cnn":
        scene_params = {**get_scene_isp_params(scene_name), **bo}
        isp = ISPPipeline(config, device=device, **scene_params)
        isp.eval()
        for param in isp.parameters():
            param.requires_grad_(False)
        return isp, warm_model, scene_params

    if variant == "e2e":
        if e2e_payload is None:
            raise ValueError("e2e_payload is required for variant='e2e'")

        merged = infer_structural_kwargs_from_ckpt(e2e_payload)
        merged.update(bo)
        isp, _ = build_checkpoint_isp_for_scene(
            payload=e2e_payload,
            config=config,
            device=device,
            scene_name=scene_name,
            structural_overrides=merged,
        )
        model = load_generic_cnn(e2e_payload, device)
        return isp, model, merged

    if variant == "e2e_optuna":
        if e2e_payload is None:
            raise ValueError("e2e_payload is required for variant='e2e_optuna'")

        merged = infer_structural_kwargs_from_ckpt(e2e_payload)
        merged.update(bo)
        merged.update(structural_overrides)
        isp, _ = build_checkpoint_isp_for_scene(
            payload=e2e_payload,
            config=config,
            device=device,
            scene_name=scene_name,
            structural_overrides=merged,
        )
        model = load_generic_cnn(e2e_payload, device)
        return isp, model, merged

    raise KeyError(f"Unsupported variant: {variant}")


def main() -> int:
    args = parse_args()

    device = args.device
    if device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, falling back to CPU")
        device = "cpu"

    config_path = resolve(args.config)
    norm_weights_path = resolve(args.norm_weights)
    output_dir = resolve(args.output_dir)
    videos_dir = output_dir / "videos"
    output_dir.mkdir(parents=True, exist_ok=True)
    videos_dir.mkdir(parents=True, exist_ok=True)

    scenes = parse_scene_list(args.scenes)
    config = read_config(str(config_path), device=device)

    e2e_ckpt_path: Path | None = None
    e2e_payload: dict[str, Any] | None = None
    if args.variant in {"e2e", "e2e_optuna"}:
        e2e_ckpt_path = resolve(args.e2e_ckpt)
        e2e_payload = torch.load(str(e2e_ckpt_path), map_location=device, weights_only=False)

    warm_ckpt_path: Path | None = None
    warm_model = None
    if args.variant == "warm_start_cnn":
        warm_ckpt_path = resolve(args.warm_ckpt)
        warm_model, _ = load_warm_start_cnn(warm_ckpt_path, device)

    structural_overrides = {}
    optuna_json_path: Path | None = None
    if args.variant == "e2e_optuna":
        optuna_json_path = resolve(args.optuna_best_json)
        structural_overrides = load_optuna_overrides(args.optuna_best_json)

    from isp.config.baseline_overrides import load_baseline_overrides

    baseline_overrides = load_baseline_overrides(args.baseline_overrides)
    if baseline_overrides:
        print(
            f"Loaded {len(baseline_overrides)} baseline stage override(s): "
            f"{sorted(baseline_overrides.keys())}"
        )

    from isp.evaluation.composite_score import load_composite_config

    composite_cfg = None if args.no_iqa else load_composite_config(norm_weights_path)

    print("=" * 72)
    print("Full-video variant render + metric evaluation")
    print("=" * 72)
    print(f"Variant:         {args.variant}")
    print(f"Device:          {device}")
    print(f"E2E checkpoint:  {e2e_ckpt_path}")
    print(f"Warm checkpoint: {warm_ckpt_path}")
    print(f"Optuna JSON:     {optuna_json_path}")
    print(f"Scenes:          {scenes}")
    print(f"Metric stride:   {args.metric_stride}")
    print(f"Compute IQA:     {not args.no_iqa}")
    print(f"Output dir:      {output_dir}")
    if structural_overrides:
        print(f"Loaded {len(structural_overrides)} structural override(s) from Optuna JSON.")
    print()

    scene_render: dict[str, dict[str, Any]] = {}
    scene_metrics: dict[str, dict[str, Any]] = {}
    scene_variant_overrides: dict[str, dict[str, Any]] = {}

    for scene_name in scenes:
        scene_cfg = SCENE_FILES[scene_name]
        pred_yuv_path = videos_dir / f"{scene_name}_{args.variant}.yuv"

        isp, model, scene_overrides = build_variant_components(
            variant=args.variant,
            scene_name=scene_name,
            config=config,
            device=device,
            e2e_payload=e2e_payload,
            warm_model=warm_model,
            baseline_overrides=baseline_overrides,
            structural_overrides=structural_overrides,
        )
        scene_variant_overrides[scene_name] = dict(scene_overrides)

        if args.skip_render:
            if not pred_yuv_path.exists():
                raise FileNotFoundError(
                    f"--skip-render was requested but output is missing: {pred_yuv_path}"
                )
            scene_render[scene_name] = {
                "scene": scene_name,
                "output_yuv": str(pred_yuv_path),
                "render_num_frames": None,
                "render_seconds": None,
                "render_fps": None,
                "mode": args.variant,
            }
        elif pred_yuv_path.exists() and not args.force_render:
            print(f"Reuse existing render: {pred_yuv_path}")
            scene_render[scene_name] = {
                "scene": scene_name,
                "output_yuv": str(pred_yuv_path),
                "render_num_frames": None,
                "render_seconds": None,
                "render_fps": None,
                "mode": args.variant,
            }
        else:
            print(f"Rendering scene '{scene_name}' [{args.variant}] -> {pred_yuv_path.name}")
            scene_render[scene_name] = render_scene_video(
                scene_name=scene_name,
                scene_cfg=scene_cfg,
                config=config,
                device=device,
                isp=isp,
                model=model,
                output_path=pred_yuv_path,
                mode_label=args.variant,
            )

        print(f"Evaluating scene '{scene_name}' from rendered YUV [{args.variant}]")
        scene_metrics[scene_name] = evaluate_rendered_scene(
            scene_name=scene_name,
            scene_cfg=scene_cfg,
            config=config,
            pred_yuv_path=pred_yuv_path,
            device=device,
            compute_iqa=not args.no_iqa,
            metric_stride=args.metric_stride,
            composite_cfg=composite_cfg,
        )

        del isp
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    overall_metrics = aggregate_scene_reports(scene_metrics.values())

    report = {
        "variant": args.variant,
        "e2e_checkpoint": str(e2e_ckpt_path) if e2e_ckpt_path else None,
        "warm_checkpoint": str(warm_ckpt_path) if warm_ckpt_path else None,
        "optuna_best_json": str(optuna_json_path) if optuna_json_path else None,
        "device": device,
        "scenes": scenes,
        "metric_stride": int(args.metric_stride),
        "compute_iqa": bool(not args.no_iqa),
        "structural_overrides": structural_overrides,
        "scene_variant_overrides": scene_variant_overrides,
        "scene_render": scene_render,
        "scene_metrics": scene_metrics,
        "overall_metrics": overall_metrics,
    }

    json_path = output_dir / f"report_{args.variant}.json"
    md_path = output_dir / f"report_{args.variant}.md"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    write_markdown_report(
        md_path,
        {
            "mode": args.variant,
            "checkpoint": report["e2e_checkpoint"] or report["warm_checkpoint"] or "baseline_isp",
            "optuna_best_json": report["optuna_best_json"],
            "device": device,
            "scenes": scenes,
            "metric_stride": int(args.metric_stride),
            "compute_iqa": bool(not args.no_iqa),
            "scene_render": scene_render,
            "scene_metrics": scene_metrics,
            "overall_metrics": overall_metrics,
        },
    )

    print("\nOverall metrics:")
    print(f"  frames:    {overall_metrics['num_frames']}")
    print(f"  L1_Y:      {overall_metrics['l1_y']:.6f}")
    print(f"  L1_UV:     {overall_metrics['l1_uv']:.6f}")
    print(f"  VIF:       {overall_metrics['vif']:.6f}")
    if overall_metrics["nrqm"] is not None:
        print(f"  NRQM:      {overall_metrics['nrqm']:.6f}")
        print(f"  UNIQUE:    {overall_metrics['unique']:.6f}")
        print(f"  Composite: {overall_metrics['composite']:.6f}")

    print(f"\nSaved JSON report: {json_path}")
    print(f"Saved MD report:   {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
