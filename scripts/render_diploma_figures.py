from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from isp.color.conversions import (
    yuv420_to_rgb_bt709_full,
)
from isp.config.config_reader import read_config
from isp.config.scene_presets import get_scene_isp_params
from isp.models.residual_cnn import ResidualCNN
from isp.pipeline.pipeline import ISPPipeline
from scripts.checkpoint_render_utils import build_checkpoint_isp_for_scene
from scripts.run_optuna_isp_knobs import load_cnn

SCENE_PATHS: dict[str, str] = {
    "day": "data/day_0.bin",
    "night": "data/night_0.bin",
    "tunnel": "data/tunnel_0.bin",
}

FIGURES_DIR = ROOT / "docs" / "diploma_report" / "figures"


def read_first_raw_frame(bin_path: Path, config: dict[str, Any], device: str) -> torch.Tensor:
    """Read one frame from a RAW bin file (uint16 mosaic, embedded lines stripped)."""
    width = config["img"]["width"]
    height = config["img"]["height"]
    top_lines, bottom_lines = config["img"]["emb_lines"]
    frame_size = width * height * 2

    with open(bin_path, "rb") as f:
        buf = f.read(frame_size)
    arr = np.frombuffer(buf, dtype=np.uint16).reshape(height, width).copy()
    if top_lines or bottom_lines:
        arr = arr[top_lines : height - bottom_lines, :]
    return torch.from_numpy(arr.astype(np.int32)).to(device=device, dtype=torch.float32)


def tensor_to_png_rgb(t: torch.Tensor, path: Path, percentile_norm: bool = False) -> None:
    """Save a tensor as 8-bit PNG. Accepts CHW / HWC / HW (any leading batch)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if t.ndim == 4:
        t = t.squeeze(0)
    if t.ndim == 3 and t.shape[0] in (1, 3):
        chw = t
    elif t.ndim == 3 and t.shape[-1] in (1, 3):
        chw = t.permute(2, 0, 1)
    elif t.ndim == 2:
        chw = t.unsqueeze(0).repeat(3, 1, 1)
    else:
        raise ValueError(f"Unexpected tensor shape {tuple(t.shape)}")

    arr = chw.detach().cpu().float().numpy()
    if percentile_norm:
        lo, hi = np.percentile(arr, [1.0, 99.0])
        arr = np.clip((arr - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    else:
        arr = np.clip(arr, 0.0, 1.0)
    arr = (arr * 255.0 + 0.5).astype(np.uint8)
    arr = np.transpose(arr, (1, 2, 0))
    if arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    Image.fromarray(arr, mode="RGB").save(path, optimize=True)


def visualise_bayer_raw_gray(x: torch.Tensor) -> torch.Tensor:
    """Single-channel grayscale view of the Bayer mosaic."""
    if x.ndim == 4:
        x = x[0, 0]
    elif x.ndim == 3:
        x = x[0]
    return x.unsqueeze(0).expand(3, -1, -1).contiguous()


def visualise_bayer_rggb(x: torch.Tensor) -> torch.Tensor:
    """Intermediate Bayer visualisation for non-RAW stages."""
    if x.ndim == 4:
        x = x[0, 0]
    elif x.ndim == 3:
        x = x[0]
    H, W = x.shape
    r = x[0::2, 0::2]
    g1 = x[0::2, 1::2]
    g2 = x[1::2, 0::2]
    b = x[1::2, 1::2]
    g = (g1 + g2) * 0.5
    rgb = torch.stack([r, g, b], dim=0)
    rgb = torch.nn.functional.interpolate(rgb.unsqueeze(0), size=(H, W), mode="nearest").squeeze(0)
    return rgb


def render_isp_stages(scene: str, config_path: Path, device: str, out_dir: Path) -> None:
    """Capture intermediate outputs at five key control points of the ISP."""
    config = read_config(str(config_path), device=device)
    scene_params = get_scene_isp_params(scene)
    isp = ISPPipeline(config, device=device, **scene_params).eval()
    for p in isp.parameters():
        p.requires_grad_(False)

    bin_path = ROOT / SCENE_PATHS[scene]
    raw = read_first_raw_frame(bin_path, config, device)

    bayer_gray = visualise_bayer_raw_gray(raw / raw.max())
    tensor_to_png_rgb(bayer_gray, out_dir / f"{scene}_01_raw.png", percentile_norm=True)

    with torch.no_grad():
        x = isp.decompand_blacklevel.forward_unclamped(raw)
        x = isp.denoise(x)
        x = isp.awb(x)

        awb_rgb = visualise_bayer_rggb(x.clamp(0.0, 1.0))
        tensor_to_png_rgb(awb_rgb, out_dir / f"{scene}_02_awb.png")

        rgb = isp.demosaic(x)
        rgb = isp.ccm(rgb)

        tensor_to_png_rgb(rgb.clamp(0.0, 1.0), out_dir / f"{scene}_03_demosaic_ccm.png")

        rgb = isp.ltm(rgb)
        rgb = isp.gamma(rgb)

        tensor_to_png_rgb(rgb.clamp(0.0, 1.0), out_dir / f"{scene}_04_ltm_gamma.png")

        comp = isp.forward_components(raw)
        rgb_final = yuv420_to_rgb_float(comp["y"], comp["uv"])

    tensor_to_png_rgb(rgb_final, out_dir / f"{scene}_05_final_rgb.png")

    print(f"[ISP stages] {scene}: 5 PNGs in {out_dir}")


def yuv420_to_rgb_float(y_plane: torch.Tensor, uv_plane: torch.Tensor) -> torch.Tensor:
    """Convert float YUV420 (Y [1,1,H,W], UV [1,2,H/2,W/2]) into float RGB [3,H,W]."""
    rgb = yuv420_to_rgb_bt709_full(y_plane, uv_plane)
    if rgb.ndim == 4:
        rgb = rgb.squeeze(0)
    return rgb.clamp(0.0, 1.0)


def render_with_pipeline(
    isp: ISPPipeline,
    cnn: ResidualCNN | None,
    raw: torch.Tensor,
) -> torch.Tensor:
    """Render one frame, return [3,H,W] float RGB."""
    with torch.no_grad():
        comp = isp.forward_components(raw)
        y = comp["y"]
        uv = comp["uv"]
        if cnn is not None:
            yuv444 = comp.get("yuv444")
            if yuv444 is None:
                uv_up = torch.nn.functional.interpolate(
                    uv, size=y.shape[-2:], mode="bilinear", align_corners=False
                )
                yuv444 = torch.cat([y, uv_up], dim=1)
            residual = cnn(yuv444)
            yuv444 = (yuv444 + residual).clamp(0.0, 1.0)
            y = yuv444[:, :1]
            uv_full = yuv444[:, 1:]
            uv = torch.nn.functional.avg_pool2d(uv_full, kernel_size=2, stride=2)
        rgb = yuv420_to_rgb_float(y, uv)
    return rgb


def build_variant(
    variant: str,
    scene: str,
    config: dict[str, Any],
    device: str,
    e2e_ckpt_path: Path | None,
    warm_ckpt_path: Path | None,
    optuna_overrides: dict[str, Any],
) -> tuple[ISPPipeline, ResidualCNN | None]:
    """Build (isp, model) pair for one variant on one scene."""
    if variant == "baseline_isp":
        scene_params = get_scene_isp_params(scene)
        isp = ISPPipeline(config, device=device, **scene_params).eval()
        for p in isp.parameters():
            p.requires_grad_(False)
        return isp, None

    if variant == "warm_start_cnn":
        scene_params = get_scene_isp_params(scene)
        isp = ISPPipeline(config, device=device, **scene_params).eval()
        for p in isp.parameters():
            p.requires_grad_(False)
        warm_payload = torch.load(str(warm_ckpt_path), map_location=device, weights_only=False)
        cnn = load_cnn(warm_payload, device)
        return isp, cnn

    if variant in ("e2e", "e2e_optuna_unconstrained", "e2e_optuna_guarded"):
        payload = torch.load(str(e2e_ckpt_path), map_location=device, weights_only=False)
        overrides = optuna_overrides if variant != "e2e" else {}

        isp, _ = build_checkpoint_isp_for_scene(
            payload=payload,
            config=config,
            device=device,
            scene_name=scene,
            structural_overrides=overrides,
        )
        cnn = load_cnn(payload, device)
        return isp, cnn

    raise ValueError(f"Unknown variant {variant!r}")


def render_variants(
    scenes: list[str],
    config_path: Path,
    e2e_ckpt: Path,
    warm_ckpt: Path,
    optuna_unconstr_json: Path,
    optuna_guarded_json: Path,
    device: str,
    out_dir: Path,
) -> None:
    """Render all five variants for each scene and save PNGs."""
    config = read_config(str(config_path), device=device)

    with open(optuna_unconstr_json, encoding="utf-8") as f:
        optuna_unconstr = json.load(f).get("construction_kwargs", {})
    with open(optuna_guarded_json, encoding="utf-8") as f:
        optuna_guarded = json.load(f).get("construction_kwargs", {})

    variants = (
        ("baseline_isp", {}),
        ("warm_start_cnn", {}),
        ("e2e", {}),
        ("e2e_optuna_unconstrained", optuna_unconstr),
        ("e2e_optuna_guarded", optuna_guarded),
    )

    for scene in scenes:
        bin_path = ROOT / SCENE_PATHS[scene]
        raw = read_first_raw_frame(bin_path, config, device)
        for variant, overrides in variants:
            isp, cnn = build_variant(
                variant=variant,
                scene=scene,
                config=config,
                device=device,
                e2e_ckpt_path=e2e_ckpt,
                warm_ckpt_path=warm_ckpt,
                optuna_overrides=overrides,
            )
            rgb = render_with_pipeline(isp, cnn, raw)
            out_path = out_dir / f"{scene}_{variant}.png"
            tensor_to_png_rgb(rgb, out_path)
            print(f"[variants] {scene}/{variant}: {out_path}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task", choices=("stages", "variants", "all"), default="all")
    p.add_argument("--scene", default="day", help="Scene for ISP-stages rendering (single scene).")
    p.add_argument(
        "--scenes", default="day,night,tunnel", help="Comma-separated scenes for variant rendering."
    )
    p.add_argument("--config", default=str(ROOT / "data" / "imx623.toml"))
    p.add_argument(
        "--e2e-ckpt",
        default=str(
            ROOT / "artifacts" / "checkpoints" / "e2e_quality_outputs_seed7" / "e2e_best.pth"
        ),
    )
    p.add_argument(
        "--warm-ckpt",
        default=str(
            ROOT / "artifacts" / "checkpoints" / "cnn_pretrain_outputs" / "cnn_pretrained.pth"
        ),
    )
    p.add_argument(
        "--optuna-unconstr-json",
        default=str(
            ROOT
            / "artifacts"
            / "checkpoints"
            / "optuna_isp_knobs_outputs_final"
            / "optuna_best_params.json"
        ),
    )
    p.add_argument(
        "--optuna-guarded-json",
        default=str(
            ROOT
            / "artifacts"
            / "checkpoints"
            / "optuna_isp_knobs_outputs_final"
            / "optuna_best_params_guarded.json"
        ),
    )
    p.add_argument("--device", default="cpu")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    if args.task in ("stages", "all"):
        out = FIGURES_DIR / "isp_stages"
        render_isp_stages(
            scene=args.scene,
            config_path=Path(args.config),
            device=args.device,
            out_dir=out,
        )

    if args.task in ("variants", "all"):
        out = FIGURES_DIR / "variants"
        out.mkdir(parents=True, exist_ok=True)
        scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]
        render_variants(
            scenes=scenes,
            config_path=Path(args.config),
            e2e_ckpt=Path(args.e2e_ckpt),
            warm_ckpt=Path(args.warm_ckpt),
            optuna_unconstr_json=Path(args.optuna_unconstr_json),
            optuna_guarded_json=Path(args.optuna_guarded_json),
            device=args.device,
            out_dir=out,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
