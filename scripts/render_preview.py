"""
Quick visual sanity check for a single trained checkpoint.
"""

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

from isp.config.baseline_overrides import load_baseline_overrides
from isp.config.config_reader import read_config
from isp.config.scene_presets import get_scene_isp_params
from isp.pipeline.pipeline import ISPPipeline
from scripts.checkpoint_render_utils import (
    build_checkpoint_isp_for_scene,
    infer_structural_kwargs_from_ckpt,
)
from scripts.render_diploma_figures import (
    read_first_raw_frame,
    render_with_pipeline,
    tensor_to_png_rgb,
)
from scripts.run_optuna_isp_knobs import load_cnn

SCENE_PATHS: dict[str, str] = {
    "day": "data/day_0.bin",
    "night": "data/night_0.bin",
    "tunnel": "data/tunnel_0.bin",
}


def _infer_structural_kwargs_from_ckpt(payload: dict[str, Any]) -> dict[str, Any]:
    """Recover non-trainable structural ISP kwargs from saved kernel shapes."""
    return infer_structural_kwargs_from_ckpt(payload)


def build_pipeline(
    config: dict[str, Any],
    device: str,
    scene: str,
    e2e_ckpt: Path | None,
    warm_ckpt: Path | None,
    optuna_overrides: dict[str, Any],
    baseline_overrides: dict[str, Any] | None = None,
):
    """Construct (isp, cnn) for one scene."""
    bo = dict(baseline_overrides or {})

    if e2e_ckpt is not None:
        payload = torch.load(str(e2e_ckpt), map_location=device, weights_only=False)

        isp, _ = build_checkpoint_isp_for_scene(
            payload=payload,
            config=config,
            device=device,
            scene_name=scene,
            structural_overrides=optuna_overrides,
        )
        cnn = load_cnn(payload, device)
        return isp, cnn

    scene_params = {**get_scene_isp_params(scene), **bo}
    isp = ISPPipeline(config, device=device, **scene_params).eval()
    for p in isp.parameters():
        p.requires_grad_(False)

    if warm_ckpt is not None:
        payload = torch.load(str(warm_ckpt), map_location=device, weights_only=False)
        cnn = load_cnn(payload, device)
        return isp, cnn

    return isp, None


def lay_strip(rgb_per_scene: dict[str, torch.Tensor], gap_px: int = 4) -> torch.Tensor:
    """Lay three [3,H,W] tensors side-by-side with a small vertical gap."""
    scenes = ["day", "night", "tunnel"]
    tiles = [rgb_per_scene[s] for s in scenes if s in rgb_per_scene]
    if not tiles:
        raise RuntimeError("No tiles to lay")
    H = max(t.shape[1] for t in tiles)
    pieces = []
    for t in tiles:
        if t.shape[1] < H:
            pad = torch.zeros((3, H - t.shape[1], t.shape[2]), dtype=t.dtype)
            t = torch.cat([t, pad], dim=1)
        pieces.append(t)
        if t is not tiles[-1]:
            pieces.append(torch.zeros((3, H, gap_px), dtype=t.dtype))
    return torch.cat(pieces, dim=2)


def annotate_strip(strip: torch.Tensor, title: str) -> torch.Tensor:
    """Stick a thin black bar with `title` text on top of the strip."""
    from PIL import ImageDraw, ImageFont

    H, W = strip.shape[1], strip.shape[2]
    bar_h = 28
    arr = (strip.permute(1, 2, 0).cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
    canvas = np.zeros((H + bar_h, W, 3), dtype=np.uint8)
    canvas[bar_h:, :, :] = arr
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("arial.ttf", 16)
    except OSError:
        font = ImageFont.load_default()
    draw.text((6, 4), title, fill=(255, 255, 255), font=font)
    out = np.array(pil)
    return torch.from_numpy(out).permute(2, 0, 1).float() / 255.0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument(
        "--e2e-ckpt",
        type=str,
        default=None,
        help="Path to e2e_best.pth — overrides ISP params + CNN.",
    )
    g.add_argument(
        "--warm-ckpt",
        type=str,
        default=None,
        help="Path to cnn_pretrained.pth — scene-preset ISP + CNN.",
    )
    g.add_argument("--baseline", action="store_true", help="Render scene-preset ISP only (no CNN).")
    p.add_argument(
        "--optuna-json",
        type=str,
        default=None,
        help="Optional JSON with 'construction_kwargs' for "
        "structural ISP overrides (radii, downsample, ...).",
    )
    p.add_argument(
        "--baseline-overrides",
        type=str,
        default=None,
        help="Optional JSON of Stage-0 tuned baseline kwargs.",
    )
    p.add_argument(
        "--scenes",
        type=str,
        default="day,night,tunnel",
        help="Comma-separated scenes to render (subset of day, night, tunnel).",
    )
    p.add_argument("--config", type=str, default=str(ROOT / "data" / "imx623.toml"))
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument(
        "--title", type=str, default="", help="Optional title bar drawn on top of the strip."
    )
    p.add_argument("--out", type=str, required=True, help="Output PNG path.")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    device = args.device if torch.cuda.is_available() else "cpu"
    if device != args.device:
        print(f"[warn] requested device={args.device} but cuda unavailable; using {device}")

    config = read_config(args.config, device=device)

    e2e_ckpt = Path(args.e2e_ckpt) if args.e2e_ckpt else None
    warm_ckpt = Path(args.warm_ckpt) if args.warm_ckpt else None

    overrides: dict[str, Any] = {}
    if args.optuna_json:
        with open(args.optuna_json, encoding="utf-8") as f:
            j = json.load(f)
        overrides = j.get("construction_kwargs", {}) or {}
        print(f"Loaded {len(overrides)} structural overrides from {args.optuna_json}")

    baseline_overrides = load_baseline_overrides(args.baseline_overrides)
    if baseline_overrides:
        print(
            f"Loaded {len(baseline_overrides)} Stage-0 baseline override(s) "
            f"from {args.baseline_overrides}"
        )

    wanted_scenes = tuple(s.strip() for s in args.scenes.split(",") if s.strip())
    unknown = set(wanted_scenes) - set(SCENE_PATHS.keys())
    if unknown:
        raise ValueError(f"Unknown scene(s) in --scenes: {sorted(unknown)}")

    rgb_per_scene: dict[str, torch.Tensor] = {}
    for scene in wanted_scenes:
        bin_path = ROOT / SCENE_PATHS[scene]
        if not bin_path.exists():
            print(f"  [skip] {scene}: {bin_path} not present")
            continue
        raw = read_first_raw_frame(bin_path, config, device)
        isp, cnn = build_pipeline(
            config=config,
            device=device,
            scene=scene,
            e2e_ckpt=e2e_ckpt,
            warm_ckpt=warm_ckpt,
            optuna_overrides=overrides,
            baseline_overrides=baseline_overrides,
        )
        rgb = render_with_pipeline(isp, cnn, raw)
        rgb_per_scene[scene] = rgb.detach().cpu()
        print(f"  rendered {scene}: shape={tuple(rgb.shape)}")

    if not rgb_per_scene:
        raise RuntimeError("Nothing to render — none of the scene RAW files were found.")

    strip = lay_strip(rgb_per_scene)
    if args.title:
        strip = annotate_strip(strip, args.title)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tensor_to_png_rgb(strip, out_path)
    print(f"\nSaved preview to {out_path}  ({out_path.stat().st_size / 1024:.1f} KB)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
