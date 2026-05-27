"""
Helpers for reconstructing a renderable ISP from an end-to-end checkpoint.
"""

from __future__ import annotations

import math
from typing import Any

from isp.pipeline.pipeline import ISPPipeline
from scripts.run_e2e_train import build_scene_isp_with_learned
from scripts.run_optuna_isp_knobs import (
    diff_only_isp_state,
    sanitize_loaded_isp_state,
    trained_param_keys,
)


def infer_structural_kwargs_from_ckpt(payload: dict[str, Any]) -> dict[str, Any]:
    """Recover non-trainable structural ISP kwargs from saved kernel shapes."""
    state = payload.get("isp_state_dict") or {}
    if not state:
        return {}

    out: dict[str, Any] = {}

    pd_h = state.get("post_denoise.box_h")
    if pd_h is not None and pd_h.ndim == 4:
        out["post_denoise_radius"] = int((pd_h.shape[-1] - 1) // 2)
    else:
        out["post_denoise_radius"] = 0

    dn_h = state.get("denoise.box_h")
    if dn_h is not None and dn_h.ndim == 4:
        out["denoise_radius"] = int((dn_h.shape[-1] - 1) // 2)

    cs = state.get("demosaic.color_diff_kernel")
    if cs is not None and cs.ndim == 4:
        out["color_smoothing_radius"] = int((cs.shape[-1] - 1) // 2)

    sh = state.get("sharpening.kernel")
    if sh is not None and sh.ndim == 4:
        kernel_size = sh.shape[-1]
        sigma = max(0.1, ((kernel_size - 1) / 2.0) / 3.0)
        out["sharp_radius"] = float(round(sigma, 2))

    ltm_h = state.get("ltm.box_h")
    if ltm_h is not None and ltm_h.ndim == 4:
        out["ltm_radius"] = int((ltm_h.shape[-1] - 1) // 2)

    raw_y_h = state.get("rgb2yuv.box_h")
    if raw_y_h is not None and raw_y_h.ndim == 4:
        out["raw_y_blur_radius"] = int((raw_y_h.shape[-1] - 1) // 2)

    ltm_downsample = payload.get("isp_params", {}).get("ltm_downsample")
    if ltm_downsample is not None:
        try:
            value = float(ltm_downsample)
        except (TypeError, ValueError):
            value = None
        if value is not None and math.isfinite(value) and value > 0.0:
            out["ltm_downsample"] = value

    return out


def build_checkpoint_isp_for_scene(
    payload: dict[str, Any],
    config: dict[str, Any],
    device: str,
    scene_name: str,
    structural_overrides: dict[str, Any] | None = None,
) -> tuple[ISPPipeline, dict[str, Any]]:
    """Build an ISP for one scene from a saved e2e checkpoint."""
    merged = infer_structural_kwargs_from_ckpt(payload)
    merged.update(structural_overrides or {})

    learned = payload.get("isp_params_trainable")
    if isinstance(learned, dict) and learned:
        isp = build_scene_isp_with_learned(
            config=config,
            device=device,
            scene_name=scene_name,
            learned=learned,
            extra_params=merged,
        )
        return isp, merged

    isp = ISPPipeline(config, device=device, **merged).eval()
    param_keys = trained_param_keys(isp)
    trained = diff_only_isp_state(payload, param_keys)
    trained = sanitize_loaded_isp_state(isp, trained, merged)
    isp.load_state_dict(trained, strict=False)
    for param in isp.parameters():
        param.requires_grad_(False)
    return isp, merged
