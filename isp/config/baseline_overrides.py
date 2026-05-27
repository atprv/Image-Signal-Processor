"""
Helper for loading the Stage-0 tuned baseline overrides.

Stage 0 (``scripts/run_optuna_scene_presets.py``) writes a flat JSON of
``{param_name: value, ...}`` that can be passed as kwargs to
``ISPPipeline.__init__``. Every downstream script that constructs an
``ISPPipeline`` accepts ``--baseline-overrides path/to/tuned_baseline.json``
and routes the values here.

The JSON is intentionally a flat dict, not a TOML overlay, so it composes
trivially with kwargs:

    overrides = load_baseline_overrides(args.baseline_overrides)
    isp = ISPPipeline(config, device=device, **overrides, **scene_params)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_baseline_overrides(path: str | Path | None) -> dict[str, Any]:
    """Return a flat kwargs dict from a tuned-baseline JSON, or empty dict.

    Accepts either:
    - the *_best.json format with a "overrides" sub-key, or
    - the bare ``tuned_baseline.json`` (a flat dict).
    """
    if path is None or str(path).strip() == "":
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Baseline overrides JSON not found: {p}")
    with open(p, encoding="utf-8") as f:
        payload = json.load(f)

    if (
        isinstance(payload, dict)
        and "overrides" in payload
        and isinstance(payload["overrides"], dict)
    ):
        return dict(payload["overrides"])

    if not isinstance(payload, dict):
        raise ValueError(
            f"Baseline overrides JSON must be a dict, got {type(payload).__name__}: {p}"
        )

    # Reject obvious junk: refuse non-numeric values to fail fast.
    cleaned: dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, (int, float)):
            cleaned[k] = float(v)
        elif isinstance(v, list):
            cleaned[k] = v  # e.g. ccm_matrix as nested list
        else:
            raise ValueError(f"Baseline override {k!r}={v!r} is not a number/list ({p})")
    return cleaned
