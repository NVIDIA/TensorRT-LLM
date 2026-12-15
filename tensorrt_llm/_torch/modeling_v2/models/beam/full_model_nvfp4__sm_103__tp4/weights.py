# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the numbered layer scales in a Beam calibration table."""

import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Any, Optional

from tensorrt_llm._torch.kv_cache_scales import fp8_kv_scale_pairs


def scale_section(table: Mapping[str, Any], section: str, path: str) -> tuple[float, ...] | None:
    entry = table.get(section)
    if entry is None:
        return None
    scales = entry.get("scales") if isinstance(entry, dict) else None
    layers = entry.get("layers") if isinstance(entry, dict) else None
    if not isinstance(scales, dict) or type(layers) is not int or layers < 1:
        raise ValueError(f"{path}: {section!r} must hold 'layers' and a 'scales' map")
    if sorted(scales) != sorted(str(i) for i in range(layers)):
        raise ValueError(
            f"{path}: {section!r} scales must name logical layers 0..{layers - 1}, got "
            f"{sorted(scales)}"
        )
    values = []
    for i in range(layers):
        value = scales[str(i)]
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{path}: {section} layer {i} scale {value!r} is not finite and > 0")
        values.append(float(value))
    fp8_kv_scale_pairs(values, f"{path}: {section}", device="cpu")
    return tuple(values)


KV_CACHE_SCALES_ENV = "TRTLLM_MODELING_V2_KV_CACHE_SCALES"


def read_kv_cache_scales(path: str) -> dict:
    """The FP8 KV-cache scale table in the JSON file `path`, validated.

    The file maps `"target"` and optionally `"draft"` to `{"layers": n, "scales": {"0": s0,
    ..., "n-1": s}}`: one finite positive scale per logical layer whose FP32 value and
    reciprocal are finite and normal, shared by K and V (a value `x` is stored as
    `e4m3(x / s)`, read as `code * s`). Returns `{"target":
    (...), "draft": (...) or None, "source": path, "sha256": <file digest>}`.
    """
    with open(path, "rb") as f:
        data = f.read()
    table = json.loads(data)
    if not isinstance(table, dict):
        raise ValueError(f"{path}: a KV-cache scale table is a JSON object")
    target = scale_section(table, "target", path)
    if target is None:
        raise ValueError(f"{path}: the KV-cache scale table has no 'target' section")
    return {
        "target": target,
        "draft": scale_section(table, "draft", path),
        "source": os.path.abspath(path),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def resolve_kv_cache_scales(configured_path: Optional[str]) -> Optional[dict]:
    """Read the process override when supplied, otherwise the configured Beam scale file."""
    override = os.environ.get(KV_CACHE_SCALES_ENV)
    path = override or configured_path
    if not path:
        return None
    try:
        return read_kv_cache_scales(path)
    except (OSError, ValueError) as e:
        setting = KV_CACHE_SCALES_ENV if override else "beam_kv_cache_scale_file"
        raise ValueError(f"{setting}={path!r}: {e}") from e


def validate_scale_selection(table: Optional[dict], *, fp8: bool, has_drafter: bool) -> None:
    """Validate deployment inputs before allocation and again after all ranks agree."""
    if table is None:
        if not fp8:
            return
        raise ValueError(
            "kv_cache_config.dtype 'fp8' needs the FP8 KV-cache scale table of the target "
            "and the drafter (the checkpoint holds none). Configure beam_kv_cache_scale_file "
            f"or set {KV_CACHE_SCALES_ENV}=<scale table JSON>"
        )
    if not fp8:
        raise ValueError(
            f"the KV-cache scale table {table.get('source')} was given, but the KV cache is "
            f"BF16; select kv_cache_config.dtype 'fp8' or remove the table (unset "
            f"{KV_CACHE_SCALES_ENV})"
        )
    if not table.get("target"):
        raise ValueError("the FP8 KV-cache scale table has no 'target' section")
    if has_drafter and not table.get("draft"):
        raise ValueError(
            f"{table.get('source')}: the KV-cache scale table has no 'draft' section for the "
            "DFlash drafter's FP8 KV cache"
        )


def table_identity(table: Optional[dict]) -> Optional[tuple]:
    if table is None:
        return None
    draft = table.get("draft")
    return (
        table.get("sha256"),
        tuple(table.get("target") or ()),
        None if draft is None else tuple(draft),
    )
