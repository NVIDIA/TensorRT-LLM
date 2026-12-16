# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the FP8 KV-cache scales in a Beam calibration table."""

import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Any, Optional

from tensorrt_llm._torch.kv_cache_scales import fp8_kv_scale_pairs

from .._constants import SUPPORTED_CONFIG


def scale_section(table: Mapping[str, Any], section: str, path: str) -> tuple[float, ...] | None:
    entry = table.get(section)
    if entry is None:
        return None
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: {section!r} must be an object")
    layers = entry.get("layers")
    if type(layers) is not int or layers < 1:
        raise ValueError(f"{path}: {section!r} needs a positive integer 'layers' count")
    if "scale" in entry:
        if section != "target":
            raise ValueError(f"{path}: only 'target' accepts a uniform 'scale'")
        if "scales" in entry:
            raise ValueError(f"{path}: 'target' cannot specify both 'scale' and 'scales'")
        expected = SUPPORTED_CONFIG["num_hidden_layers"]
        if layers != expected:
            raise ValueError(f"{path}: a uniform target scale requires {expected} layers")
        raw = [entry["scale"]] * layers
    else:
        scales = entry.get("scales")
        if not isinstance(scales, dict):
            raise ValueError(f"{path}: {section!r} needs a 'scales' map")
        if len(scales) != layers or any(str(i) not in scales for i in range(layers)):
            raise ValueError(
                f"{path}: {section!r} scales must name logical layers 0..{layers - 1}, got "
                f"{sorted(scales)}"
            )
        raw = [scales[str(i)] for i in range(layers)]
    values = []
    for i, value in enumerate(raw):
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

    Each section gives a layer count and a `scales` map indexed by logical layer.
    The target can instead specify one `scale` for all layers.
    Each layer uses the same positive scale for K and V. Both the scale and its
    reciprocal must be finite and normal in FP32. The cache stores `e4m3(x / s)`
    and reads `code * s`. The result includes the expanded scales, path and file digest.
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


def validate_scale_count(table: dict, section: str, expected: int) -> None:
    """Check the scale count against the model, independent of the JSON layer count."""
    actual = len(table[section])
    if actual != expected:
        raise ValueError(f"FP8 {section} KV cache needs {expected} per-layer scales, got {actual}")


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
    validate_scale_count(table, "target", SUPPORTED_CONFIG["num_hidden_layers"])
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
