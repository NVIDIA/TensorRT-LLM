# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the FP8 KV-cache scales in a Beam calibration table."""

import hashlib
import json
import math
import os
from collections.abc import Mapping
from typing import Any, Optional

from .._constants import SUPPORTED_CONFIG
from .._kv_cache_scales import fp8_kv_scale_pairs


def _target_scales(table: Mapping[str, Any], path: str) -> tuple[float, ...]:
    entry = table.get("target")
    if entry is None:
        raise ValueError(f"{path}: the KV-cache scale table has no 'target' section")
    if not isinstance(entry, dict):
        raise ValueError(f"{path}: 'target' must be an object")
    layers = entry.get("layers")
    if type(layers) is not int or layers < 1:
        raise ValueError(f"{path}: 'target' needs a positive integer 'layers' count")
    if "scale" in entry:
        if "scales" in entry:
            raise ValueError(f"{path}: 'target' cannot specify both 'scale' and 'scales'")
        expected = SUPPORTED_CONFIG["num_hidden_layers"]
        if layers != expected:
            raise ValueError(f"{path}: a uniform target scale requires {expected} layers")
        raw = [entry["scale"]] * layers
    else:
        scales = entry.get("scales")
        if not isinstance(scales, dict):
            raise ValueError(f"{path}: 'target' needs a 'scales' map")
        if len(scales) != layers or any(str(i) not in scales for i in range(layers)):
            raise ValueError(
                f"{path}: 'target' scales must name logical layers 0..{layers - 1}, got "
                f"{sorted(scales)}"
            )
        raw = [scales[str(i)] for i in range(layers)]
    values = []
    for i, value in enumerate(raw):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{path}: target layer {i} scale must be a number > 0")
        try:
            scale = float(value)
        except OverflowError as exc:
            raise ValueError(f"{path}: target layer {i} scale is too large") from exc
        if not math.isfinite(scale) or scale <= 0:
            raise ValueError(f"{path}: target layer {i} scale {value!r} is not finite and > 0")
        values.append(scale)
    fp8_kv_scale_pairs(values, f"{path}: target", device="cpu")
    return tuple(values)


# Optional absolute JSON path for checkpoints calibrated with non-unit target scales.
# Read once at routing so all ranks can compare the selected table before loading.
KV_CACHE_SCALES_ENV = "TRTLLM_MODELING_V2_KV_CACHE_SCALES"


def read_kv_cache_scales(path: str) -> dict:
    """The FP8 KV-cache scale table in the JSON file `path`, validated.

    The target gives a layer count and either one uniform `scale` or a `scales` map
    indexed by logical layer. Legacy draft entries are ignored because draft KV is BF16.
    Each layer uses the same positive scale for K and V. Both the scale and its
    reciprocal must be finite and normal in FP32. The cache stores `e4m3(x / s)`
    and reads `code * s`. The result includes the expanded scales, path and file digest.
    """
    with open(path, "rb") as f:
        data = f.read()
    table = json.loads(data)
    if not isinstance(table, dict):
        raise ValueError(f"{path}: a KV-cache scale table is a JSON object")
    return {
        "target": _target_scales(table, path),
        "source": os.path.abspath(path),
        "sha256": hashlib.sha256(data).hexdigest(),
    }


def resolve_kv_cache_scales(*, fp8: bool, env_overrides: Optional[dict] = None) -> Optional[dict]:
    """Beam 1.0 uses unit target scales unless a calibrated table is explicitly selected."""
    path = (env_overrides or {}).get(KV_CACHE_SCALES_ENV, os.environ.get(KV_CACHE_SCALES_ENV))
    if path is None:
        if not fp8:
            return None
        return {"target": (1.0,) * SUPPORTED_CONFIG["num_hidden_layers"], "source": "default"}
    if not os.path.isabs(path):
        raise ValueError(f"{KV_CACHE_SCALES_ENV} must be an absolute path")
    try:
        return read_kv_cache_scales(path)
    except (OSError, ValueError) as e:
        raise ValueError(f"{KV_CACHE_SCALES_ENV}={path!r}: {e}") from e


def validate_scale_selection(table: Optional[dict], *, fp8: bool) -> None:
    """Validate deployment inputs before allocation and again after all ranks agree."""
    if table is None:
        if not fp8:
            return
        raise ValueError("Beam needs the FP8 target scales resolved during routing")
    if not fp8:
        raise ValueError(
            f"the KV-cache scale table {table.get('source')} was given, but the KV cache is "
            f"BF16; select kv_cache_config.dtype 'fp8' or remove the table (unset "
            f"{KV_CACHE_SCALES_ENV})"
        )
    if not table.get("target"):
        raise ValueError("the FP8 KV-cache scale table has no 'target' section")
    expected = SUPPORTED_CONFIG["num_hidden_layers"]
    actual = len(table["target"])
    if actual != expected:
        raise ValueError(f"FP8 target KV cache needs {expected} per-layer scales, got {actual}")


def table_identity(table: Optional[dict]) -> Optional[tuple]:
    if table is None:
        return None
    return table.get("sha256"), tuple(table.get("target") or ())
