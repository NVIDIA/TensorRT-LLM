# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Read the numbered layer scales in a Beam calibration table."""

import math
from collections.abc import Mapping
from typing import Any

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
