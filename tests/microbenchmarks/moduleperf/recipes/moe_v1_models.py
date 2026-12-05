# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Resolution helpers for V1 MoE model presets.

This module deliberately imports ``bench_moe`` lazily.  The resolver is small,
but it preserves the important boundary that moduleperf reuses bench_moe's
preset registry instead of copying or editing it.
"""

from __future__ import annotations

from typing import Any, Mapping


def load_builtin_model_presets() -> Mapping[str, Any]:
    """Return bench_moe's built-in ``ModelSpec`` registry.

    Raises:
        RuntimeError: if the TensorRT-LLM runtime dependencies needed by
            bench_moe are unavailable in the current environment.
    """
    try:
        from bench_moe.specs import BUILT_IN_MODELS
    except (ImportError, RuntimeError) as exc:
        raise RuntimeError(
            "bench_moe model presets require the TensorRT-LLM runtime environment"
        ) from exc
    return BUILT_IN_MODELS


def get_v1_model_spec(model_key: str) -> Any:
    """Resolve ``model_key`` to a bench_moe ``ModelSpec`` without fallback."""
    presets = load_builtin_model_presets()
    try:
        return presets[model_key]
    except KeyError as exc:
        available = ", ".join(sorted(presets))
        raise KeyError(
            f"unknown V1 MoE model preset {model_key!r}; available presets: {available}"
        ) from exc


__all__ = ["get_v1_model_spec", "load_builtin_model_presets"]
