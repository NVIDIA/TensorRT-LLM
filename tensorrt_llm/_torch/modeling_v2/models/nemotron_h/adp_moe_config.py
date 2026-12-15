# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Ultra expert implementation and exchange settings resolved before graph capture."""

from __future__ import annotations

import os
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tensorrt_llm._torch.model_config import ModelConfig


def selected_moe_backend(model_config: ModelConfig) -> str:
    """Use a tactic's resolved family. Unpinned AUTO keeps the TRTLLM-Gen layout."""
    if model_config.moe_tactic is not None:
        return model_config.moe_backend.upper()
    requested = model_config.moe_backend_requested.upper()
    return "TRTLLM" if requested == "AUTO" else requested


def moe_token_cap(model_config: ModelConfig) -> int:
    """Limit each routed invocation, including a post-gather expert batch."""
    cap = model_config.moe_max_num_tokens
    if cap is None:
        return 8192
    if cap <= 0:
        raise ValueError("Ultra requires moe_config.max_num_tokens > 0")
    return min(cap, 8192)


# CuTe DSL can exchange packed inputs instead of BF16. It prefers this path by
# default and falls back on mismatched rank scales. Set 0 to use BF16 for
# comparisons, or 1 to require compact exchange and fail on incompatible scales.
_COMPACT_MOE = "TRTLLM_ULTRA_ADP4_COMPACT_MOE"


def compact_moe_forced() -> bool:
    return os.environ.get(_COMPACT_MOE) == "1"


def compact_moe_enabled(backend: str) -> bool:
    default = "1" if backend == "CUTEDSL" else "0"
    return os.environ.get(_COMPACT_MOE, default) == "1"
