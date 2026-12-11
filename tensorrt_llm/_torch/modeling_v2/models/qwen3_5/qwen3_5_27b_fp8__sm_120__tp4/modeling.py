# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5/3.6-27B-FP8 / sm_120 / tp4 target (M0 stub; the model lands in M1)."""

from __future__ import annotations

from ...._router_index import disable_v2_by_default


@disable_v2_by_default
class ModelingV2Qwen3527BFp8Sm120Tp4:
    """Built only when `modeling_v2` is set explicitly; the forward is not implemented yet."""

    def __init__(self, *args, **kwargs):
        raise NotImplementedError(
            "qwen3_5_27b_fp8__sm_120__tp4 is a scaffold: modeling lands in milestone M1"
        )
